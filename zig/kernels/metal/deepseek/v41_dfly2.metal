// DeepSeek-V4.1-Flash DFly2-B6 native Metal drafter kernels, compiled after v41_moe.metal.
// Implements MTP slot-0 fusion, KV-sharing sparse+block attention (without FP8 rounding),
// TreeFlash HiddenStatesCorrection, DSV41AttentiveCorrection (causal gated intra-block attention),
// and GPU-side autoregressive slot argmax + probability chaining (0 CPU-GPU syncs per draft round).

// ---------------------------------------------------------------- MTP slot-0 fusion

// Norm anchor embedding (tg.x==0) and target final-normed hidden (tg.x==1) into OUT [N, 2*D].
[[kernel]] void ds_dfly_mtp_prep(const device bfloat* X [[buffer(0)]], const device bfloat* HTARGET [[buffer(1)]],
                                 const device bfloat* ENORM [[buffer(2)]], const device bfloat* HNORM [[buffer(3)]],
                                 device bfloat* OUT [[buffer(4)]], constant float& eps [[buffer(5)]],
                                 uint2 tg [[threadgroup_position_in_grid]], uint2 tpos [[thread_position_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red[8];
  const uint t = tpos.x;
  const int side = int(tg.x);  // 0: anchor embed from X[s*6, 0, :], 1: target hidden from HTARGET[s, :]
  const int s = int(tg.y);
  const device bfloat* src = side == 0 ? (X + size_t(s * 6) * F) : (HTARGET + size_t(s) * D);
  const device bfloat* w = side == 0 ? ENORM : HNORM;
  device bfloat* dst = OUT + size_t(s) * (2 * D) + size_t(side) * D;
  float xv[20];
  float ss = 0.0f;
  int cnt = 0;
  for (int i = int(t); i < D; i += 256) {
    const float v = float(src[i]);
    xv[cnt++] = v;
    ss += v * v;
  }
  ss = simd_sum(ss);
  if (lane == 0) red[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (int k = 0; k < 8; k++) tot += red[k];
  const float inv = precise::rsqrt(tot / float(D) + eps);
  cnt = 0;
  for (int i = int(t); i < D; i += 256) {
    dst[i] = bfloat(float(w[i]) * (xv[cnt++] * inv));
  }
}

// Add gated MTP fusion into all 4 mHC copies of slot 0 for streams with VALID[s] != 0.
[[kernel]] void ds_dfly_mtp_add(device bfloat* X [[buffer(0)]], const device bfloat* FUSED [[buffer(1)]],
                                const device bfloat* GATE [[buffer(2)]], const device int* VALID [[buffer(3)]],
                                uint2 g [[thread_position_in_grid]]) {
  const int d = int(g.x), s = int(g.y);
  if (VALID[s] == 0) return;
  device bfloat* x0 = X + size_t(s * 6) * F;
  const float delta = float(GATE[d]) * float(FUSED[size_t(s) * D + d]);
  const bfloat val = bfloat(float(x0[d]) + float(bfloat(delta)));
  for (int c = 0; c < S; c++) x0[size_t(c) * D + d] = val;
}

// ---------------------------------------------------------------- DFly2 KV finish (BF16, no FP8 QDQ)

// In-place kv_norm + forward RoPE for DFly2 block latents (exact match to DSV41Attention._latent).
[[kernel]] void ds_dfly_kv_finish(device bfloat* KV [[buffer(0)]], const device bfloat* W [[buffer(1)]],
                                  const device int* POS [[buffer(2)]], const device float* FREQ [[buffer(3)]],
                                  constant float& eps [[buffer(4)]], uint r [[threadgroup_position_in_grid]],
                                  uint t [[thread_position_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red[8];
  threadgroup bfloat row[HD];
  device bfloat* x = KV + size_t(r) * HD;
  float ss = 0.0f;
  for (int i = int(t); i < HD; i += 256) {
    const float v = float(x[i]);
    ss += v * v;
  }
  ss = simd_sum(ss);
  if (lane == 0) red[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (int k = 0; k < 8; k++) tot += red[k];
  const float inv = precise::rsqrt(tot / float(HD) + eps);
  for (int i = int(t); i < HD; i += 256) row[i] = bfloat(float(W[i]) * (float(x[i]) * inv));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  rope_row(row, POS[r], FREQ, false, t);
  for (int i = int(t); i < HD; i += 256) x[i] = row[i];
}

// ---------------------------------------------------------------- DFly2 sparse+window+block split/merge attention

struct DFlyAttnSeg {
  ulong ring;    // target layer's window ring (bf16 [ring, 512])
  ulong comp;    // target layer 20's compressed latents (bf16 [groups, 512])
  ulong picks;   // stream's saved target top-512 picks (i32 [512])
  int win_end;   // anchor - 1 (or -1 if anchor == 0)
  int chunks;    // 16-key chunks for this stream
};

struct DFlyAttnArgs {
  int ring;
  int window;
  int picks;        // 512
  int nblk;         // 6 for draft layers 0..2, 0 for AttentiveCorrection context attention
  float scale;      // 1 / sqrt(512)
  int each;         // 6 for draft layers 0..2, 1 for AttentiveCorrection
  int split_chunks; // 41
  int inv_rope;     // 1 for draft layers 0..2, 0 for AttentiveCorrection (block_attn does inv_rope)
};

// Batched split attention for DFly2 (solo and small batches <= 32 rows, saturates all 80 M5 cores).
[[kernel]] void ds_dfly_attend_split(const device bfloat* Q [[buffer(0)]], const device bfloat* KV [[buffer(1)]],
                                     device float* PO [[buffer(2)]], device float2* PML [[buffer(3)]],
                                     constant DFlyAttnArgs& a [[buffer(4)]], const device int* POS [[buffer(5)]],
                                     const device float* FREQ [[buffer(6)]], const device DFlyAttnSeg* SEGS [[buffer(7)]],
                                     uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]],
                                     uint3 tpos [[thread_position_in_threadgroup]]) {
  const uint t = tpos.x;
  const int h = int(tg.x) * HG + int(sg), chunk = int(tg.y), r = int(tg.z);
  const int seg_idx = r / a.each;
  const DFlyAttnSeg seg = SEGS[seg_idx];
  if (chunk >= seg.chunks) return;
  const int nwin = seg.win_end >= 0 ? min(a.window, seg.win_end + 1) : 0;
  const int nkeys = nwin + a.nblk + a.picks;
  const int k0 = chunk * SPLIT, k1 = min(nkeys, k0 + SPLIT);
  const device bfloat* RING = (const device bfloat*)seg.ring;
  const device bfloat* COMP = (const device bfloat*)seg.comp;
  const device int* PICKS = (const device int*)seg.picks;
  const device bfloat* BKV = KV + size_t(seg_idx * 6) * HD;
  threadgroup bfloat ks[SPLIT][HD];
  threadgroup float sc[HG][SPLIT];
  for (int i = int(t); i < SPLIT * (HD / 8); i += HG * 32) {
    const int kk = i / (HD / 8), c8 = i % (HD / 8), j = k0 + kk;
    uint4 v = uint4(0);
    if (j < k1) {
      const device bfloat* ptr = nullptr;
      if (j < nwin) {
        ptr = RING + size_t((seg.win_end - nwin + 1 + j) % a.ring) * HD;
      } else if (j < nwin + a.nblk) {
        ptr = BKV + size_t(j - nwin) * HD;
      } else {
        const int p = PICKS[j - nwin - a.nblk];
        if (p >= 0) ptr = COMP + size_t(p) * HD;
      }
      if (ptr != nullptr) v = ((const device uint4*)ptr)[c8];
    }
    ((threadgroup uint4*)ks[kk])[c8] = v;
  }
  float q[16];
  const device bfloat* qr = Q + (size_t(r) * 64 + h) * HD;
  for (int i = 0; i < 16; i++) q[i] = float(qr[int(lane) * 16 + i]);
  if (lane >= uint((HD - 64) / 16)) {
    for (int p = 0; p < 8; p++) {
      const float ang = float(POS[r]) * FREQ[(int(lane) - (HD - 64) / 16) * 8 + p];
      const float cs = precise::cos(ang), sn = precise::sin(ang);
      const float re = q[2 * p], im = q[2 * p + 1];
      q[2 * p] = float(bfloat(re * cs - im * sn));
      q[2 * p + 1] = float(bfloat(re * sn + im * cs));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int kk = 0; kk < k1 - k0; kk++) {
    float d = 0.0f;
    for (int i = 0; i < 16; i++) d += q[i] * float(ks[kk][int(lane) * 16 + i]);
    d = simd_sum(d);
    const int j = k0 + kk;
    const bool valid = j < nwin + a.nblk || PICKS[j - nwin - a.nblk] >= 0;
    if (lane == 0) sc[sg][kk] = valid ? d * a.scale : -INFINITY;
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  float m = -1e30f;
  for (int j = int(lane); j < k1 - k0; j += 32) m = max(m, sc[sg][j]);
  m = simd_max(m);
  float l = 0.0f;
  for (int j = int(lane); j < k1 - k0; j += 32) {
    const float p = sc[sg][j] > -1e29f ? precise::exp(sc[sg][j] - m) : 0.0f;
    sc[sg][j] = p;
    l += p;
  }
  l = simd_sum(l);
  simdgroup_barrier(mem_flags::mem_threadgroup);
  float o[16];
  for (int i = 0; i < 16; i++) o[i] = 0.0f;
  for (int kk = 0; kk < k1 - k0; kk++) {
    const float p = sc[sg][kk];
    for (int i = 0; i < 16; i++) o[i] += p * float(ks[kk][int(lane) * 16 + i]);
  }
  const size_t part = (size_t(r) * 64 + h) * a.split_chunks + chunk;
  for (int i = 0; i < 16; i++) PO[part * HD + int(lane) * 16 + i] = o[i];
  if (lane == 0) PML[part] = float2(m, l);
}

// Batched merge attention for DFly2: optional inverse RoPE, NO FP8 QDQ, zero output when no key is alive.
[[kernel]] void ds_dfly_attend_merge(const device float* PO [[buffer(0)]], const device float2* PML [[buffer(1)]],
                                     const device float* SINK [[buffer(2)]], device bfloat* O [[buffer(3)]],
                                     constant DFlyAttnArgs& a [[buffer(4)]], const device int* POS [[buffer(5)]],
                                     const device float* FREQ [[buffer(6)]], const device DFlyAttnSeg* SEGS [[buffer(7)]],
                                     uint2 tg [[threadgroup_position_in_grid]],
                                     uint2 tpos [[thread_position_in_threadgroup]]) {
  const uint t = tpos.x;
  const int h = int(tg.x), r = int(tg.y);
  const int chunks = SEGS[r / a.each].chunks;
  if (chunks <= 0) {
    O[(size_t(r) * 64 + h) * HD + int(t)] = bfloat(0.0f);
    return;
  }
  threadgroup bfloat row[HD];
  threadgroup float scale[48];
  threadgroup float2 ml[48];
  const size_t base = (size_t(r) * 64 + h) * a.split_chunks;
  for (int c = int(t); c < chunks; c += HD) ml[c] = PML[base + c];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float m = SINK[h];
  float any_l = 0.0f;
  for (int c = 0; c < chunks; c++) {
    any_l += ml[c].y;
    if (ml[c].y > 0.0f) m = max(m, ml[c].x);
  }
  if (any_l == 0.0f) {
    O[(size_t(r) * 64 + h) * HD + int(t)] = bfloat(0.0f);
    return;
  }
  for (int c = int(t); c < chunks; c += HD) scale[c] = ml[c].y > 0.0f ? precise::exp(ml[c].x - m) : 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float denom = precise::exp(SINK[h] - m);
  for (int c = 0; c < chunks; c++) denom += ml[c].y * scale[c];
  float acc = 0.0f;
  for (int c = 0; c < chunks; c++) acc += PO[(base + c) * HD + int(t)] * scale[c];
  row[t] = bfloat(acc / denom);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (a.inv_rope != 0) rope_row(row, POS[r], FREQ, true, t);
  O[(size_t(r) * 64 + h) * HD + int(t)] = row[t];
}

// ---------------------------------------------------------------- HiddenStatesCorrection & DSV41AttentiveCorrection

// Extract slots 1..5 from [N, 6, D] into contiguous [5*N, D] for batched *_h projections.
[[kernel]] void ds_dfly_hc_extract_slots(const device bfloat* SRC [[buffer(0)]], device bfloat* DST [[buffer(1)]],
                                         uint2 g [[thread_position_in_grid]]) {
  const int d = int(g.x), dst_r = int(g.y);
  const int s = dst_r / 5, slot = dst_r % 5 + 1;
  DST[size_t(dst_r) * D + d] = SRC[size_t(s * 6 + slot) * D + d];
}

// Lookup E[IDS[s]] and apply RMSNorm(W, eps) -> OUT[s, 0..D-1] (1 TG of 256 per stream).
[[kernel]] void ds_dfly_hc_embed_norm(const device uint* IDS [[buffer(0)]], const device bfloat* EMBED [[buffer(1)]],
                                      const device bfloat* W [[buffer(2)]], device bfloat* OUT [[buffer(3)]],
                                      constant float& eps [[buffer(4)]], uint s [[threadgroup_position_in_grid]],
                                      uint t [[thread_position_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red[8];
  const device bfloat* e = EMBED + size_t(IDS[s]) * D;
  device bfloat* out = OUT + size_t(s) * D;
  float xv[20];
  float ss = 0.0f;
  int cnt = 0;
  for (int i = int(t); i < D; i += 256) {
    const float v = float(e[i]);
    xv[cnt++] = v;
    ss += v * v;
  }
  ss = simd_sum(ss);
  if (lane == 0) red[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (int k = 0; k < 8; k++) tot += red[k];
  const float inv = precise::rsqrt(tot / float(D) + eps);
  cnt = 0;
  for (int i = int(t); i < D; i += 256) out[i] = bfloat(float(W[i]) * (xv[cnt++] * inv));
}

struct DFlySlotArgs {
  int slot;
  float eps;
};

// Combine KVIN_H[s*6+slot] + KVIN_E[s], apply kv_norm + forward RoPE at POS[s] -> BKEYS[s*6+slot].
[[kernel]] void ds_dfly_hc_kv_finish(const device bfloat* KVIN_H [[buffer(0)]], const device bfloat* KVIN_E [[buffer(1)]],
                                     const device bfloat* W [[buffer(2)]], const device int* POS [[buffer(3)]],
                                     const device float* FREQ [[buffer(4)]], device bfloat* BKEYS [[buffer(5)]],
                                     constant DFlySlotArgs& a [[buffer(6)]], uint s [[threadgroup_position_in_grid]],
                                     uint t [[thread_position_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red[8];
  threadgroup bfloat row[HD];
  const device bfloat* kh = KVIN_H + size_t(int(s) * 6 + a.slot) * HD;
  const device bfloat* ke = KVIN_E + size_t(s) * HD;
  float xv[2];
  float ss = 0.0f;
  for (int j = 0; j < 2; j++) {
    const int i = int(t) + j * 256;
    const float v = float(bfloat(float(kh[i]) + float(ke[i])));
    xv[j] = v;
    ss += v * v;
  }
  ss = simd_sum(ss);
  if (lane == 0) red[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (int k = 0; k < 8; k++) tot += red[k];
  const float inv = precise::rsqrt(tot / float(HD) + a.eps);
  for (int j = 0; j < 2; j++) {
    const int i = int(t) + j * 256;
    row[i] = bfloat(float(W[i]) * (xv[j] * inv));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  rope_row(row, POS[s], FREQ, false, t);
  device bfloat* dst = BKEYS + size_t(int(s) * 6 + a.slot) * HD;
  for (int j = 0; j < 2; j++) {
    const int i = int(t) + j * 256;
    dst[i] = row[i];
  }
}

// Combine QIN_H[s*5 + slot_m1] + QIN_E[s] (1280-dim), apply q_norm -> QR[s].
[[kernel]] void ds_dfly_hc_qin_norm(const device bfloat* QIN_H [[buffer(0)]], const device bfloat* QIN_E [[buffer(1)]],
                                    const device bfloat* W [[buffer(2)]], device bfloat* QR [[buffer(3)]],
                                    constant DFlySlotArgs& a [[buffer(4)]], uint s [[threadgroup_position_in_grid]],
                                    uint t [[thread_position_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red[8];
  const device bfloat* qh = QIN_H + size_t(int(s) * 5 + a.slot) * 1280;
  const device bfloat* qe = QIN_E + size_t(s) * 1280;
  device bfloat* qr = QR + size_t(s) * 1280;
  float xv[5];
  float ss = 0.0f;
  for (int j = 0; j < 5; j++) {
    const int i = int(t) + j * 256;
    const float v = float(bfloat(float(qh[i]) + float(qe[i])));
    xv[j] = v;
    ss += v * v;
  }
  ss = simd_sum(ss);
  if (lane == 0) red[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (int k = 0; k < 8; k++) tot += red[k];
  const float inv = precise::rsqrt(tot / 1280.0f + a.eps);
  for (int j = 0; j < 5; j++) {
    const int i = int(t) + j * 256;
    qr[i] = bfloat(float(W[i]) * (xv[j] * inv));
  }
}

// Unclamped SwiGLU for HiddenStatesCorrection: silu(GH + GE) * (UH + UE).
[[kernel]] void ds_dfly_hc_swiglu(const device bfloat* GH [[buffer(0)]], const device bfloat* GE [[buffer(1)]],
                                  const device bfloat* UH [[buffer(2)]], const device bfloat* UE [[buffer(3)]],
                                  device bfloat* ACT [[buffer(4)]], constant int& slot_m1 [[buffer(5)]],
                                  uint2 g [[thread_position_in_grid]]) {
  const int d = int(g.x), s = int(g.y);
  const size_t idx_h = size_t(s * 5 + slot_m1) * D + d;
  const size_t idx_e = size_t(s) * D + d;
  const float gate = float(bfloat(float(GH[idx_h]) + float(GE[idx_e])));
  const float up = float(bfloat(float(UH[idx_h]) + float(UE[idx_e])));
  ACT[idx_e] = bfloat(gate / (1.0f + precise::exp(-gate)) * up);
}

struct DFlyBlockAttnArgs {
  int slot;     // 1..5
  float scale;  // 1 / sqrt(512)
};

// DSV41AttentiveCorrection._attend_block_gated + add to context read O + inverse RoPE.
// 1 threadgroup of 512 threads per (head h, stream s).
[[kernel]] void ds_dfly_hc_block_attn(const device bfloat* Q [[buffer(0)]], const device bfloat* BKEYS [[buffer(1)]],
                                      const device float* REL_BIAS [[buffer(2)]], const device float* BLOCK_SINK [[buffer(3)]],
                                      const device float* BGATE_H [[buffer(4)]], const device float* BGATE_E [[buffer(5)]],
                                      const device float* BGATE_BIAS [[buffer(6)]], device bfloat* O [[buffer(7)]],
                                      const device int* POS [[buffer(8)]], const device float* FREQ [[buffer(9)]],
                                      constant DFlyBlockAttnArgs& a [[buffer(10)]],
                                      uint2 tg [[threadgroup_position_in_grid]],
                                      uint2 tpos [[thread_position_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint t = tpos.x;
  const int h = int(tg.x), s = int(tg.y);
  const int pos = POS[s];
  threadgroup bfloat row[HD];
  threadgroup float red[16];
  threadgroup float logits[8];
  threadgroup float weights[8];
  threadgroup float gate_tg;

  // Load raw Q[s, h, :] and apply forward RoPE at pos
  row[t] = Q[(size_t(s) * 64 + h) * HD + t];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  rope_row(row, pos, FREQ, false, t);
  const float qv = float(row[t]);

  // Causal dot products against BKEYS[s, 0..slot]
  const device bfloat* bkeys = BKEYS + size_t(s * 6) * HD;
  for (int k = 0; k <= a.slot; k++) {
    const float kv = float(bkeys[size_t(k) * HD + t]);
    float dot = simd_sum(qv * kv);
    if (lane == 0) red[sg] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
      float tot = 0.0f;
      for (int g = 0; g < 16; g++) tot += red[g];
      logits[k] = tot * a.scale + REL_BIAS[h * 16 + (a.slot - k)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (t == 0) {
    float mx = BLOCK_SINK[h];
    for (int k = 0; k <= a.slot; k++) mx = max(mx, logits[k]);
    float denom = precise::exp(BLOCK_SINK[h] - mx);
    for (int k = 0; k <= a.slot; k++) denom += precise::exp(logits[k] - mx);
    for (int k = 0; k <= a.slot; k++) weights[k] = precise::exp(logits[k] - mx) / denom;
    const float gl = BGATE_H[size_t(s * 5 + a.slot - 1) * 64 + h] + BGATE_E[size_t(s) * 64 + h] +
                     BGATE_BIAS[h * 16 + a.slot];
    gate_tg = precise::tanh(gl);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float blk = 0.0f;
  for (int k = 0; k <= a.slot; k++) blk += weights[k] * float(bkeys[size_t(k) * HD + t]);
  device bfloat* o = O + (size_t(s) * 64 + h) * HD;
  row[t] = bfloat(float(o[t]) + blk * gate_tg);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  rope_row(row, pos, FREQ, true, t);
  o[t] = row[t];
}

// Residual combine: OUT[s] = H_OUT[s*6 + slot_m1 + 1] + (SWIGLU_DOWN[s] + ACORR_OUT[s]).
[[kernel]] void ds_dfly_hc_final_add(const device bfloat* H_OUT [[buffer(0)]], const device bfloat* DOWN [[buffer(1)]],
                                     const device bfloat* ACORR [[buffer(2)]], device bfloat* OUT [[buffer(3)]],
                                     constant int& slot_m1 [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
  const int d = int(g.x), s = int(g.y);
  const float delta = float(bfloat(float(DOWN[size_t(s) * D + d]) + float(ACORR[size_t(s) * D + d])));
  OUT[size_t(s) * D + d] = bfloat(float(H_OUT[size_t(s * 6 + slot_m1 + 1) * D + d]) + delta);
}

// Exact greedy argmax + softmax top-1 probability over [N, vocab] logits; updates GPU PREV_IDS.
[[kernel]] void ds_dfly_pick(const device bfloat* L [[buffer(0)]], device uint* DRAFT_IDS [[buffer(1)]],
                             device uint* PREV_IDS [[buffer(2)]], device float* DRAFT_PROBS [[buffer(3)]],
                             constant int2& vocab_slot [[buffer(4)]],
                             uint s [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float bv[32];
  threadgroup uint bi[32];
  threadgroup float sm[32];
  threadgroup float max_tg;
  const int vocab = vocab_slot.x, slot_m1 = vocab_slot.y;
  const device bfloat* l = L + size_t(s) * vocab;
  float v = -INFINITY;
  uint id = 0xFFFFFFFFu;
  for (int i = int(t); i < vocab; i += 1024) {
    const float x = float(l[i]);
    if (x > v) {
      v = x;
      id = uint(i);
    }
  }
  for (ushort o = 16; o > 0; o >>= 1) {
    const float ov = simd_shuffle_xor(v, o);
    const uint oi = simd_shuffle_xor(id, o);
    if (ov > v || (ov == v && oi < id)) {
      v = ov;
      id = oi;
    }
  }
  if (lane == 0) {
    bv[sg] = v;
    bi[sg] = id;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0) {
    float b = bv[0];
    uint k = bi[0];
    for (int g = 1; g < 32; g++) {
      if (bv[g] > b || (bv[g] == b && bi[g] < k)) {
        b = bv[g];
        k = bi[g];
      }
    }
    max_tg = b;
    DRAFT_IDS[size_t(s) * 6 + slot_m1 + 1] = k;
    PREV_IDS[s] = k;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float mx = max_tg;
  float acc = 0.0f;
  for (int i = int(t); i < vocab; i += 1024) acc += precise::exp(float(l[i]) - mx);
  acc = simd_sum(acc);
  if (lane == 0) sm[sg] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0) {
    float tot = 0.0f;
    for (int g = 0; g < 32; g++) tot += sm[g];
    DRAFT_PROBS[size_t(s) * 8 + slot_m1] = tot > 0.0f ? (1.0f / tot) : 0.0f;
  }
}

// Gather selected rows of target indexer PICKS [rows, 512] into DST [n_segs, 512].
[[kernel]] void ds_dfly_save_picks(const device int* PICKS [[buffer(0)]], const device int* ROW_IDS [[buffer(1)]],
                                   device int* DST [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
  const int j = int(g.x), seg = int(g.y);
  DST[size_t(seg) * IK + j] = PICKS[size_t(ROW_IDS[seg]) * IK + j];
}
