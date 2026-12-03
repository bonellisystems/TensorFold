// DeepSeek-V4.1-Flash native Metal recurrent-depth loop adapter kernels (sushi-dsv41-loop-v1 / R5-A).
// Compiled after v41_dfly2.metal. Implements exact fp32 WorkspaceEntry, LoopCD-Hidden, and 8-site stem LoRA.

constant constexpr float LOOP_ENTRY_EPS = 1e-6f;
constant constexpr int LOOP_ENTRY_RANK = 128;
constant constexpr int LOOP_LORA_RANK = 16;

// ---------------------------------------------------------------- WorkspaceEntry (fp32 internal, single bf16 round)

// Per-(row, hc_stream) RMS statistics for WorkspaceEntry: writes [rms_af, rms_sf, rms_ns] (float4, w unused).
// Grid: groups = (4, rows, 1), threads = (256, 1, 1).
[[kernel]] void ds_loop_entry_stats(const device bfloat* STATE [[buffer(0)]], const device bfloat* ANCHOR [[buffer(1)]],
                                    device float4* STATS [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                                    uint2 tpos [[thread_position_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red_a[8];
  threadgroup float red_s[8];
  threadgroup float red_ns[8];
  const uint t = tpos.x;
  const int c = int(tg.x), r = int(tg.y);
  const size_t idx = size_t(r) * S + size_t(c);
  const device bfloat* sp = STATE + idx * D;
  const device bfloat* ap = ANCHOR + idx * D;
  float sv[20];
  float ss_a = 0.0f, ss_s = 0.0f;
  int cnt = 0;
  for (int i = int(t); i < D; i += 256) {
    const float a = float(ap[i]);
    const float s = float(sp[i]);
    sv[cnt++] = s;
    ss_a += a * a;
    ss_s += s * s;
  }
  ss_a = simd_sum(ss_a);
  ss_s = simd_sum(ss_s);
  if (lane == 0) {
    red_a[sg] = ss_a;
    red_s[sg] = ss_s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot_a = 0.0f, tot_s = 0.0f;
  for (int k = 0; k < 8; k++) {
    tot_a += red_a[k];
    tot_s += red_s[k];
  }
  const float rms_a = precise::sqrt(tot_a / float(D) + LOOP_ENTRY_EPS);
  const float rms_s = precise::sqrt(tot_s / float(D) + LOOP_ENTRY_EPS);
  const float inv_s = 1.0f / rms_s;
  float ss_ns = 0.0f;
  for (int k = 0; k < cnt; k++) {
    const float ns = sv[k] * inv_s;
    ss_ns += ns * ns;
  }
  ss_ns = simd_sum(ss_ns);
  if (lane == 0) red_ns[sg] = ss_ns;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0) {
    float tot_ns = 0.0f;
    for (int k = 0; k < 8; k++) tot_ns += red_ns[k];
    const float rms_ns = precise::sqrt(tot_ns / float(D) + LOOP_ENTRY_EPS);
    STATS[idx] = float4(rms_a, rms_s, rms_ns, 0.0f);
  }
}

// Project pair = [s/rms_s || a/rms_a] @ A ([10240, 128] f32) -> MID [rows*4, 128] f32.
// Row-batched (up to 8 (row, hc_stream) slices share one read of A -> 8x less DRAM traffic).
// Grid: groups = (128 / 16, (rows * 4 + 7) / 8, 1), threads = (256, 1, 1).
[[kernel]] void ds_loop_entry_a(const device bfloat* STATE [[buffer(0)]], const device bfloat* ANCHOR [[buffer(1)]],
                                const device float4* STATS [[buffer(2)]], const device float* A [[buffer(3)]],
                                device float* MID [[buffer(4)]], constant int& total_idx [[buffer(5)]],
                                uint2 tg [[threadgroup_position_in_grid]],
                                uint2 tpos [[thread_position_in_threadgroup]]) {
  threadgroup float red[16][16];
  const uint t = tpos.x;
  const int j0 = int(tg.x) * 16;
  const int base_idx = int(tg.y) * 8;
  const int nr = min(8, total_idx - base_idx);
  const int lane_k = int(t / 16), col = int(t % 16);
  const int j = j0 + col;
  float inv_a[8], inv_s[8], acc[8];
  for (int u = 0; u < nr; u++) {
    const float4 st = STATS[base_idx + u];
    inv_a[u] = 1.0f / st.x;
    inv_s[u] = 1.0f / st.y;
    acc[u] = 0.0f;
  }
  for (int i = lane_k; i < D; i += 16) {
    const float a_s = A[size_t(i) * LOOP_ENTRY_RANK + j];
    const float a_a = A[size_t(D + i) * LOOP_ENTRY_RANK + j];
    for (int u = 0; u < nr; u++) {
      const size_t off = size_t(base_idx + u) * D + i;
      const float ns = float(STATE[off]) * inv_s[u];
      const float na = float(ANCHOR[off]) * inv_a[u];
      acc[u] = fma(ns, a_s, fma(na, a_a, acc[u]));
    }
  }
  for (int u = 0; u < nr; u++) {
    red[lane_k][col] = acc[u];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < 16) {
      float tot = 0.0f;
      for (int k = 0; k < 16; k++) tot += red[k][t];
      MID[size_t(base_idx + u) * LOOP_ENTRY_RANK + j0 + int(t)] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// WorkspaceEntry output combine: OUT = bf16(af + tanh(gs)*(s_hat - af) + gm*(MID @ B)).
// Row-batched across up to 8 (row, hc_stream) slices sharing one read of B.
// Grid: groups = ((D + 63) / 64, (rows * 4 + 7) / 8, 1), threads = (64, 1, 1).
[[kernel]] void ds_loop_entry_out(const device bfloat* STATE [[buffer(0)]], const device bfloat* ANCHOR [[buffer(1)]],
                                  const device float4* STATS [[buffer(2)]], const device float* MID [[buffer(3)]],
                                  const device float* B [[buffer(4)]], const device float* GS [[buffer(5)]],
                                  const device float* GM [[buffer(6)]], device bfloat* OUT [[buffer(7)]],
                                  constant int& total_idx [[buffer(8)]],
                                  uint2 tg [[threadgroup_position_in_grid]],
                                  uint2 tpos [[thread_position_in_threadgroup]]) {
  threadgroup float mid_s[8][LOOP_ENTRY_RANK];
  const int tid = int(tpos.x);
  const int base_idx = int(tg.y) * 8;
  const int nr = min(8, total_idx - base_idx);
  for (int elem = tid; elem < nr * LOOP_ENTRY_RANK; elem += 64) {
    const int u = elem / LOOP_ENTRY_RANK;
    const int j = elem % LOOP_ENTRY_RANK;
    mid_s[u][j] = MID[size_t(base_idx + u) * LOOP_ENTRY_RANK + j];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int d = int(tg.x) * 64 + tid;
  if (d >= D) return;
  float delta[8];
  for (int u = 0; u < nr; u++) delta[u] = 0.0f;
  for (int j = 0; j < LOOP_ENTRY_RANK; j++) {
    const float bv = B[size_t(j) * D + d];
    for (int u = 0; u < nr; u++) {
      delta[u] = fma(mid_s[u][j], bv, delta[u]);
    }
  }
  for (int u = 0; u < nr; u++) {
    const int idx = base_idx + u;
    const int c = idx % S;
    const float4 st = STATS[idx];
    const float af = float(ANCHOR[size_t(idx) * D + d]);
    const float sf = float(STATE[size_t(idx) * D + d]);
    const float s_hat = (sf / st.y) * (st.x / st.z);
    const size_t gc = size_t(c) * D + d;
    const float out = af + precise::tanh(GS[gc]) * (s_hat - af) + GM[gc] * delta[u];
    OUT[size_t(idx) * D + d] = bfloat(out);
  }
}

// ---------------------------------------------------------------- LoopCD-Hidden (arXiv:2610.02185)

// In-place LoopCD-Hidden on FINAL [rows, 4, D] against REF [rows, 4, D] in fp32, RMS-matched to FINAL.
// Grid: groups = (4, rows, 1), threads = (256, 1, 1).
[[kernel]] void ds_loop_cd(device bfloat* FINAL [[buffer(0)]], const device bfloat* REF [[buffer(1)]],
                           constant float& omega [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                           uint2 tpos [[thread_position_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red_m[8];
  threadgroup float red_p[8];
  const uint t = tpos.x;
  const int c = int(tg.x), r = int(tg.y);
  const size_t idx = size_t(r) * S + size_t(c);
  device bfloat* fp = FINAL + idx * D;
  const device bfloat* rp = REF + idx * D;
  float pv[20];
  float ss_m = 0.0f, ss_p = 0.0f;
  int cnt = 0;
  for (int i = int(t); i < D; i += 256) {
    const float m = float(fp[i]);
    const float ref = float(rp[i]);
    const float p = m + omega * (m - ref);
    pv[cnt++] = p;
    ss_m += m * m;
    ss_p += p * p;
  }
  ss_m = simd_sum(ss_m);
  ss_p = simd_sum(ss_p);
  if (lane == 0) {
    red_m[sg] = ss_m;
    red_p[sg] = ss_p;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot_m = 0.0f, tot_p = 0.0f;
  for (int k = 0; k < 8; k++) {
    tot_m += red_m[k];
    tot_p += red_p[k];
  }
  const float scale = precise::sqrt(tot_m / float(D) + LOOP_ENTRY_EPS) /
                      precise::sqrt(tot_p / float(D) + LOOP_ENTRY_EPS);
  cnt = 0;
  for (int i = int(t); i < D; i += 256) {
    fp[i] = bfloat(pv[cnt++] * scale);
  }
}

// ---------------------------------------------------------------- Stem LoRA (rank=16, fp32 intermediates, split-K + 8-row weight reuse)

struct LoraArgs {
  int k;        // input dim per group
  int n;        // output dim per group
  int groups;   // 1 for normal sites, 8 for grouped wo_a
  int rows;     // total rows
  int k_splits; // split-K partitions across GPU cores
  float scale;  // alpha / rank = 2.0
};

// Partial MID[(row_g * k_splits + ks), 0..15] = sum_{i in split ks} X_f32[row_g, i] * A_f32[grp, i, 0..15].
// Up to 8 rows share a single read of A; split-K saturates all 80 GPU cores even at rows=1.
// Grid: groups = (k_splits, groups, (rows + 7) / 8), threads = (256, 1, 1) -> 16 K-lanes x 16 ranks.
[[kernel]] void ds_lora_a(const device bfloat* X [[buffer(0)]], const device float* A [[buffer(1)]],
                          device float* MID [[buffer(2)]], constant LoraArgs& a [[buffer(3)]],
                          uint3 tg [[threadgroup_position_in_grid]], uint3 tpos [[thread_position_in_threadgroup]]) {
  threadgroup float red[16][16];
  const uint t = tpos.x;
  const int ks = int(tg.x), grp = int(tg.y), r_base = int(tg.z) * 8;
  const int nr = min(8, a.rows - r_base);
  const int lane_k = int(t / 16), j = int(t % 16);
  const device float* ap = A + size_t(grp) * size_t(a.k) * LOOP_LORA_RANK;
  const size_t row_stride = size_t(a.groups) * a.k;
  const device bfloat* x0 = X + (size_t(r_base) * a.groups + grp) * a.k;
  float acc[8];
  for (int u = 0; u < nr; u++) acc[u] = 0.0f;
  const int step = a.k_splits * 16;
  for (int i = ks * 16 + lane_k; i < a.k; i += step) {
    const float av = ap[size_t(i) * LOOP_LORA_RANK + j];
    for (int u = 0; u < nr; u++) {
      acc[u] = fma(float(x0[size_t(u) * row_stride + i]), av, acc[u]);
    }
  }
  for (int u = 0; u < nr; u++) {
    red[lane_k][j] = acc[u];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < 16) {
      float tot = 0.0f;
      for (int lk = 0; lk < 16; lk++) tot += red[lk][t];
      const size_t row_g = size_t(r_base + u) * a.groups + grp;
      MID[(row_g * a.k_splits + ks) * LOOP_LORA_RANK + int(t)] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Inline split-K reduce + 8-row-batched B read-once + bf16 delta add onto Y.
// Grid: groups = ((n + 63) / 64, groups, (rows + 7) / 8), threads = (64, 1, 1).
[[kernel]] void ds_lora_b_add(const device float* MID [[buffer(0)]], const device float* B [[buffer(1)]],
                              device bfloat* Y [[buffer(2)]], constant LoraArgs& a [[buffer(3)]],
                              uint3 tg [[threadgroup_position_in_grid]], uint3 tpos [[thread_position_in_threadgroup]]) {
  threadgroup float mid_s[8][LOOP_LORA_RANK];
  const int tid = int(tpos.x);
  const int grp = int(tg.y), r_base = int(tg.z) * 8;
  const int nr = min(8, a.rows - r_base);
  for (int elem = tid; elem < nr * LOOP_LORA_RANK; elem += 64) {
    const int u = elem >> 4;
    const int j = elem & 15;
    const size_t row_g = size_t(r_base + u) * a.groups + grp;
    const device float* mp = MID + row_g * a.k_splits * LOOP_LORA_RANK + j;
    float s = 0.0f;
    for (int ks = 0; ks < a.k_splits; ks++) s += mp[size_t(ks) * LOOP_LORA_RANK];
    mid_s[u][j] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int o = int(tg.x) * 64 + tid;
  if (o >= a.n) return;
  const device float* bp = B + size_t(grp) * size_t(LOOP_LORA_RANK) * a.n + o;
  float acc[8];
  for (int u = 0; u < nr; u++) acc[u] = 0.0f;
  for (int j = 0; j < LOOP_LORA_RANK; j++) {
    const float bv = bp[size_t(j) * a.n];
    for (int u = 0; u < nr; u++) {
      acc[u] = fma(mid_s[u][j], bv, acc[u]);
    }
  }
  const size_t row_stride = size_t(a.groups) * a.n;
  device bfloat* y0 = Y + (size_t(r_base) * a.groups + grp) * a.n + o;
  for (int u = 0; u < nr; u++) {
    const bfloat delta = bfloat(acc[u] * a.scale);
    device bfloat* yp = y0 + size_t(u) * row_stride;
    *yp = bfloat(float(*yp) + float(delta));
  }
}
