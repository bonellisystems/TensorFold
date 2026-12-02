// DeepSeek-V4.1-Flash's kernels in the reference's arithmetic (inference/model.py); quantized projections are core's.
#include <metal_stdlib>
using namespace metal;

constant constexpr int D = 5120;
constant constexpr int S = 4;
constant constexpr int F = S * D;
constant constexpr int MIX = (2 + S) * S;
constant constexpr int HD = 512;  // the attention head (one shared key/value latent)
constant constexpr int IH = 32;   // indexer heads
constant constexpr int ID = 128;  // indexer head dim
constant constexpr int IK = 512;  // indexer picks a row

#pragma clang fp contract(off)

inline float bf_round(float v) { return float(bfloat(v)); }

// fp8 e4m3fn, round to nearest even, |v| <= 448 (callers clamp first).
inline float e4m3_round(float v) {
  const float a = fabs(v);
  if (a == 0.0f) return v;
  float q;
  if (a < 0.015625f) {  // subnormal: steps of 2^-9
    q = rint(a * 512.0f) / 512.0f;
  } else {
    const int e = ilogb(a);
    const float step = ldexp(1.0f, e - 3);
    q = rint(a / step) * step;
  }
  return copysign(q, v);
}

// fp4 e2m1, round to nearest even, |v| <= 6.
inline float e2m1_round(float v) {
  const float a = fabs(v);
  float q;
  if (a <= 0.25f) q = 0.0f;
  else if (a < 0.75f) q = 0.5f;
  else if (a <= 1.25f) q = 1.0f;
  else if (a < 1.75f) q = 1.5f;
  else if (a <= 2.5f) q = 2.0f;
  else if (a < 3.5f) q = 3.0f;
  else if (a <= 5.0f) q = 4.0f;
  else q = 6.0f;
  return copysign(q, v);
}

// 2^ceil(log2(x)) for x > 0, from the bits as the reference's fast_round_scale.
inline float pow2_ceil(float x) {
  const uint b = as_type<uint>(x);
  const int e = int((b >> 23) & 0xFF) - 127 + ((b & 0x7FFFFF) != 0 ? 1 : 0);
  return as_type<float>(uint(e + 127) << 23);
}

// ---------------------------------------------------------------- embedding and hyper-connections

// X [rows, 4, D]: every copy of the stream is the token's embedding.
[[kernel]] void ds_embed(const device uint* IDS [[buffer(0)]], const device bfloat* E [[buffer(1)]],
                         device bfloat* X [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
  const uint d = g.x, r = g.y;
  const bfloat v = E[size_t(IDS[r]) * D + d];
  for (int s = 0; s < S; s++) X[(size_t(r) * S + s) * D + d] = v;
}

// The MoE branch: the routed experts' rows (in slot order) then the shared expert's, summed in f32.
static float combined(const device bfloat* Y, const device bfloat* SH, int topk, int r, int d) {
  float acc = 0.0f;
  for (int k = 0; k < topk; k++) acc += float(Y[(size_t(r) * topk + k) * D + d]);
  acc += float(SH[size_t(r) * D + d]);
  return float(bfloat(acc));
}

// The pending branch into the streams: x'[k] = post[k] * branch + sum_j comb[j][k] x[j] (topk > 0: the MoE's).
[[kernel]] void ds_hc_expand(device bfloat* X [[buffer(0)]], const device bfloat* BR [[buffer(1)]],
                             const device float* POST [[buffer(2)]], const device float* COMB [[buffer(3)]],
                             const device bfloat* Y [[buffer(4)]], const device bfloat* SH [[buffer(5)]],
                             constant int& topk [[buffer(6)]], uint2 g [[thread_position_in_grid]]) {
  const uint d = g.x, r = g.y;
  device bfloat* x = X + size_t(r) * F;
  const float b = topk > 0 ? combined(Y, SH, topk, int(r), int(d)) : float(BR[size_t(r) * D + d]);
  float xs[S];
  for (int j = 0; j < S; j++) xs[j] = float(x[j * D + d]);
  const device float* c = COMB + r * S * S;
  for (int k = 0; k < S; k++) {
    float mm = 0.0f;
    for (int j = 0; j < S; j++) mm += c[j * S + k] * xs[j];
    x[k * D + d] = bfloat(POST[r * S + k] * b + mm);
  }
}

struct HcArgs {
  float eps;      // the mixes' and the norm's (norm_eps)
  float hc_eps;   // the split's
  int iters;
};

constant constexpr int SLICES = F / 1024;

// The mixes' partial sums: a threadgroup a (1024-column slice, row), 24 products and a sum of squares to PART.
[[kernel]] void ds_hc_mix_part(const device bfloat* X [[buffer(0)]], const device float* FN [[buffer(1)]],
                               device float* PART [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                               uint2 tpos [[thread_position_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red[8][MIX + 1];
  const int j = int(tg.x), r = int(tg.y);
  const uint t = tpos.x;
  const device bfloat* x = X + size_t(r) * F + 1024 * j + 4 * int(t);
  float v[4];
  for (int i = 0; i < 4; i++) v[i] = float(x[i]);
  float acc[MIX + 1];
  acc[MIX] = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
  for (int m = 0; m < MIX; m++) {
    const device float* f = FN + size_t(m) * F + 1024 * j + 4 * int(t);
    acc[m] = f[0] * v[0] + f[1] * v[1] + f[2] * v[2] + f[3] * v[3];
  }
  for (int m = 0; m <= MIX; m++) {
    const float s = simd_sum(acc[m]);
    if (lane == 0) red[sg][m] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (int(t) <= MIX) {
    float s = 0.0f;
    for (int k = 0; k < 8; k++) s += red[k][t];
    PART[(size_t(r) * SLICES + j) * (MIX + 1) + t] = s;
  }
}

// Tiled bit-exact ds_hc_mix_part: MR=16 rows share each float4 load of FN (16x less FN DRAM reads, exact float sum order).
constant constexpr int MIX_MR = 16;

[[kernel]] void ds_hc_mix_part_tiled(const device bfloat* X [[buffer(0)]], const device float* FN [[buffer(1)]],
                                     device float* PART [[buffer(2)]], constant int& nrows [[buffer(3)]],
                                     uint2 tg [[threadgroup_position_in_grid]],
                                     uint2 tpos [[thread_position_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red[8][MIX_MR][MIX + 1];
  const int j = int(tg.x), r0 = int(tg.y) * MIX_MR;
  const int live = min(MIX_MR, nrows - r0);
  const uint t = tpos.x;
  const int col = 1024 * j + 4 * int(t);
  bfloat4 xv[MIX_MR];
  for (int rr = 0; rr < MIX_MR; rr++) {
    if (rr < live) {
      xv[rr] = *(const device bfloat4*)(X + size_t(r0 + rr) * F + col);
    } else {
      xv[rr] = bfloat4(bfloat(0.0f), bfloat(0.0f), bfloat(0.0f), bfloat(0.0f));
    }
  }
  for (int rr = 0; rr < MIX_MR; rr++) {
    const float4 v = float4(xv[rr]);
    const float s = simd_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
    if (lane == 0) red[sg][rr][MIX] = s;
  }
  for (int m = 0; m < MIX; m++) {
    const float4 f = *(const device float4*)(FN + size_t(m) * F + col);
    for (int rr = 0; rr < MIX_MR; rr++) {
      const float4 v = float4(xv[rr]);
      const float s = simd_sum(f.x * v.x + f.y * v.y + f.z * v.z + f.w * v.w);
      if (lane == 0) red[sg][rr][m] = s;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int e = int(t); e < live * (MIX + 1); e += 256) {
    const int m = e % (MIX + 1);
    const int rr = e / (MIX + 1);
    float s = 0.0f;
    for (int k = 0; k < 8; k++) s += red[k][rr][m];
    PART[(size_t(r0 + rr) * SLICES + j) * (MIX + 1) + m] = s;
  }
}

// ds_hc_expand then ds_hc_mix_part: X's streams expanded into XO, the slice's mix sums from the bf16 written.
[[kernel]] void ds_hc_expand_mix(const device bfloat* X [[buffer(0)]], const device bfloat* BR [[buffer(1)]],
                                 const device float* POST [[buffer(2)]], const device float* COMB [[buffer(3)]],
                                 const device float* FN [[buffer(4)]], device float* PART [[buffer(5)]],
                                 device bfloat* XO [[buffer(6)]], const device bfloat* Y [[buffer(7)]],
                                 const device bfloat* SH [[buffer(8)]], constant int2& topk_rows [[buffer(9)]],
                                 uint2 tg [[threadgroup_position_in_grid]],
                                 uint2 tpos [[thread_position_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red[8][MIX + 1];
  const int j = int(tg.x), r = int(tg.y), topk = topk_rows.x;
  const uint t = tpos.x;
  const int col = 1024 * j + 4 * int(t);
  const int k = col / D, d0 = col % D;
  const device bfloat* x = X + size_t(r) * F;
  const device float* cm = COMB + r * S * S;
  float v[4];
  for (int i = 0; i < 4; i++) {
    const int d = d0 + i;
    const float b = topk > 0 ? combined(Y, SH, topk, r, d) : float(BR[size_t(r) * D + d]);
    float xs[S];
    for (int jj = 0; jj < S; jj++) xs[jj] = float(x[jj * D + d]);
    float mm = 0.0f;
    for (int jj = 0; jj < S; jj++) mm += cm[jj * S + k] * xs[jj];
    const bfloat o = bfloat(POST[r * S + k] * b + mm);
    XO[size_t(r) * F + col + i] = o;
    v[i] = float(o);
  }
  float acc[MIX + 1];
  acc[MIX] = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
  for (int m = 0; m < MIX; m++) {
    const device float* f = FN + size_t(m) * F + col;
    acc[m] = f[0] * v[0] + f[1] * v[1] + f[2] * v[2] + f[3] * v[3];
  }
  for (int m = 0; m <= MIX; m++) {
    const float s = simd_sum(acc[m]);
    if (lane == 0) red[sg][m] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (int(t) <= MIX) {
    float s = 0.0f;
    for (int q = 0; q < 8; q++) s += red[q][t];
    PART[(size_t(r) * SLICES + j) * (MIX + 1) + t] = s;
  }
}

// ds_hc_expand_mix's sums for a chunk: XR rows of a 1024-wide d slice (all streams) a threadgroup, FN read once (bfloat4/float4 vectorized, 100% bit-exact).
constant constexpr int XR = 4;
constant constexpr int DSLICES = D / 1024;

[[kernel]] void ds_hc_expand_mix_rows(const device bfloat* X [[buffer(0)]], const device bfloat* BR [[buffer(1)]],
                                      const device float* POST [[buffer(2)]], const device float* COMB [[buffer(3)]],
                                      const device float* FN [[buffer(4)]], device float* PART [[buffer(5)]],
                                      device bfloat* XO [[buffer(6)]], const device bfloat* Y [[buffer(7)]],
                                      const device bfloat* SH [[buffer(8)]], constant int2& topk_rows [[buffer(9)]],
                                      uint2 tg [[threadgroup_position_in_grid]],
                                      uint2 tpos [[thread_position_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red[8][XR][S][MIX + 1];
  const int q = int(tg.x), r0 = int(tg.y) * XR, topk = topk_rows.x;
  const int live = min(XR, topk_rows.y - r0);
  const uint t = tpos.x;
  const int d0 = 1024 * q + 4 * int(t);
  float v[XR][S][4];
  for (int rr = 0; rr < XR; rr++) {
    if (rr >= live) {
      for (int k = 0; k < S; k++)
        for (int i = 0; i < 4; i++) v[rr][k][i] = 0.0f;
      continue;
    }
    const int r = r0 + rr;
    const device bfloat* x = X + size_t(r) * F;
    const device float* cm = COMB + r * S * S;
    const device float* po = POST + r * S;
    float p[S];
    float cmat[S][S];
    for (int k = 0; k < S; k++) {
      p[k] = po[k];
      for (int jj = 0; jj < S; jj++) cmat[jj][k] = cm[jj * S + k];
    }
    float bv[4];
    if (topk > 0) {
      for (int i = 0; i < 4; i++) bv[i] = combined(Y, SH, topk, r, d0 + i);
    } else {
      const bfloat4 br4 = *(const device bfloat4*)(BR + size_t(r) * D + d0);
      bv[0] = float(br4.x); bv[1] = float(br4.y); bv[2] = float(br4.z); bv[3] = float(br4.w);
    }
    bfloat4 x4[S];
    for (int jj = 0; jj < S; jj++) x4[jj] = *(const device bfloat4*)(x + jj * D + d0);
    for (int k = 0; k < S; k++) {
      float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
      for (int jj = 0; jj < S; jj++) {
        const float w = cmat[jj][k];
        m0 += w * float(x4[jj].x);
        m1 += w * float(x4[jj].y);
        m2 += w * float(x4[jj].z);
        m3 += w * float(x4[jj].w);
      }
      const bfloat4 out4 = bfloat4(bfloat(p[k] * bv[0] + m0), bfloat(p[k] * bv[1] + m1),
                                   bfloat(p[k] * bv[2] + m2), bfloat(p[k] * bv[3] + m3));
      *(device bfloat4*)(XO + size_t(r) * F + k * D + d0) = out4;
      v[rr][k][0] = float(out4.x); v[rr][k][1] = float(out4.y);
      v[rr][k][2] = float(out4.z); v[rr][k][3] = float(out4.w);
    }
  }
  for (int k = 0; k < S; k++) {
    for (int m = 0; m < MIX; m++) {
      const float4 fv = *(const device float4*)(FN + size_t(m) * F + k * D + d0);
      for (int rr = 0; rr < XR; rr++) {
        const float s = simd_sum(fv.x * v[rr][k][0] + fv.y * v[rr][k][1] + fv.z * v[rr][k][2] + fv.w * v[rr][k][3]);
        if (lane == 0) red[sg][rr][k][m] = s;
      }
    }
    for (int rr = 0; rr < XR; rr++) {
      const float s = simd_sum(v[rr][k][0] * v[rr][k][0] + v[rr][k][1] * v[rr][k][1] + v[rr][k][2] * v[rr][k][2] +
                               v[rr][k][3] * v[rr][k][3]);
      if (lane == 0) red[sg][rr][k][MIX] = s;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int e = int(t); e < XR * S * (MIX + 1); e += 256) {
    const int m = e % (MIX + 1), k = (e / (MIX + 1)) % S, rr = e / ((MIX + 1) * S);
    if (rr >= live) continue;
    float s = 0.0f;
    for (int w = 0; w < 8; w++) s += red[w][rr][k][m];
    PART[(size_t(r0 + rr) * SLICES + k * DSLICES + q) * (MIX + 1) + m] = s;
  }
}

// A threadgroup of 1024 a row: (MIX) the boundary's pre, post and Sinkhorn comb; the streams collapsed and normed.
template <bool MIXES>
[[kernel]] void ds_hc_boundary(const device bfloat* X [[buffer(0)]], const device float* PART [[buffer(1)]],
                               const device float* BASE [[buffer(2)]], const device float* SCALE [[buffer(3)]],
                               const device float* PRE_IN [[buffer(4)]], const device bfloat* NORMW [[buffer(5)]],
                               constant HcArgs& a [[buffer(6)]], device float* PRE_OUT [[buffer(7)]],
                               device float* POST_OUT [[buffer(8)]], device float* COMB_OUT [[buffer(9)]],
                               device bfloat* NORMED [[buffer(10)]], uint r [[threadgroup_position_in_grid]],
                               uint t [[thread_position_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red[32][MIX + 1];
  threadgroup float tot[MIX + 1];
  threadgroup float pre_in[S];
  const device bfloat* x = X + size_t(r) * F;
  // the mixes' totals beside the previous boundary's lagged collapse, which overlaps the split's rms reduction
  if (MIXES && int(t) <= MIX) {
    float s = 0.0f;
    for (int j = 0; j < SLICES; j++) s += PART[(size_t(r) * SLICES + j) * (MIX + 1) + t];
    tot[t] = s;
  }
  if (t < uint(S)) pre_in[t] = PRE_IN[r * S + t];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float ys[5];
  float ss = 0.0f;
  for (int i = 0; i < 5; i++) {
    const int d = int(t) + 1024 * i;
    float y = 0.0f;
    for (int s = 0; s < S; s++) y += pre_in[s] * float(x[s * D + d]);
    ys[i] = bf_round(y);
    ss += ys[i] * ys[i];
  }
  const float s1 = simd_sum(ss);
  if (lane == 0) red[sg][0] = s1;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // the split on simdgroup 0: a pre and post a lane (0-3), a comb cell a lane (0-15), row and column sums by xor
  if (MIXES && sg == 0) {
    const float rs = precise::rsqrt(tot[MIX] / float(F) + a.eps);
    if (lane < uint(S)) {
      PRE_OUT[r * S + lane] = 1.0f / (1.0f + precise::exp(-(tot[lane] * rs * SCALE[0] + BASE[lane]))) + a.hc_eps;
      POST_OUT[r * S + lane] = 2.0f / (1.0f + precise::exp(-(tot[S + lane] * rs * SCALE[1] + BASE[S + lane])));
    }
    const bool act = lane < uint(S * S);
    const uint cell = act ? lane : 0;
    const float v = tot[2 * S + cell] * rs * SCALE[2] + BASE[2 * S + cell];
    float mx = max(v, simd_shuffle_xor(v, ushort(1)));
    mx = max(mx, simd_shuffle_xor(mx, ushort(2)));
    const float e = precise::exp(v - mx);
    float row = e + simd_shuffle_xor(e, ushort(1));
    row = row + simd_shuffle_xor(row, ushort(2));
    float cm = act ? e / row + a.hc_eps : 0.0f;
    for (int it = 0; it < a.iters; it++) {
      if (it > 0) {
        float rsum = cm + simd_shuffle_xor(cm, ushort(1));
        rsum = rsum + simd_shuffle_xor(rsum, ushort(2));
        cm = act ? cm / (rsum + a.hc_eps) : 0.0f;
      }
      float csum = cm + simd_shuffle_xor(cm, ushort(4));
      csum = csum + simd_shuffle_xor(csum, ushort(8));
      cm = act ? cm / (csum + a.hc_eps) : 0.0f;
    }
    if (act) COMB_OUT[r * S * S + lane] = cm;
  }
  if (t == 32) {  // simdgroup 1, while simdgroup 0 runs the split
    float s = 0.0f;
    for (int k = 0; k < 32; k++) s += red[k][0];
    pre_in[0] = precise::rsqrt(s / float(D) + a.eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = pre_in[0];
  for (int i = 0; i < 5; i++) {
    const int d = int(t) + 1024 * i;
    NORMED[size_t(r) * D + d] = bfloat(float(NORMW[d]) * (ys[i] * inv));
  }
}

template [[host_name("ds_hc_boundary")]] [[kernel]] decltype(ds_hc_boundary<true>) ds_hc_boundary<true>;
template [[host_name("ds_hc_collapse")]] [[kernel]] decltype(ds_hc_boundary<false>) ds_hc_boundary<false>;

// ds_hc_expand_mix's expand, then ds_hc_boundary's collapse and norm, in one threadgroup of 1024 a row: the streams
// expanded into XO (the bf16 written is what the collapse reads), collapsed with PRE_IN and normed into NORMED. The
// mixes' sums (ds_hc_mix_part over XO) and their split (ds_hc_split) follow beside the next stages: nothing before
// the next boundary reads them.
[[kernel]] void ds_hc_step(const device bfloat* X [[buffer(0)]], const device bfloat* BR [[buffer(1)]],
                           const device float* POST [[buffer(2)]], const device float* COMB [[buffer(3)]],
                           const device float* PRE_IN [[buffer(4)]], const device bfloat* NORMW [[buffer(5)]],
                           device bfloat* XO [[buffer(6)]], const device bfloat* Y [[buffer(7)]],
                           const device bfloat* SH [[buffer(8)]], constant int2& topk_rows [[buffer(9)]],
                           device bfloat* NORMED [[buffer(10)]], constant HcArgs& a [[buffer(11)]],
                           uint r [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red[32];
  threadgroup float pre_in[S];
  threadgroup float post_s[S];
  threadgroup float cm_s[S * S];
  const int topk = topk_rows.x;
  const device bfloat* x = X + size_t(r) * F;
  if (t < uint(S)) {
    pre_in[t] = PRE_IN[r * S + t];
    post_s[t] = POST[r * S + t];
  }
  if (t < uint(S * S)) cm_s[t] = COMB[r * S * S + t];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float ys[5];
  float ss = 0.0f;
  for (int i = 0; i < 5; i++) {
    const int d = int(t) + 1024 * i;
    const float b = topk > 0 ? combined(Y, SH, topk, int(r), d) : float(BR[size_t(r) * D + d]);
    float xs[S];
    for (int jj = 0; jj < S; jj++) xs[jj] = float(x[jj * D + d]);
    float o[S];
    for (int k = 0; k < S; k++) {
      float mm = 0.0f;
      for (int jj = 0; jj < S; jj++) mm += cm_s[jj * S + k] * xs[jj];
      const bfloat ob = bfloat(post_s[k] * b + mm);
      XO[size_t(r) * F + k * D + d] = ob;
      o[k] = float(ob);
    }
    float y = 0.0f;
    for (int s = 0; s < S; s++) y += pre_in[s] * o[s];
    ys[i] = bf_round(y);
    ss += ys[i] * ys[i];
  }
  const float s1 = simd_sum(ss);
  if (lane == 0) red[sg] = s1;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 32) {
    float s = 0.0f;
    for (int k = 0; k < 32; k++) s += red[k];
    pre_in[0] = precise::rsqrt(s / float(D) + a.eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = pre_in[0];
  for (int i = 0; i < 5; i++) {
    const int d = int(t) + 1024 * i;
    NORMED[size_t(r) * D + d] = bfloat(float(NORMW[d]) * (ys[i] * inv));
  }
}

// ds_hc_boundary's mixes alone, a simdgroup a row: the slices' totals, then the pre, post and Sinkhorn comb.
[[kernel]] void ds_hc_split(const device float* PART [[buffer(0)]], const device float* BASE [[buffer(1)]],
                            const device float* SCALE [[buffer(2)]], constant HcArgs& a [[buffer(3)]],
                            device float* PRE_OUT [[buffer(4)]], device float* POST_OUT [[buffer(5)]],
                            device float* COMB_OUT [[buffer(6)]], uint r [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tot[MIX + 1];
  if (int(lane) <= MIX) {
    float s = 0.0f;
    for (int j = 0; j < SLICES; j++) s += PART[(size_t(r) * SLICES + j) * (MIX + 1) + lane];
    tot[lane] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float rs = precise::rsqrt(tot[MIX] / float(F) + a.eps);
  if (lane < uint(S)) {
    PRE_OUT[r * S + lane] = 1.0f / (1.0f + precise::exp(-(tot[lane] * rs * SCALE[0] + BASE[lane]))) + a.hc_eps;
    POST_OUT[r * S + lane] = 2.0f / (1.0f + precise::exp(-(tot[S + lane] * rs * SCALE[1] + BASE[S + lane])));
  }
  const bool act = lane < uint(S * S);
  const uint cell = act ? lane : 0;
  const float v = tot[2 * S + cell] * rs * SCALE[2] + BASE[2 * S + cell];
  float mx = max(v, simd_shuffle_xor(v, ushort(1)));
  mx = max(mx, simd_shuffle_xor(mx, ushort(2)));
  const float e = precise::exp(v - mx);
  float row = e + simd_shuffle_xor(e, ushort(1));
  row = row + simd_shuffle_xor(row, ushort(2));
  float cm = act ? e / row + a.hc_eps : 0.0f;
  for (int it = 0; it < a.iters; it++) {
    if (it > 0) {
      float rsum = cm + simd_shuffle_xor(cm, ushort(1));
      rsum = rsum + simd_shuffle_xor(rsum, ushort(2));
      cm = act ? cm / (rsum + a.hc_eps) : 0.0f;
    }
    float csum = cm + simd_shuffle_xor(cm, ushort(4));
    csum = csum + simd_shuffle_xor(csum, ushort(8));
    cm = act ? cm / (csum + a.hc_eps) : 0.0f;
  }
  if (act) COMB_OUT[r * S * S + lane] = cm;
}

// Each row's greatest logit's index (the lowest among equals), or ~0 when one of its logits is not finite (the host
// then reads the row itself): a threadgroup of 1024 a row, a thread every 1024th logit.
[[kernel]] void ds_argmax(const device bfloat* L [[buffer(0)]], device uint* OUT [[buffer(1)]],
                          constant int& n [[buffer(2)]], uint r [[threadgroup_position_in_grid]],
                          uint t [[thread_position_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float bv[32];
  threadgroup uint bi[32];
  threadgroup uint bad[32];
  const device bfloat* l = L + size_t(r) * n;
  float v = -INFINITY;
  uint id = 0xFFFFFFFFu;
  uint nf = 0u;
  for (int i = int(t); i < n; i += 1024) {
    const bfloat h = l[i];
    if ((as_type<ushort>(h) & 0x7f80) == 0x7f80) nf = 1u;
    const float x = float(h);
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
  nf = simd_or(nf);
  if (lane == 0) {
    bv[sg] = v;
    bi[sg] = id;
    bad[sg] = nf;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0) {
    float b = bv[0];
    uint k = bi[0], f = bad[0];
    for (int g = 1; g < 32; g++) {
      f |= bad[g];
      if (bv[g] > b || (bv[g] == b && bi[g] < k)) {
        b = bv[g];
        k = bi[g];
      }
    }
    OUT[r] = f != 0u ? 0xFFFFFFFFu : k;
  }
}

// ---------------------------------------------------------------- norms, projections, rope, quantize steps

struct RowsArgs {
  int n;         // row width
  int x_stride;  // values between rows
  int y_stride;
  float eps;
};

// y = norm(x) * w, rms over n (in place allowed); a threadgroup of 256 a row.
// 1-read register cache for n <= 5120 (halves x DRAM traffic, 100% bit-exact).
[[kernel]] void ds_rms(const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]],
                       device bfloat* Y [[buffer(2)]], constant RowsArgs& a [[buffer(3)]],
                       uint r [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red[8];
  const device bfloat* x = X + size_t(r) * a.x_stride;
  float ss = 0.0f;
  if (a.n <= 5120) {
    float xv[20];
    int cnt = 0;
    for (int i = int(t); i < a.n; i += 256) {
      const float v = float(x[i]);
      xv[cnt++] = v;
      ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (int k = 0; k < 8; k++) tot += red[k];
    const float inv = precise::rsqrt(tot / float(a.n) + a.eps);
    device bfloat* y = Y + size_t(r) * a.y_stride;
    cnt = 0;
    for (int i = int(t); i < a.n; i += 256) y[i] = bfloat(float(W[i]) * (xv[cnt++] * inv));
    return;
  }
  for (int i = int(t); i < a.n; i += 256) {
    const float v = float(x[i]);
    ss += v * v;
  }
  ss = simd_sum(ss);
  if (lane == 0) red[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (int k = 0; k < 8; k++) tot += red[k];
  const float inv = precise::rsqrt(tot / float(a.n) + a.eps);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device bfloat* y = Y + size_t(r) * a.y_stride;
  for (int i = int(t); i < a.n; i += 256) y[i] = bfloat(float(W[i]) * (float(x[i]) * inv));
}

struct GemvArgs {
  int rows;
  int n;
  int k;
  int group_n;   // outputs that share one x slice (n for an ordinary matrix; o_rank for wo_a's groups)
  int x_stride;  // values between x rows
  int y_stride;
};

// y[r, j] = sum_k x[r, (j / group_n) * k + kk] W[j, kk]: bf16 weights, fp32 sums; a column a simdgroup, 8 rows.
// RT rows a threadgroup (8; 1: a row each, so a window's rows run side by side instead of one after another in a lane).
template <typename XT, typename YT, int RT = 8>
[[kernel]] void ds_gemv(const device XT* X [[buffer(0)]], const device bfloat* W [[buffer(1)]],
                        device YT* Y [[buffer(2)]], constant GemvArgs& a [[buffer(3)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]]) {
  const int j = int(tg.x) * 8 + int(sg);
  if (j >= a.n) return;
  const int r0 = int(tg.y) * RT;
  const int nr = min(RT, a.rows - r0);
  const device bfloat* w = W + size_t(j) * a.k;
  const int xo = (j / a.group_n) * a.k;
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  // 8 consecutive inputs a lane a step (k is a multiple of 256 at every shape this family multiplies)
  for (int kk = int(lane) * 8; kk < a.k; kk += 256) {
    float wv[8];
    for (int u = 0; u < 8; u++) wv[u] = float(w[kk + u]);
    for (int i = 0; i < nr; i++) {
      const device XT* xr = X + size_t(r0 + i) * a.x_stride + xo + kk;
      float part = 0.0f;
      for (int u = 0; u < 8; u++) part += float(xr[u]) * wv[u];
      acc[i] += part;
    }
  }
  for (int i = 0; i < nr; i++) {
    const float s = simd_sum(acc[i]);
    if (lane == 0) Y[size_t(r0 + i) * a.y_stride + j] = YT(s);
  }
}

// ds_gemv's sums for a chunk over one x slice (group_n = n): 4 columns a simdgroup, each x value read once for them.
template <typename XT, typename YT>
[[kernel]] void ds_gemv_cols(const device XT* X [[buffer(0)]], const device bfloat* W [[buffer(1)]],
                             device YT* Y [[buffer(2)]], constant GemvArgs& a [[buffer(3)]],
                             uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr int NC = 4;
  const int j0 = (int(tg.x) * 8 + int(sg)) * NC;
  if (j0 >= a.n) return;
  const int nc = min(NC, a.n - j0);
  const int r0 = int(tg.y) * 8;
  const int nr = min(8, a.rows - r0);
  float acc[NC][8];
  for (int c = 0; c < NC; c++)
    for (int i = 0; i < 8; i++) acc[c][i] = 0.0f;
  for (int kk = int(lane) * 8; kk < a.k; kk += 256) {
    float wv[NC][8];
    for (int c = 0; c < NC; c++) {
      const device bfloat* w = W + size_t(min(j0 + c, a.n - 1)) * a.k + kk;
      for (int u = 0; u < 8; u++) wv[c][u] = float(w[u]);
    }
    for (int i = 0; i < nr; i++) {
      const device XT* xr = X + size_t(r0 + i) * a.x_stride + kk;
      float xv[8];
      for (int u = 0; u < 8; u++) xv[u] = float(xr[u]);
      for (int c = 0; c < NC; c++) {
        float part = 0.0f;
        for (int u = 0; u < 8; u++) part += xv[u] * wv[c][u];
        acc[c][i] += part;
      }
    }
  }
  for (int c = 0; c < nc; c++)
    for (int i = 0; i < nr; i++) {
      const float s = simd_sum(acc[c][i]);
      if (lane == 0) Y[size_t(r0 + i) * a.y_stride + j0 + c] = YT(s);
    }
}

template [[host_name("ds_gemv_cols_bf_f32")]] [[kernel]]
decltype(ds_gemv_cols<bfloat, float>) ds_gemv_cols<bfloat, float>;
template [[host_name("ds_gemv_bf_bf")]] [[kernel]] decltype(ds_gemv<bfloat, bfloat>) ds_gemv<bfloat, bfloat>;
template [[host_name("ds_gemv_bf_f32")]] [[kernel]] decltype(ds_gemv<bfloat, float>) ds_gemv<bfloat, float>;
template [[host_name("ds_gemv_row_bf_f32")]] [[kernel]] decltype(ds_gemv<bfloat, float, 1>) ds_gemv<bfloat, float, 1>;

// Reads of each item's `bytes` (item y at ids[y] * bytes, or y * bytes without ids), a measurement (TF_DS_LAT).
// mode 0: one word every `stride` bytes, 32 a thread. mode 1: all of it, a thread its own `stride` contiguous bytes in
// 16-byte loads. mode 2: all of it, a simdgroup's lanes side by side (512 bytes a step), `stride` / 16 steps a thread.
struct TouchArgs {
  uint bytes;
  uint stride;
  uint indexed;
  uint mode;
};
[[kernel]] void ds_touch(const device uint* X [[buffer(0)]], device uint* OUT [[buffer(1)]], constant TouchArgs& a [[buffer(2)]],
                         const device uint* IDS [[buffer(3)]], uint2 gid [[thread_position_in_grid]]) {
  const size_t base = size_t(a.indexed != 0 ? IDS[gid.y] : gid.y) * a.bytes;
  const device uchar* x = (const device uchar*)X + base;
  uint sum = 0;
  if (a.mode == 0) {
    for (uint i = 0; i < 32u; i++) {
      const uint at = (gid.x * 32u + i) * a.stride;
      if (at < a.bytes) sum += *(const device uint*)(x + at);
    }
  } else if (a.mode == 1) {
    const uint first = gid.x * a.stride;
    uint4 acc = uint4(0);
    for (uint at = first; at < first + a.stride && at + 16u <= a.bytes; at += 16u) acc += *(const device uint4*)(x + at);
    sum = acc.x + acc.y + acc.z + acc.w;
  } else {
    const uint steps = a.stride / 16u, sg = gid.x / 32u, lane = gid.x % 32u;
    uint4 acc = uint4(0);
    for (uint i = 0; i < steps; i++) {
      const uint at = ((sg * steps + i) * 32u + lane) * 16u;
      if (at + 16u <= a.bytes) acc += *(const device uint4*)(x + at);
    }
    sum = acc.x + acc.y + acc.z + acc.w;
  }
  if (sum == 0x9e3779b9u) OUT[0] = sum;
}

// Y [rows, n] (bf16, rows `pitch` apart) = the sum, in order, of `segs` stretches' fp32 sums P [segs, rows, n]
// (affine_mm's depth stretches): four columns a thread.
struct SegArgs {
  int n, rows, segs, pitch;
};
[[kernel]] void ds_sum_segs(const device float* P [[buffer(0)]], device bfloat* Y [[buffer(1)]],
                            constant SegArgs& a [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  const int c = int(gid.x) * 4, r = int(gid.y);
  if (c >= a.n || r >= a.rows) return;
  const size_t at = size_t(r) * a.n + c, each = size_t(a.rows) * a.n;
  float4 sum = float4(0.0f);
  for (int s = 0; s < a.segs; s++) sum += *(const device float4*)(P + size_t(s) * each + at);
  device bfloat* y = Y + size_t(r) * a.pitch + c;
  y[0] = bfloat(sum.x);
  y[1] = bfloat(sum.y);
  y[2] = bfloat(sum.z);
  y[3] = bfloat(sum.w);
}

// x = bf16(x * c) in place: a bf16 tensor times a Python float, as the reference scales the indexer's weights.
[[kernel]] void ds_scale(device bfloat* X [[buffer(0)]], constant float& c [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  X[i] = bfloat(float(X[i]) * c);
}

struct RopeArgs {
  int heads;
  int stride;   // values between heads (rows are heads * stride apart)
  int offset;   // the rotated dims' first, inside a head
  int inverse;
};

// Adjacent pairs of a head's last 64 dims rotated by position * freq (torch.polar's complex product), bf16 out.
[[kernel]] void ds_rope(device bfloat* X [[buffer(0)]], const device int* POS [[buffer(1)]],
                        const device float* FREQ [[buffer(2)]], constant RopeArgs& a [[buffer(3)]],
                        uint3 g [[thread_position_in_grid]]) {
  const int i = int(g.x), h = int(g.y), r = int(g.z);
  device bfloat* x = X + (size_t(r) * a.heads + h) * a.stride + a.offset + 2 * i;
  const float ang = float(POS[r]) * FREQ[i];
  const float cs = precise::cos(ang);
  const float sn = a.inverse ? -precise::sin(ang) : precise::sin(ang);
  const float re = float(x[0]), im = float(x[1]);
  x[0] = bfloat(re * cs - im * sn);
  x[1] = bfloat(re * sn + im * cs);
}

// act_quant's fused quantize-dequantize: fp8 e4m3 with a power-of-two scale a block of 32, in place.
[[kernel]] void ds_fp8_qdq(device bfloat* X [[buffer(0)]], uint b [[thread_position_in_grid]]) {
  device bfloat* x = X + size_t(b) * 32;
  float amax = 0.0f;
  for (int i = 0; i < 32; i++) amax = max(amax, fabs(float(x[i])));
  const float s = pow2_ceil(max(amax, 1e-4f) / 448.0f);
  for (int i = 0; i < 32; i++) x[i] = bfloat(e4m3_round(clamp(float(x[i]) / s, -448.0f, 448.0f)) * s);
}

// fp4_act_quant's: e2m1 with a block of `block` (32 with an e8m0 scale, 16 with an e4m3 one), in place.
[[kernel]] void ds_fp4_qdq(device bfloat* X [[buffer(0)]], constant int& e4m3_scale [[buffer(1)]],
                           uint b [[thread_position_in_grid]]) {
  const int block = e4m3_scale ? 16 : 32;
  device bfloat* x = X + size_t(b) * block;
  float amax = 0.0f;
  for (int i = 0; i < block; i++) amax = max(amax, fabs(float(x[i])));
  const float s = e4m3_scale ? e4m3_round(max(amax, 6.0f * 0.001953125f) / 6.0f) : pow2_ceil(max(amax, 6.0f * 1.1754944e-38f) / 6.0f);
  for (int i = 0; i < block; i++) x[i] = bfloat(e2m1_round(clamp(float(x[i]) / s, -6.0f, 6.0f)) * s);
}

struct CopyArgs {
  int width;  // values a row
  int ring;   // destination rows (index = pos % ring); 0: index = pos
};

// Rows into a cache at their positions (a ring when `ring` > 0).
[[kernel]] void ds_put_rows(const device bfloat* SRC [[buffer(0)]], const device int* POS [[buffer(1)]],
                            device bfloat* DST [[buffer(2)]], constant CopyArgs& a [[buffer(3)]],
                            uint2 g [[thread_position_in_grid]]) {
  const int p = POS[g.y];
  const int at = a.ring > 0 ? p % a.ring : p;
  DST[size_t(at) * a.width + g.x] = SRC[size_t(g.y) * a.width + g.x];
}

// f32 rows into a ring at their positions.
[[kernel]] void ds_put_rows_f32(const device float* SRC [[buffer(0)]], const device int* POS [[buffer(1)]],
                                device float* DST [[buffer(2)]], constant CopyArgs& a [[buffer(3)]],
                                uint2 g [[thread_position_in_grid]]) {
  const int p = POS[g.y];
  DST[size_t(p % a.ring) * a.width + g.x] = SRC[size_t(g.y) * a.width + g.x];
}

// ds_put_rows's inverse: rows of a ring at their positions, back out (a prompt pass's kept layer inputs).
[[kernel]] void ds_take_rows(const device ushort* SRC [[buffer(0)]], const device int* POS [[buffer(1)]],
                             device ushort* DST [[buffer(2)]], constant CopyArgs& a [[buffer(3)]],
                             uint2 g [[thread_position_in_grid]]) {
  const int p = POS[g.y];
  const int at = a.ring > 0 ? p % a.ring : p;
  DST[size_t(g.y) * a.width + g.x] = SRC[size_t(at) * a.width + g.x];
}

// Rows from one buffer to another as they are, `width` 16-bit words a row (SRC bound at its first row).
[[kernel]] void ds_copy_rows(const device ushort* SRC [[buffer(0)]], device ushort* DST [[buffer(1)]],
                             constant int& width [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
  DST[size_t(g.y) * width + g.x] = SRC[size_t(g.y) * width + g.x];
}

// Positions first, first + 1, ...
[[kernel]] void ds_iota(device int* POS [[buffer(0)]], constant int& first [[buffer(1)]],
                        uint g [[thread_position_in_grid]]) {
  POS[g] = first + int(g);
}

struct RingCopyArgs {
  int start_pos;
  int count;
  int src_ring;
  int dst_ring;
};

// Copies `count` HD-wide rows for positions [start_pos, start_pos + count) between two ring buffers.
[[kernel]] void ds_copy_ring(const device bfloat* SRC [[buffer(0)]], device bfloat* DST [[buffer(1)]],
                             constant RingCopyArgs& a [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
  const int p = a.start_pos + int(g.y);
  DST[size_t(p % a.dst_ring) * HD + g.x] = SRC[size_t(p % a.src_ring) * HD + g.x];
}

// ---------------------------------------------------------------- compressor

struct PoolArgs {
  int first;  // the first group to pool
  int ring;   // the projection ring's rows
};

struct PoolChunkArgs {
  int first;  // first group to pool
  int base;   // first token position held in CPROJ / CSCORE
  int ring;   // cache ring size for fallback boundary token (base - 1 when base is odd)
};

// Direct chunk ratio-2 pooling from scratch CPROJ/CSCORE (falling back to RING_KV/RING_SC only for odd boundary base-1).
// Supports arbitrary chunk sizes (> 4096) and eliminates full-chunk proj_kv/proj_score ring copies (100% bit-exact).
[[kernel]] void ds_pool2_chunk(const device float* CPROJ [[buffer(0)]], const device float* CSCORE [[buffer(1)]],
                               const device float* RING_KV [[buffer(2)]], const device float* RING_SC [[buffer(3)]],
                               device bfloat* OUT [[buffer(4)]], constant PoolChunkArgs& a [[buffer(5)]],
                               uint2 g [[thread_position_in_grid]]) {
  const int d = int(g.x), grp = a.first + int(g.y);
  const int p0 = 2 * grp, p1 = p0 + 1;
  const float s0 = p0 >= a.base ? CSCORE[size_t(p0 - a.base) * HD + d] : RING_SC[size_t(p0 % a.ring) * HD + d];
  const float s1 = p1 >= a.base ? CSCORE[size_t(p1 - a.base) * HD + d] : RING_SC[size_t(p1 % a.ring) * HD + d];
  const float v0 = p0 >= a.base ? CPROJ[size_t(p0 - a.base) * HD + d] : RING_KV[size_t(p0 % a.ring) * HD + d];
  const float v1 = p1 >= a.base ? CPROJ[size_t(p1 - a.base) * HD + d] : RING_KV[size_t(p1 % a.ring) * HD + d];
  const float m = max(s0, s1);
  const float e0 = precise::exp(s0 - m), e1 = precise::exp(s1 - m);
  const float sum = e0 + e1;
  OUT[size_t(g.y) * HD + d] = bfloat(v0 * (e0 / sum) + v1 * (e1 / sum));
}

// Groups of 2 positions pooled by their learned softmax gate (fp32), bf16 out: OUT[g - first] for each group.
[[kernel]] void ds_pool2(const device float* KV [[buffer(0)]], const device float* SC [[buffer(1)]],
                         device bfloat* OUT [[buffer(2)]], constant PoolArgs& a [[buffer(3)]],
                         uint2 g [[thread_position_in_grid]]) {
  const int d = int(g.x), grp = a.first + int(g.y);
  const int p0 = (2 * grp) % a.ring, p1 = (2 * grp + 1) % a.ring;
  const float s0 = SC[size_t(p0) * HD + d], s1 = SC[size_t(p1) * HD + d];
  const float m = max(s0, s1);
  const float e0 = precise::exp(s0 - m), e1 = precise::exp(s1 - m);
  const float sum = e0 + e1;
  const float v = KV[size_t(p0) * HD + d] * (e0 / sum) + KV[size_t(p1) * HD + d] * (e1 / sum);
  OUT[size_t(g.y) * HD + d] = bfloat(v);
}

// Single-dispatch multi-stream scatter puts and pool2 for compress() (100% bit-exact).
[[kernel]] void ds_put_rows_batch(const device bfloat* SRC [[buffer(0)]], const device int* POS [[buffer(1)]],
                                  constant ulong* DSTS [[buffer(2)]], const device uchar* ROW_SEG [[buffer(3)]],
                                  constant CopyArgs& a [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
  const int p = POS[g.y];
  const int at = a.ring > 0 ? p % a.ring : p;
  device bfloat* DST = (device bfloat*)DSTS[ROW_SEG[g.y]];
  DST[size_t(at) * a.width + g.x] = SRC[size_t(g.y) * a.width + g.x];
}

[[kernel]] void ds_put_rows_f32_batch(const device float* SRC [[buffer(0)]], const device int* POS [[buffer(1)]],
                                      constant ulong* DSTS [[buffer(2)]], const device uchar* ROW_SEG [[buffer(3)]],
                                      constant CopyArgs& a [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
  const int p = POS[g.y];
  device float* DST = (device float*)DSTS[ROW_SEG[g.y]];
  DST[size_t(p % a.ring) * a.width + g.x] = SRC[size_t(g.y) * a.width + g.x];
}

[[kernel]] void ds_pool2_batch(constant ulong* KVS [[buffer(0)]], constant ulong* SCS [[buffer(1)]],
                               const device int* GIDX [[buffer(2)]], const device uchar* GSEG [[buffer(3)]],
                               device bfloat* OUT [[buffer(4)]], constant int& ring [[buffer(5)]],
                               uint2 g [[thread_position_in_grid]]) {
  const int d = int(g.x), k = int(g.y);
  const int seg = int(GSEG[k]), grp = GIDX[k];
  const device float* KV = (const device float*)KVS[seg];
  const device float* SC = (const device float*)SCS[seg];
  const int p0 = (2 * grp) % ring, p1 = (2 * grp + 1) % ring;
  const float s0 = SC[size_t(p0) * HD + d], s1 = SC[size_t(p1) * HD + d];
  const float m = max(s0, s1);
  const float e0 = precise::exp(s0 - m), e1 = precise::exp(s1 - m);
  const float sum = e0 + e1;
  const float v = KV[size_t(p0) * HD + d] * (e0 / sum) + KV[size_t(p1) * HD + d] * (e1 / sum);
  OUT[size_t(k) * HD + d] = bfloat(v);
}
