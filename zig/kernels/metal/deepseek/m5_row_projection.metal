// Affine 2- to 8-bit row projections without tensor units: RPS columns a simdgroup, MB rows a weight read.
#include <metal_stdlib>
using namespace metal;

// fp4 e2m1 codes (BITS 14: four bits stored, a table's values): DeepSeek's release holds its routed experts this way,
// two codes a byte (the even column low), one e8m0 scale a 32 columns. The coded kernels take them: the scale bytes
// as the codes, a table of the powers of two (and no bias) as the pairs.
constant float TF_FP4[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f, -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
// The bits a code takes in the weights.
#define TF_RP_SB(BITS) ((BITS) == 14 ? 4 : (BITS))

// 2^-e, exact: a code read in place at bit e times its input scaled by 2^-e is the same product.
inline float tf_rp_p2(int e) { return as_type<float>(uint(127 - e) << 23); }

// 16 bf16 inputs as floats (scaled to the nibble positions at 4 bits) and their group sum: fp32 in order, or rounded to bf16 at each add (BF16SUM, the Nemotron expert convention).
template <int BITS, bool BF16SUM>
inline float tf_rp_load16(const device bfloat* x, thread float* xt) {
  float sum = 0.0f;
  const device uint4* xv = (const device uint4*)x;
  for (int h = 0; h < 2; h++) {
    const uint4 w = xv[h];
    for (int p = 0; p < 2; p++) {
      const int i = 8 * h + 4 * p;
      const uint u0 = w[2 * p], u1 = w[2 * p + 1];
      const bfloat a = as_type<bfloat>(ushort(u0 & 0xffffu));
      const bfloat b = as_type<bfloat>(ushort(u0 >> 16));
      const bfloat c = as_type<bfloat>(ushort(u1 & 0xffffu));
      const bfloat d = as_type<bfloat>(ushort(u1 >> 16));
      if (BITS != 14) {
        if (BF16SUM) sum += float(bfloat(float(bfloat(float(bfloat(float(a) + float(b))) + float(c))) + float(d)));
        else { sum += float(a); sum += float(b); sum += float(c); sum += float(d); }
      }
      xt[i] = BITS == 2 ? float(a) * tf_rp_p2(2 * i) : float(a);
      xt[i + 1] = BITS == 4 ? float(b) / 16.0f : BITS == 2 ? float(b) * tf_rp_p2(2 * i + 2) : float(b);
      xt[i + 2] = BITS == 4 ? float(c) / 256.0f : BITS == 2 ? float(c) * tf_rp_p2(2 * i + 4) : float(c);
      xt[i + 3] = BITS == 4 ? float(d) / 4096.0f : BITS == 2 ? float(d) * tf_rp_p2(2 * i + 6) : float(d);
    }
  }
  return sum;
}

// MB rows' dots with 16 codes (3, 5, 6 bits: 8, 8, 4 codes in 3, 5, 3 bytes), unpacked once; sums in one order.
template <int MB, int BITS>
inline void tf_rp_qdot16(const device uint8_t* w, const thread float (*xt)[16], float scale, float bias,
                         const thread float* sum, thread float* out) {
  float q[16];
  if (BITS == 2) {
    const uint v = *(const device uint*)w;
    for (int i = 0; i < 16; i++) q[i] = float(v & (3u << (2 * i)));
  } else if (BITS == 4) {
    const uint2 vw = *(const device uint2*)w;
    for (int h = 0; h < 2; h++) {
      const uint u = vw[h];
      const int v0 = int(u & 0xffffu), v1 = int(u >> 16);
      q[8 * h + 0] = float(v0 & 0x000f); q[8 * h + 1] = float(v0 & 0x00f0); q[8 * h + 2] = float(v0 & 0x0f00); q[8 * h + 3] = float(v0 & 0xf000);
      q[8 * h + 4] = float(v1 & 0x000f); q[8 * h + 5] = float(v1 & 0x00f0); q[8 * h + 6] = float(v1 & 0x0f00); q[8 * h + 7] = float(v1 & 0xf000);
    }
  } else if (BITS == 6) {
    for (int i = 0; i < 4; i++) {
      const device uint8_t* p = w + 3 * i;
      q[4 * i] = float(p[0] & 0x3f);
      q[4 * i + 1] = float(((p[0] >> 6) & 0x03) | ((p[1] & 0x0f) << 2));
      q[4 * i + 2] = float(((p[1] >> 4) & 0x0f) | ((p[2] & 0x03) << 4));
      q[4 * i + 3] = float((p[2] >> 2) & 0x3f);
    }
  } else if (BITS == 3) {
    for (int i = 0; i < 2; i++) {
      const device uint8_t* p = w + 3 * i;
      const uint v = uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16);
      for (int j = 0; j < 8; j++) q[8 * i + j] = float((v >> (3 * j)) & 7u);
    }
  } else if (BITS == 5) {
    for (int i = 0; i < 2; i++) {
      const device uint8_t* p = w + 5 * i;
      const uint lo = uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24), hi = p[4];
      for (int j = 0; j < 6; j++) q[8 * i + j] = float((lo >> (5 * j)) & 31u);
      q[8 * i + 6] = float(((lo >> 30) | (hi << 2)) & 31u);
      q[8 * i + 7] = float(hi >> 3);
    }
  } else if (BITS == 14) {
    const uint2 ws = *(const device uint2*)w;
    for (int i = 0; i < 2; i++) {
      const uint v = ws[i];
      for (int j = 0; j < 8; j++) q[8 * i + j] = TF_FP4[(v >> (4 * j)) & 15u];
    }
  } else {
    const uint4 vw = *(const device uint4*)w;
    for (int i = 0; i < 4; i++) {
      const uchar4 b = as_type<uchar4>(vw[i]);
      q[4 * i + 0] = float(b.x); q[4 * i + 1] = float(b.y); q[4 * i + 2] = float(b.z); q[4 * i + 3] = float(b.w);
    }
  }
  for (int b = 0; b < MB; b++) {
    float accum = 0.0f;
    for (int i = 0; i < 4; i++)
      accum += (xt[b][4 * i] * q[4 * i] + xt[b][4 * i + 1] * q[4 * i + 1] +
                xt[b][4 * i + 2] * q[4 * i + 2] + xt[b][4 * i + 3] * q[4 * i + 3]);
    if (BITS == 14) out[b] += scale * accum;
    else out[b] += scale * accum + sum[b] * bias;
  }
}

// RPS output columns of MB rows: lanes split K in 16-input pieces (512 a pass, then a tail), one simd_sum a (row, column).
template <int MB> struct TfRpRows { const device bfloat* x[MB]; };

template <int RPS, int MB, int BITS, bool BF16SUM>
inline void tf_rp_rows_at(const device uint8_t* w, const device bfloat* sc, const device bfloat* bi, thread const TfRpRows<MB>& x,
                       int K, int GS, uint lane, thread float (*acc)[RPS]) {
  const int KB = K * BITS / 8;
  const int KG = K / GS;
  const int FULL = K / 512 * 512;
  const int per_lane = GS / 16;
  w += lane * (16 * BITS / 8);
  sc += lane / per_lane;
  bi += lane / per_lane;
  const int xl = int(lane) * 16;
  float col[MB];
  for (int j = 0; j < RPS; j++)
    for (int b = 0; b < MB; b++) acc[b][j] = 0.0f;
  for (int k0 = 0; k0 <= FULL; k0 += 512) {
    if (k0 == FULL && !(FULL < K && int(lane) < (K - FULL) / 16)) break;
    float xt[MB][16];
    float sum[MB];
    for (int b = 0; b < MB; b++) sum[b] = tf_rp_load16<BITS, BF16SUM>(x.x[b] + xl + k0, xt[b]);
    for (int j = 0; j < RPS; j++) {
      for (int b = 0; b < MB; b++) col[b] = acc[b][j];
      tf_rp_qdot16<MB, BITS>(w + j * KB, xt, float(sc[j * KG]), float(bi[j * KG]), sum, col);
      for (int b = 0; b < MB; b++) acc[b][j] = col[b];
    }
    w += 512 * BITS / 8; sc += 512 / GS; bi += 512 / GS;
  }
  for (int j = 0; j < RPS; j++)
    for (int b = 0; b < MB; b++) acc[b][j] = simd_sum(acc[b][j]);
}

// Contiguous callers use the same reduction with their original row starts.
template <int RPS, int MB, int BITS, bool BF16SUM>
inline void tf_rp_rows(const device uint8_t* w, const device bfloat* sc, const device bfloat* bi, const device bfloat* x0,
                       int K, int GS, uint lane, thread float (*acc)[RPS]) {
  TfRpRows<MB> x;
  for (int b = 0; b < MB; b++) x.x[b] = x0 + b * K;
  tf_rp_rows_at<RPS, MB, BITS, BF16SUM>(w, sc, bi, x, K, GS, lane, acc);
}

// A value out: bf16, relu squared with RELU2.
template <bool RELU2>
inline bfloat tf_rp_out(float v) {
  if (RELU2) {
    const float h = metal::max(float(bfloat(v)), 0.0f);
    return bfloat(h * h);
  }
  return bfloat(v);
}

// dims: K, N, GS, rows, OUT's row stride when STRIDED (else N). X [rows, K]; W [N, K*BITS/32] words; S, B [N, K/GS].
template <int RPS, int SG, int MB, bool RELU2, int BITS, bool BF16SUM, bool STRIDED = false>
[[kernel]] void tf_row_projection(const device bfloat* X [[buffer(0)]],
                                  const device uint32_t* W [[buffer(1)]],
                                  const device bfloat* S [[buffer(2)]],
                                  const device bfloat* B [[buffer(3)]],
                                  constant int* dims [[buffer(4)]],
                                  device bfloat* OUT [[buffer(5)]],
                                  uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
                                  uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
                                  uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]) {
  const int K = dims[0], N = dims[1], GS = dims[2], rows = dims[3], LD = STRIDED ? dims[4] : N;
  const uint lane = thread_index_in_simdgroup;
  const int row0 = (int(threadgroup_position_in_grid.x) * SG + int(simdgroup_index_in_threadgroup)) * RPS;
  if (row0 >= N) return;
  const size_t at = size_t(row0);
  const device uint8_t* wr = (const device uint8_t*)W + at * (K * BITS / 8);
  const device bfloat* sr = S + at * (K / GS);
  const device bfloat* br = B + at * (K / GS);
  int m = 0;
  #pragma clang loop unroll(disable)
  for (; m + MB <= rows; m += MB) {
    float acc[MB][RPS];
    tf_rp_rows<RPS, MB, BITS, BF16SUM>(wr, sr, br, X + size_t(m) * K, K, GS, lane, acc);
    if (lane == 0)
      for (int b = 0; b < MB; b++)
        for (int j = 0; j < RPS; j++) OUT[size_t(m + b) * LD + row0 + j] = tf_rp_out<RELU2>(acc[b][j]);
  }
  #pragma clang loop unroll(disable)
  for (; m < rows; m++) {
    float acc[1][RPS];
    tf_rp_rows<RPS, 1, BITS, BF16SUM>(wr, sr, br, X + size_t(m) * K, K, GS, lane, acc);
    if (lane == 0)
      for (int j = 0; j < RPS; j++) OUT[size_t(m) * LD + row0 + j] = tf_rp_out<RELU2>(acc[0][j]);
  }
}

// dims: K, N, GS, slots, experts, repeat; W, S, B hold the experts back to back; slot y takes expert ids[y] on x row y / repeat (an id past the count: a zero row).
template <int RPS, int SG, bool RELU2, int BITS, bool BF16SUM>
[[kernel]] void tf_row_projection_indexed(const device bfloat* X [[buffer(0)]],
                                          const device uint32_t* W [[buffer(1)]],
                                          const device bfloat* S [[buffer(2)]],
                                          const device bfloat* B [[buffer(3)]],
                                          constant int* dims [[buffer(4)]],
                                          device bfloat* OUT [[buffer(5)]],
                                          const device uint* ids [[buffer(6)]],
                                          uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
                                          uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
                                          uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]) {
  const int K = dims[0], N = dims[1], GS = dims[2], experts = dims[4], repeat = dims[5];
  const uint lane = thread_index_in_simdgroup;
  const int row0 = (int(threadgroup_position_in_grid.x) * SG + int(simdgroup_index_in_threadgroup)) * RPS;
  if (row0 >= N) return;
  const uint slot = threadgroup_position_in_grid.y;
  const uint expert = ids[slot];
  device bfloat* out = OUT + size_t(slot) * N + row0;
  if (expert >= uint(experts)) {
    if (lane < uint(RPS)) out[lane] = bfloat(0.0f);
    return;
  }
  const size_t at = size_t(expert) * N + size_t(row0);
  const device uint8_t* wr = (const device uint8_t*)W + at * (K * BITS / 8);
  const device bfloat* sr = S + at * (K / GS);
  const device bfloat* br = B + at * (K / GS);
  float acc[1][RPS];
  tf_rp_rows<RPS, 1, BITS, BF16SUM>(wr, sr, br, X + size_t(slot / repeat) * K, K, GS, lane, acc);
  if (lane == 0)
    for (int j = 0; j < RPS; j++) out[j] = tf_rp_out<RELU2>(acc[0][j]);
}

// Slots grouped by expert, a kernel a unit size (MB slots that share one read of the expert's weights): LIST holds a
// unit every (MB == 1 ? 2 : MB == 2 ? 3 : 6) words: its expert, (MB 4: its slot count 3 or 4,) its slots. The grid's y
// is the unit (an indirect dispatch: exactly the units there are). A slot's sums are the indexed kernel's.
// dims as the indexed kernel's; slot y takes x row y / repeat.
template <int RPS, int SG, int MB, int BITS, bool BF16SUM>
[[kernel]] void tf_row_projection_listed(const device bfloat* X [[buffer(0)]],
                                         const device uint32_t* W [[buffer(1)]],
                                         const device bfloat* S [[buffer(2)]],
                                         const device bfloat* B [[buffer(3)]],
                                         constant int* dims [[buffer(4)]],
                                         device bfloat* OUT [[buffer(5)]],
                                         const device uint* LIST [[buffer(6)]],
                                         uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
                                         uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
                                         uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]) {
  const int K = dims[0], N = dims[1], GS = dims[2], repeat = dims[5];
  const uint lane = thread_index_in_simdgroup;
  const int row0 = (int(threadgroup_position_in_grid.x) * SG + int(simdgroup_index_in_threadgroup)) * RPS;
  if (row0 >= N) return;
  const int stride = MB == 1 ? 2 : MB == 2 ? 3 : 6;
  const device uint* un = LIST + size_t(threadgroup_position_in_grid.y) * stride;
  const device uint* slots = un + (MB == 4 ? 2 : 1);
  const int n = MB == 4 ? int(un[1]) : MB;
  const size_t at = size_t(un[0]) * N + size_t(row0);
  const device uint8_t* wr = (const device uint8_t*)W + at * (K * BITS / 8);
  const device bfloat* sr = S + at * (K / GS);
  const device bfloat* br = B + at * (K / GS);
  TfRpRows<MB> x;
  for (int b = 0; b < MB; b++) x.x[b] = X + size_t(slots[b < n ? b : 0] / uint(repeat)) * K;
  float acc[MB][RPS];
  tf_rp_rows_at<RPS, MB, BITS, BF16SUM>(wr, sr, br, x, K, GS, lane, acc);
  if (lane == 0)
    for (int b = 0; b < n; b++)
      for (int j = 0; j < RPS; j++) OUT[size_t(slots[b]) * N + row0 + j] = bfloat(acc[b][j]);
}

// Two slots that share an expert (tf_row_projection_listed at MB 2) with a pass's 16 inputs taken four at a time:
// both rows' four inputs, then each output column's four codes. Each sum and its order are tf_rp_rows_at's; fewer
// values are live at once (it holds both rows' 16 inputs and a column's 16 codes). 2- and 3-bit codes.
template <int RPS, int BITS, bool BF16SUM>
inline void tf_rp_rows_pair(const device uint8_t* w, const device bfloat* sc, const device bfloat* bi,
                            const device bfloat* x0, const device bfloat* x1, int K, int GS, uint lane,
                            thread float (*acc)[RPS]) {
  const int KB = K * BITS / 8;
  const int KG = K / GS;
  const int FULL = K / 512 * 512;
  const int per_lane = GS / 16;
  w += lane * (16 * BITS / 8);
  sc += lane / per_lane;
  bi += lane / per_lane;
  x0 += int(lane) * 16;
  x1 += int(lane) * 16;
  for (int j = 0; j < RPS; j++) {
    acc[0][j] = 0.0f;
    acc[1][j] = 0.0f;
  }
  for (int k0 = 0; k0 <= FULL; k0 += 512) {
    if (k0 == FULL && !(FULL < K && int(lane) < (K - FULL) / 16)) break;
    uint v[RPS][2]; // a column's 16 codes: a word at 2 bits, 8 codes a 24-bit half at 3
    for (int j = 0; j < RPS; j++) {
      const device uint8_t* p = w + j * KB;
      if (BITS == 2) {
        v[j][0] = *(const device uint*)p;
        v[j][1] = 0u;
      } else {
        v[j][0] = uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16);
        v[j][1] = uint(p[3]) | (uint(p[4]) << 8) | (uint(p[5]) << 16);
      }
    }
    float accum[2][RPS];
    for (int j = 0; j < RPS; j++) {
      accum[0][j] = 0.0f;
      accum[1][j] = 0.0f;
    }
    float sum0 = 0.0f, sum1 = 0.0f;
    for (int g = 0; g < 4; g++) {
      const int i = 4 * g;
      const bfloat a0 = x0[i], b0 = x0[i + 1], c0 = x0[i + 2], d0 = x0[i + 3];
      const bfloat a1 = x1[i], b1 = x1[i + 1], c1 = x1[i + 2], d1 = x1[i + 3];
      if (BF16SUM) {
        sum0 += float(bfloat(float(bfloat(float(bfloat(float(a0) + float(b0))) + float(c0))) + float(d0)));
        sum1 += float(bfloat(float(bfloat(float(bfloat(float(a1) + float(b1))) + float(c1))) + float(d1)));
      } else {
        sum0 += float(a0); sum0 += float(b0); sum0 += float(c0); sum0 += float(d0);
        sum1 += float(a1); sum1 += float(b1); sum1 += float(c1); sum1 += float(d1);
      }
      float xa[4], xb[4];
      xa[0] = BITS == 2 ? float(a0) * tf_rp_p2(2 * i) : float(a0);
      xa[1] = BITS == 2 ? float(b0) * tf_rp_p2(2 * i + 2) : float(b0);
      xa[2] = BITS == 2 ? float(c0) * tf_rp_p2(2 * i + 4) : float(c0);
      xa[3] = BITS == 2 ? float(d0) * tf_rp_p2(2 * i + 6) : float(d0);
      xb[0] = BITS == 2 ? float(a1) * tf_rp_p2(2 * i) : float(a1);
      xb[1] = BITS == 2 ? float(b1) * tf_rp_p2(2 * i + 2) : float(b1);
      xb[2] = BITS == 2 ? float(c1) * tf_rp_p2(2 * i + 4) : float(c1);
      xb[3] = BITS == 2 ? float(d1) * tf_rp_p2(2 * i + 6) : float(d1);
      for (int j = 0; j < RPS; j++) {
        float q[4];
        if (BITS == 2) {
          for (int u = 0; u < 4; u++) q[u] = float(v[j][0] & (3u << (2 * (i + u))));
        } else {
          const uint eight = v[j][g / 2];
          for (int u = 0; u < 4; u++) q[u] = float((eight >> (3 * (4 * (g % 2) + u))) & 7u);
        }
        accum[0][j] += (xa[0] * q[0] + xa[1] * q[1] + xa[2] * q[2] + xa[3] * q[3]);
        accum[1][j] += (xb[0] * q[0] + xb[1] * q[1] + xb[2] * q[2] + xb[3] * q[3]);
      }
    }
    for (int j = 0; j < RPS; j++) {
      const float scale = float(sc[j * KG]), bias = float(bi[j * KG]);
      acc[0][j] += scale * accum[0][j] + sum0 * bias;
      acc[1][j] += scale * accum[1][j] + sum1 * bias;
    }
    w += 512 * BITS / 8; sc += 512 / GS; bi += 512 / GS;
    x0 += 512; x1 += 512;
  }
  for (int j = 0; j < RPS; j++) {
    acc[0][j] = simd_sum(acc[0][j]);
    acc[1][j] = simd_sum(acc[1][j]);
  }
}

// tf_row_projection_listed's units of two slots (LIST a unit every 3 words: its expert, its two slots) on
// tf_rp_rows_pair. dims as the indexed kernel's; slot y takes x row y / repeat.
template <int RPS, int SG, int BITS, bool BF16SUM>
[[kernel]] void tf_row_projection_pairs(const device bfloat* X [[buffer(0)]],
                                        const device uint32_t* W [[buffer(1)]],
                                        const device bfloat* S [[buffer(2)]],
                                        const device bfloat* B [[buffer(3)]],
                                        constant int* dims [[buffer(4)]],
                                        device bfloat* OUT [[buffer(5)]],
                                        const device uint* LIST [[buffer(6)]],
                                        uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
                                        uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
                                        uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]) {
  const int K = dims[0], N = dims[1], GS = dims[2], repeat = dims[5];
  const uint lane = thread_index_in_simdgroup;
  const int row0 = (int(threadgroup_position_in_grid.x) * SG + int(simdgroup_index_in_threadgroup)) * RPS;
  if (row0 >= N) return;
  const device uint* un = LIST + size_t(threadgroup_position_in_grid.y) * 3;
  const size_t at = size_t(un[0]) * N + size_t(row0);
  const device uint8_t* wr = (const device uint8_t*)W + at * (K * BITS / 8);
  const device bfloat* sr = S + at * (K / GS);
  const device bfloat* br = B + at * (K / GS);
  float acc[2][RPS];
  tf_rp_rows_pair<RPS, BITS, BF16SUM>(wr, sr, br, X + size_t(un[1] / uint(repeat)) * K, X + size_t(un[2] / uint(repeat)) * K, K, GS, lane, acc);
  if (lane == 0)
    for (int b = 0; b < 2; b++)
      for (int j = 0; j < RPS; j++) OUT[size_t(un[1 + b]) * N + row0 + j] = bfloat(acc[b][j]);
}

template [[host_name("tf_row_projection_pairs_q2_f32")]] [[kernel]] decltype(tf_row_projection_pairs<4, 2, 2, false>) tf_row_projection_pairs<4, 2, 2, false>;
template [[host_name("tf_row_projection_pairs_q2_bf16")]] [[kernel]] decltype(tf_row_projection_pairs<4, 2, 2, true>) tf_row_projection_pairs<4, 2, 2, true>;
template [[host_name("tf_row_projection_pairs_q3_f32")]] [[kernel]] decltype(tf_row_projection_pairs<4, 2, 3, false>) tf_row_projection_pairs<4, 2, 3, false>;
template [[host_name("tf_row_projection_pairs_q3_bf16")]] [[kernel]] decltype(tf_row_projection_pairs<4, 2, 3, true>) tf_row_projection_pairs<4, 2, 3, true>;

template [[host_name("tf_row_projection_listed1_q2_f32")]] [[kernel]] decltype(tf_row_projection_listed<4, 2, 1, 2, false>) tf_row_projection_listed<4, 2, 1, 2, false>;
template [[host_name("tf_row_projection_listed2_q2_f32")]] [[kernel]] decltype(tf_row_projection_listed<4, 2, 2, 2, false>) tf_row_projection_listed<4, 2, 2, 2, false>;
template [[host_name("tf_row_projection_listed4_q2_f32")]] [[kernel]] decltype(tf_row_projection_listed<4, 2, 4, 2, false>) tf_row_projection_listed<4, 2, 4, 2, false>;
template [[host_name("tf_row_projection_listed1_q2_bf16")]] [[kernel]] decltype(tf_row_projection_listed<4, 2, 1, 2, true>) tf_row_projection_listed<4, 2, 1, 2, true>;
template [[host_name("tf_row_projection_listed2_q2_bf16")]] [[kernel]] decltype(tf_row_projection_listed<4, 2, 2, 2, true>) tf_row_projection_listed<4, 2, 2, 2, true>;
template [[host_name("tf_row_projection_listed4_q2_bf16")]] [[kernel]] decltype(tf_row_projection_listed<4, 2, 4, 2, true>) tf_row_projection_listed<4, 2, 4, 2, true>;
template [[host_name("tf_row_projection_listed1_q3_f32")]] [[kernel]] decltype(tf_row_projection_listed<4, 2, 1, 3, false>) tf_row_projection_listed<4, 2, 1, 3, false>;
template [[host_name("tf_row_projection_listed2_q3_f32")]] [[kernel]] decltype(tf_row_projection_listed<4, 2, 2, 3, false>) tf_row_projection_listed<4, 2, 2, 3, false>;
template [[host_name("tf_row_projection_listed4_q3_f32")]] [[kernel]] decltype(tf_row_projection_listed<4, 2, 4, 3, false>) tf_row_projection_listed<4, 2, 4, 3, false>;
template [[host_name("tf_row_projection_listed1_q3_bf16")]] [[kernel]] decltype(tf_row_projection_listed<4, 2, 1, 3, true>) tf_row_projection_listed<4, 2, 1, 3, true>;
template [[host_name("tf_row_projection_listed2_q3_bf16")]] [[kernel]] decltype(tf_row_projection_listed<4, 2, 2, 3, true>) tf_row_projection_listed<4, 2, 2, 3, true>;
template [[host_name("tf_row_projection_listed4_q3_bf16")]] [[kernel]] decltype(tf_row_projection_listed<4, 2, 4, 3, true>) tf_row_projection_listed<4, 2, 4, 3, true>;
template [[host_name("tf_row_projection_listed1_q4_f32")]] [[kernel]] decltype(tf_row_projection_listed<4, 2, 1, 4, false>) tf_row_projection_listed<4, 2, 1, 4, false>;
template [[host_name("tf_row_projection_listed2_q4_f32")]] [[kernel]] decltype(tf_row_projection_listed<4, 2, 2, 4, false>) tf_row_projection_listed<4, 2, 2, 4, false>;
template [[host_name("tf_row_projection_listed4_q4_f32")]] [[kernel]] decltype(tf_row_projection_listed<4, 2, 4, 4, false>) tf_row_projection_listed<4, 2, 4, 4, false>;
template [[host_name("tf_row_projection_listed1_q4_bf16")]] [[kernel]] decltype(tf_row_projection_listed<4, 2, 1, 4, true>) tf_row_projection_listed<4, 2, 1, 4, true>;
template [[host_name("tf_row_projection_listed2_q4_bf16")]] [[kernel]] decltype(tf_row_projection_listed<4, 2, 2, 4, true>) tf_row_projection_listed<4, 2, 2, 4, true>;
template [[host_name("tf_row_projection_listed4_q4_bf16")]] [[kernel]] decltype(tf_row_projection_listed<4, 2, 4, 4, true>) tf_row_projection_listed<4, 2, 4, 4, true>;
template [[host_name("tf_row_projection_listed1_q5_f32")]] [[kernel]] decltype(tf_row_projection_listed<4, 2, 1, 5, false>) tf_row_projection_listed<4, 2, 1, 5, false>;
template [[host_name("tf_row_projection_listed2_q5_f32")]] [[kernel]] decltype(tf_row_projection_listed<4, 2, 2, 5, false>) tf_row_projection_listed<4, 2, 2, 5, false>;
template [[host_name("tf_row_projection_listed4_q5_f32")]] [[kernel]] decltype(tf_row_projection_listed<4, 2, 4, 5, false>) tf_row_projection_listed<4, 2, 4, 5, false>;
template [[host_name("tf_row_projection_listed1_q5_bf16")]] [[kernel]] decltype(tf_row_projection_listed<4, 2, 1, 5, true>) tf_row_projection_listed<4, 2, 1, 5, true>;
template [[host_name("tf_row_projection_listed2_q5_bf16")]] [[kernel]] decltype(tf_row_projection_listed<4, 2, 2, 5, true>) tf_row_projection_listed<4, 2, 2, 5, true>;
template [[host_name("tf_row_projection_listed4_q5_bf16")]] [[kernel]] decltype(tf_row_projection_listed<4, 2, 4, 5, true>) tf_row_projection_listed<4, 2, 4, 5, true>;
template [[host_name("tf_row_projection_listed1_q6_f32")]] [[kernel]] decltype(tf_row_projection_listed<4, 2, 1, 6, false>) tf_row_projection_listed<4, 2, 1, 6, false>;
template [[host_name("tf_row_projection_listed2_q6_f32")]] [[kernel]] decltype(tf_row_projection_listed<4, 2, 2, 6, false>) tf_row_projection_listed<4, 2, 2, 6, false>;
template [[host_name("tf_row_projection_listed4_q6_f32")]] [[kernel]] decltype(tf_row_projection_listed<4, 2, 4, 6, false>) tf_row_projection_listed<4, 2, 4, 6, false>;
template [[host_name("tf_row_projection_listed1_q6_bf16")]] [[kernel]] decltype(tf_row_projection_listed<4, 2, 1, 6, true>) tf_row_projection_listed<4, 2, 1, 6, true>;
template [[host_name("tf_row_projection_listed2_q6_bf16")]] [[kernel]] decltype(tf_row_projection_listed<4, 2, 2, 6, true>) tf_row_projection_listed<4, 2, 2, 6, true>;
template [[host_name("tf_row_projection_listed4_q6_bf16")]] [[kernel]] decltype(tf_row_projection_listed<4, 2, 4, 6, true>) tf_row_projection_listed<4, 2, 4, 6, true>;
template [[host_name("tf_row_projection_listed1_q8_f32")]] [[kernel]] decltype(tf_row_projection_listed<4, 2, 1, 8, false>) tf_row_projection_listed<4, 2, 1, 8, false>;
template [[host_name("tf_row_projection_listed2_q8_f32")]] [[kernel]] decltype(tf_row_projection_listed<4, 2, 2, 8, false>) tf_row_projection_listed<4, 2, 2, 8, false>;
template [[host_name("tf_row_projection_listed4_q8_f32")]] [[kernel]] decltype(tf_row_projection_listed<4, 2, 4, 8, false>) tf_row_projection_listed<4, 2, 4, 8, false>;
template [[host_name("tf_row_projection_listed1_q8_bf16")]] [[kernel]] decltype(tf_row_projection_listed<4, 2, 1, 8, true>) tf_row_projection_listed<4, 2, 1, 8, true>;
template [[host_name("tf_row_projection_listed2_q8_bf16")]] [[kernel]] decltype(tf_row_projection_listed<4, 2, 2, 8, true>) tf_row_projection_listed<4, 2, 2, 8, true>;
template [[host_name("tf_row_projection_listed4_q8_bf16")]] [[kernel]] decltype(tf_row_projection_listed<4, 2, 4, 8, true>) tf_row_projection_listed<4, 2, 4, 8, true>;
template [[host_name("tf_row_projection_q2_f32")]] [[kernel]] decltype(tf_row_projection<4, 2, 2, false, 2, false>) tf_row_projection<4, 2, 2, false, 2, false>;
template [[host_name("tf_row_projection_indexed_q2_f32")]] [[kernel]] decltype(tf_row_projection_indexed<4, 2, false, 2, false>) tf_row_projection_indexed<4, 2, false, 2, false>;
template [[host_name("tf_row_projection_relu2_q2_f32")]] [[kernel]] decltype(tf_row_projection<4, 2, 2, true, 2, false>) tf_row_projection<4, 2, 2, true, 2, false>;
template [[host_name("tf_row_projection_indexed_relu2_q2_f32")]] [[kernel]] decltype(tf_row_projection_indexed<4, 2, true, 2, false>) tf_row_projection_indexed<4, 2, true, 2, false>;
template [[host_name("tf_row_projection_q2_bf16")]] [[kernel]] decltype(tf_row_projection<4, 2, 2, false, 2, true>) tf_row_projection<4, 2, 2, false, 2, true>;
template [[host_name("tf_row_projection_indexed_q2_bf16")]] [[kernel]] decltype(tf_row_projection_indexed<4, 2, false, 2, true>) tf_row_projection_indexed<4, 2, false, 2, true>;
template [[host_name("tf_row_projection_relu2_q2_bf16")]] [[kernel]] decltype(tf_row_projection<4, 2, 2, true, 2, true>) tf_row_projection<4, 2, 2, true, 2, true>;
template [[host_name("tf_row_projection_indexed_relu2_q2_bf16")]] [[kernel]] decltype(tf_row_projection_indexed<4, 2, true, 2, true>) tf_row_projection_indexed<4, 2, true, 2, true>;
template [[host_name("tf_row_projection_q4_f32")]] [[kernel]] decltype(tf_row_projection<4, 2, 2, false, 4, false>) tf_row_projection<4, 2, 2, false, 4, false>;
template [[host_name("tf_row_projection_indexed_q4_f32")]] [[kernel]] decltype(tf_row_projection_indexed<4, 2, false, 4, false>) tf_row_projection_indexed<4, 2, false, 4, false>;
template [[host_name("tf_row_projection_relu2_q4_f32")]] [[kernel]] decltype(tf_row_projection<4, 2, 2, true, 4, false>) tf_row_projection<4, 2, 2, true, 4, false>;
template [[host_name("tf_row_projection_indexed_relu2_q4_f32")]] [[kernel]] decltype(tf_row_projection_indexed<4, 2, true, 4, false>) tf_row_projection_indexed<4, 2, true, 4, false>;
template [[host_name("tf_row_projection_q4_bf16")]] [[kernel]] decltype(tf_row_projection<4, 2, 2, false, 4, true>) tf_row_projection<4, 2, 2, false, 4, true>;
template [[host_name("tf_row_projection_indexed_q4_bf16")]] [[kernel]] decltype(tf_row_projection_indexed<4, 2, false, 4, true>) tf_row_projection_indexed<4, 2, false, 4, true>;
template [[host_name("tf_row_projection_relu2_q4_bf16")]] [[kernel]] decltype(tf_row_projection<4, 2, 2, true, 4, true>) tf_row_projection<4, 2, 2, true, 4, true>;
template [[host_name("tf_row_projection_indexed_relu2_q4_bf16")]] [[kernel]] decltype(tf_row_projection_indexed<4, 2, true, 4, true>) tf_row_projection_indexed<4, 2, true, 4, true>;
template [[host_name("tf_row_projection_q6_f32")]] [[kernel]] decltype(tf_row_projection<4, 2, 2, false, 6, false>) tf_row_projection<4, 2, 2, false, 6, false>;
template [[host_name("tf_row_projection_indexed_q6_f32")]] [[kernel]] decltype(tf_row_projection_indexed<4, 2, false, 6, false>) tf_row_projection_indexed<4, 2, false, 6, false>;
template [[host_name("tf_row_projection_relu2_q6_f32")]] [[kernel]] decltype(tf_row_projection<4, 2, 2, true, 6, false>) tf_row_projection<4, 2, 2, true, 6, false>;
template [[host_name("tf_row_projection_indexed_relu2_q6_f32")]] [[kernel]] decltype(tf_row_projection_indexed<4, 2, true, 6, false>) tf_row_projection_indexed<4, 2, true, 6, false>;
template [[host_name("tf_row_projection_q6_bf16")]] [[kernel]] decltype(tf_row_projection<4, 2, 2, false, 6, true>) tf_row_projection<4, 2, 2, false, 6, true>;
template [[host_name("tf_row_projection_indexed_q6_bf16")]] [[kernel]] decltype(tf_row_projection_indexed<4, 2, false, 6, true>) tf_row_projection_indexed<4, 2, false, 6, true>;
template [[host_name("tf_row_projection_relu2_q6_bf16")]] [[kernel]] decltype(tf_row_projection<4, 2, 2, true, 6, true>) tf_row_projection<4, 2, 2, true, 6, true>;
template [[host_name("tf_row_projection_indexed_relu2_q6_bf16")]] [[kernel]] decltype(tf_row_projection_indexed<4, 2, true, 6, true>) tf_row_projection_indexed<4, 2, true, 6, true>;
template [[host_name("tf_row_projection_q8_f32")]] [[kernel]] decltype(tf_row_projection<4, 2, 2, false, 8, false>) tf_row_projection<4, 2, 2, false, 8, false>;
template [[host_name("tf_row_projection_indexed_q8_f32")]] [[kernel]] decltype(tf_row_projection_indexed<4, 2, false, 8, false>) tf_row_projection_indexed<4, 2, false, 8, false>;
template [[host_name("tf_row_projection_relu2_q8_f32")]] [[kernel]] decltype(tf_row_projection<4, 2, 2, true, 8, false>) tf_row_projection<4, 2, 2, true, 8, false>;
template [[host_name("tf_row_projection_indexed_relu2_q8_f32")]] [[kernel]] decltype(tf_row_projection_indexed<4, 2, true, 8, false>) tf_row_projection_indexed<4, 2, true, 8, false>;
template [[host_name("tf_row_projection_q8_bf16")]] [[kernel]] decltype(tf_row_projection<4, 2, 2, false, 8, true>) tf_row_projection<4, 2, 2, false, 8, true>;
template [[host_name("tf_row_projection_indexed_q8_bf16")]] [[kernel]] decltype(tf_row_projection_indexed<4, 2, false, 8, true>) tf_row_projection_indexed<4, 2, false, 8, true>;
template [[host_name("tf_row_projection_relu2_q8_bf16")]] [[kernel]] decltype(tf_row_projection<4, 2, 2, true, 8, true>) tf_row_projection<4, 2, 2, true, 8, true>;
template [[host_name("tf_row_projection_indexed_relu2_q8_bf16")]] [[kernel]] decltype(tf_row_projection_indexed<4, 2, true, 8, true>) tf_row_projection_indexed<4, 2, true, 8, true>;
template [[host_name("tf_row_projection_q3_f32")]] [[kernel]] decltype(tf_row_projection<4, 2, 2, false, 3, false>) tf_row_projection<4, 2, 2, false, 3, false>;
template [[host_name("tf_row_projection_indexed_q3_f32")]] [[kernel]] decltype(tf_row_projection_indexed<4, 2, false, 3, false>) tf_row_projection_indexed<4, 2, false, 3, false>;
template [[host_name("tf_row_projection_relu2_q3_f32")]] [[kernel]] decltype(tf_row_projection<4, 2, 2, true, 3, false>) tf_row_projection<4, 2, 2, true, 3, false>;
template [[host_name("tf_row_projection_indexed_relu2_q3_f32")]] [[kernel]] decltype(tf_row_projection_indexed<4, 2, true, 3, false>) tf_row_projection_indexed<4, 2, true, 3, false>;
template [[host_name("tf_row_projection_q3_bf16")]] [[kernel]] decltype(tf_row_projection<4, 2, 2, false, 3, true>) tf_row_projection<4, 2, 2, false, 3, true>;
template [[host_name("tf_row_projection_indexed_q3_bf16")]] [[kernel]] decltype(tf_row_projection_indexed<4, 2, false, 3, true>) tf_row_projection_indexed<4, 2, false, 3, true>;
template [[host_name("tf_row_projection_relu2_q3_bf16")]] [[kernel]] decltype(tf_row_projection<4, 2, 2, true, 3, true>) tf_row_projection<4, 2, 2, true, 3, true>;
template [[host_name("tf_row_projection_indexed_relu2_q3_bf16")]] [[kernel]] decltype(tf_row_projection_indexed<4, 2, true, 3, true>) tf_row_projection_indexed<4, 2, true, 3, true>;
template [[host_name("tf_row_projection_q5_f32")]] [[kernel]] decltype(tf_row_projection<4, 2, 2, false, 5, false>) tf_row_projection<4, 2, 2, false, 5, false>;
template [[host_name("tf_row_projection_indexed_q5_f32")]] [[kernel]] decltype(tf_row_projection_indexed<4, 2, false, 5, false>) tf_row_projection_indexed<4, 2, false, 5, false>;
template [[host_name("tf_row_projection_relu2_q5_f32")]] [[kernel]] decltype(tf_row_projection<4, 2, 2, true, 5, false>) tf_row_projection<4, 2, 2, true, 5, false>;
template [[host_name("tf_row_projection_indexed_relu2_q5_f32")]] [[kernel]] decltype(tf_row_projection_indexed<4, 2, true, 5, false>) tf_row_projection_indexed<4, 2, true, 5, false>;
template [[host_name("tf_row_projection_q5_bf16")]] [[kernel]] decltype(tf_row_projection<4, 2, 2, false, 5, true>) tf_row_projection<4, 2, 2, false, 5, true>;
template [[host_name("tf_row_projection_indexed_q5_bf16")]] [[kernel]] decltype(tf_row_projection_indexed<4, 2, false, 5, true>) tf_row_projection_indexed<4, 2, false, 5, true>;
template [[host_name("tf_row_projection_relu2_q5_bf16")]] [[kernel]] decltype(tf_row_projection<4, 2, 2, true, 5, true>) tf_row_projection<4, 2, 2, true, 5, true>;
template [[host_name("tf_row_projection_indexed_relu2_q5_bf16")]] [[kernel]] decltype(tf_row_projection_indexed<4, 2, true, 5, true>) tf_row_projection_indexed<4, 2, true, 5, true>;
template [[host_name("tf_row_projection_strided_q2_f32")]] [[kernel]] decltype(tf_row_projection<4, 2, 2, false, 2, false, true>) tf_row_projection<4, 2, 2, false, 2, false, true>;
template [[host_name("tf_row_projection_strided_q2_bf16")]] [[kernel]] decltype(tf_row_projection<4, 2, 2, false, 2, true, true>) tf_row_projection<4, 2, 2, false, 2, true, true>;
template [[host_name("tf_row_projection_strided_q3_f32")]] [[kernel]] decltype(tf_row_projection<4, 2, 2, false, 3, false, true>) tf_row_projection<4, 2, 2, false, 3, false, true>;
template [[host_name("tf_row_projection_strided_q3_bf16")]] [[kernel]] decltype(tf_row_projection<4, 2, 2, false, 3, true, true>) tf_row_projection<4, 2, 2, false, 3, true, true>;
template [[host_name("tf_row_projection_strided_q4_f32")]] [[kernel]] decltype(tf_row_projection<4, 2, 2, false, 4, false, true>) tf_row_projection<4, 2, 2, false, 4, false, true>;
template [[host_name("tf_row_projection_strided_q4_bf16")]] [[kernel]] decltype(tf_row_projection<4, 2, 2, false, 4, true, true>) tf_row_projection<4, 2, 2, false, 4, true, true>;
template [[host_name("tf_row_projection_strided_q5_f32")]] [[kernel]] decltype(tf_row_projection<4, 2, 2, false, 5, false, true>) tf_row_projection<4, 2, 2, false, 5, false, true>;
template [[host_name("tf_row_projection_strided_q5_bf16")]] [[kernel]] decltype(tf_row_projection<4, 2, 2, false, 5, true, true>) tf_row_projection<4, 2, 2, false, 5, true, true>;
template [[host_name("tf_row_projection_strided_q6_f32")]] [[kernel]] decltype(tf_row_projection<4, 2, 2, false, 6, false, true>) tf_row_projection<4, 2, 2, false, 6, false, true>;
template [[host_name("tf_row_projection_strided_q6_bf16")]] [[kernel]] decltype(tf_row_projection<4, 2, 2, false, 6, true, true>) tf_row_projection<4, 2, 2, false, 6, true, true>;
template [[host_name("tf_row_projection_strided_q8_f32")]] [[kernel]] decltype(tf_row_projection<4, 2, 2, false, 8, false, true>) tf_row_projection<4, 2, 2, false, 8, false, true>;
template [[host_name("tf_row_projection_strided_q8_bf16")]] [[kernel]] decltype(tf_row_projection<4, 2, 2, false, 8, true, true>) tf_row_projection<4, 2, 2, false, 8, true, true>;

// tf_rp_rows_at for one row with each group's scale and bias named by a byte (cd) among the stack's distinct pairs
// (tab: scale, bias; row_projection.zig's encodePairs): the same two values a group, so the same sums; a group's
// four bytes of scale and bias become one.
template <int RPS, int BITS, bool BF16SUM>
inline void tf_rp_rows_coded(const device uint8_t* w, const device uint8_t* cd, const device bfloat* tab,
                             const device bfloat* x0, int K, int GS, uint lane, thread float (*acc)[RPS]) {
  const int KB = K * TF_RP_SB(BITS) / 8;
  const int KG = K / GS;
  const int FULL = K / 512 * 512;
  const int per_lane = GS / 16;
  w += lane * (16 * TF_RP_SB(BITS) / 8);
  cd += lane / per_lane;
  const int xl = int(lane) * 16;
  float col[1];
  for (int j = 0; j < RPS; j++) acc[0][j] = 0.0f;
  for (int k0 = 0; k0 <= FULL; k0 += 512) {
    if (k0 == FULL && !(FULL < K && int(lane) < (K - FULL) / 16)) break;
    float xt[1][16];
    float sum[1];
    sum[0] = tf_rp_load16<BITS, BF16SUM>(x0 + xl + k0, xt[0]);
    for (int j = 0; j < RPS; j++) {
      col[0] = acc[0][j];
      if (BITS == 14) {
        const float scale = as_type<float>(uint(cd[j * KG]) << 23);
        tf_rp_qdot16<1, BITS>(w + j * KB, xt, scale, 0.0f, sum, col);
      } else {
        const device bfloat* pr = tab + 2 * int(cd[j * KG]);
        tf_rp_qdot16<1, BITS>(w + j * KB, xt, float(pr[0]), float(pr[1]), sum, col);
      }
      acc[0][j] = col[0];
    }
    w += 512 * TF_RP_SB(BITS) / 8; cd += 512 / GS;
  }
  for (int j = 0; j < RPS; j++) acc[0][j] = simd_sum(acc[0][j]);
}

// tf_row_projection_indexed with the stack's scales and biases as CD [experts, N, K/GS] bytes and TAB [256, 2].
template <int RPS, int SG, int BITS, bool BF16SUM>
[[kernel]] void tf_row_projection_indexed_coded(const device bfloat* X [[buffer(0)]],
                                                const device uint32_t* W [[buffer(1)]],
                                                const device uint8_t* CD [[buffer(2)]],
                                                const device bfloat* TAB [[buffer(3)]],
                                                constant int* dims [[buffer(4)]],
                                                device bfloat* OUT [[buffer(5)]],
                                                const device uint* ids [[buffer(6)]],
                                                uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
                                                uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
                                                uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]) {
  const int K = dims[0], N = dims[1], GS = dims[2], experts = dims[4], repeat = dims[5];
  const uint lane = thread_index_in_simdgroup;
  const int row0 = (int(threadgroup_position_in_grid.x) * SG + int(simdgroup_index_in_threadgroup)) * RPS;
  if (row0 >= N) return;
  const uint slot = threadgroup_position_in_grid.y;
  const uint expert = ids[slot];
  device bfloat* out = OUT + size_t(slot) * N + row0;
  if (expert >= uint(experts)) {
    if (lane < uint(RPS)) out[lane] = bfloat(0.0f);
    return;
  }
  const size_t at = size_t(expert) * N + size_t(row0);
  const device uint8_t* wr = (const device uint8_t*)W + at * (K * TF_RP_SB(BITS) / 8);
  const device uint8_t* cr = CD + at * (K / GS);
  float acc[1][RPS];
  tf_rp_rows_coded<RPS, BITS, BF16SUM>(wr, cr, TAB, X + size_t(slot / repeat) * K, K, GS, lane, acc);
  if (lane == 0)
    for (int j = 0; j < RPS; j++) out[j] = bfloat(acc[0][j]);
}

template [[host_name("tf_row_projection_indexed_coded_q2_f32")]] [[kernel]] decltype(tf_row_projection_indexed_coded<4, 2, 2, false>) tf_row_projection_indexed_coded<4, 2, 2, false>;
template [[host_name("tf_row_projection_indexed_coded_q2_bf16")]] [[kernel]] decltype(tf_row_projection_indexed_coded<4, 2, 2, true>) tf_row_projection_indexed_coded<4, 2, 2, true>;
template [[host_name("tf_row_projection_indexed_coded_q3_f32")]] [[kernel]] decltype(tf_row_projection_indexed_coded<4, 2, 3, false>) tf_row_projection_indexed_coded<4, 2, 3, false>;
template [[host_name("tf_row_projection_indexed_coded_q3_bf16")]] [[kernel]] decltype(tf_row_projection_indexed_coded<4, 2, 3, true>) tf_row_projection_indexed_coded<4, 2, 3, true>;

// tf_rp_rows_at over coded scales and biases (cd: a byte a group; tab: the pairs the bytes name).
template <int RPS, int MB, int BITS, bool BF16SUM>
inline void tf_rp_rows_at_coded(const device uint8_t* w, const device uint8_t* cd, const device bfloat* tab, thread const TfRpRows<MB>& x,
                       int K, int GS, uint lane, thread float (*acc)[RPS]) {
  const int KB = K * TF_RP_SB(BITS) / 8;
  const int KG = K / GS;
  const int FULL = K / 512 * 512;
  const int per_lane = GS / 16;
  w += lane * (16 * TF_RP_SB(BITS) / 8);
  cd += lane / per_lane;
  const int xl = int(lane) * 16;
  for (int j = 0; j < RPS; j++)
    for (int b = 0; b < MB; b++) acc[b][j] = 0.0f;
  if (BITS == 14 && MB > 1) {
    // Low-register streaming FP4 path for grouped multi-slot experts (avoids 64-reg xt[MB][16] spill; bit-exact).
    for (int k0 = 0; k0 <= FULL; k0 += 512) {
      if (k0 == FULL && !(FULL < K && int(lane) < (K - FULL) / 16)) break;
      for (int j = 0; j < RPS; j++) {
        const uint2 ws = *(const device uint2*)(w + j * KB);
        const float scale = as_type<float>(uint(cd[j * KG]) << 23);
        const uint v0 = ws.x, v1 = ws.y;
        const float4 q0 = float4(TF_FP4[v0 & 15u], TF_FP4[(v0 >> 4) & 15u], TF_FP4[(v0 >> 8) & 15u], TF_FP4[(v0 >> 12) & 15u]);
        const float4 q1 = float4(TF_FP4[(v0 >> 16) & 15u], TF_FP4[(v0 >> 20) & 15u], TF_FP4[(v0 >> 24) & 15u], TF_FP4[(v0 >> 28) & 15u]);
        const float4 q2 = float4(TF_FP4[v1 & 15u], TF_FP4[(v1 >> 4) & 15u], TF_FP4[(v1 >> 8) & 15u], TF_FP4[(v1 >> 12) & 15u]);
        const float4 q3 = float4(TF_FP4[(v1 >> 16) & 15u], TF_FP4[(v1 >> 20) & 15u], TF_FP4[(v1 >> 24) & 15u], TF_FP4[(v1 >> 28) & 15u]);
        for (int b = 0; b < MB; b++) {
          const device bfloat4* xv = (const device bfloat4*)(x.x[b] + xl + k0);
          const float4 x0 = float4(xv[0]), x1 = float4(xv[1]), x2 = float4(xv[2]), x3 = float4(xv[3]);
          float accum = (x0.x * q0.x + x0.y * q0.y + x0.z * q0.z + x0.w * q0.w);
          accum += (x1.x * q1.x + x1.y * q1.y + x1.z * q1.z + x1.w * q1.w);
          accum += (x2.x * q2.x + x2.y * q2.y + x2.z * q2.z + x2.w * q2.w);
          accum += (x3.x * q3.x + x3.y * q3.y + x3.z * q3.z + x3.w * q3.w);
          acc[b][j] += scale * accum;
        }
      }
      w += 512 * TF_RP_SB(BITS) / 8; cd += 512 / GS;
    }
    for (int j = 0; j < RPS; j++)
      for (int b = 0; b < MB; b++) acc[b][j] = simd_sum(acc[b][j]);
    return;
  }
  float col[MB];
  for (int k0 = 0; k0 <= FULL; k0 += 512) {
    if (k0 == FULL && !(FULL < K && int(lane) < (K - FULL) / 16)) break;
    float xt[MB][16];
    float sum[MB];
    for (int b = 0; b < MB; b++) sum[b] = tf_rp_load16<BITS, BF16SUM>(x.x[b] + xl + k0, xt[b]);
    for (int j = 0; j < RPS; j++) {
      for (int b = 0; b < MB; b++) col[b] = acc[b][j];
      if (BITS == 14) {
        const float scale = as_type<float>(uint(cd[j * KG]) << 23);
        tf_rp_qdot16<MB, BITS>(w + j * KB, xt, scale, 0.0f, sum, col);
      } else {
        const device bfloat* pr = tab + 2 * int(cd[j * KG]);
        tf_rp_qdot16<MB, BITS>(w + j * KB, xt, float(pr[0]), float(pr[1]), sum, col);
      }
      for (int b = 0; b < MB; b++) acc[b][j] = col[b];
    }
    w += 512 * TF_RP_SB(BITS) / 8; cd += 512 / GS;
  }
  for (int j = 0; j < RPS; j++)
    for (int b = 0; b < MB; b++) acc[b][j] = simd_sum(acc[b][j]);
}


// tf_row_projection_listed over coded scales and biases.
template <int RPS, int SG, int MB, int BITS, bool BF16SUM>
[[kernel]] void tf_row_projection_listed_coded(const device bfloat* X [[buffer(0)]],
                                         const device uint32_t* W [[buffer(1)]],
                                         const device uint8_t* CD [[buffer(2)]],
                                         const device bfloat* TAB [[buffer(3)]],
                                         constant int* dims [[buffer(4)]],
                                         device bfloat* OUT [[buffer(5)]],
                                         const device uint* LIST [[buffer(6)]],
                                         uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
                                         uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
                                         uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]) {
  const int K = dims[0], N = dims[1], GS = dims[2], repeat = dims[5];
  const uint lane = thread_index_in_simdgroup;
  const int row0 = (int(threadgroup_position_in_grid.x) * SG + int(simdgroup_index_in_threadgroup)) * RPS;
  if (row0 >= N) return;
  const int stride = MB == 1 ? 2 : MB == 2 ? 3 : 6;
  const device uint* un = LIST + size_t(threadgroup_position_in_grid.y) * stride;
  const device uint* slots = un + (MB == 4 ? 2 : 1);
  const int n = MB == 4 ? int(un[1]) : MB;
  const size_t at = size_t(un[0]) * N + size_t(row0);
  const device uint8_t* wr = (const device uint8_t*)W + at * (K * TF_RP_SB(BITS) / 8);
  const device uint8_t* cr = CD + at * (K / GS);
  TfRpRows<MB> x;
  for (int b = 0; b < MB; b++) x.x[b] = X + size_t(slots[b < n ? b : 0] / uint(repeat)) * K;
  float acc[MB][RPS];
  tf_rp_rows_at_coded<RPS, MB, BITS, BF16SUM>(wr, cr, TAB, x, K, GS, lane, acc);
  if (lane == 0)
    for (int b = 0; b < n; b++)
      for (int j = 0; j < RPS; j++) OUT[size_t(slots[b]) * N + row0 + j] = bfloat(acc[b][j]);
}


// tf_rp_rows_pair over coded scales and biases.
template <int RPS, int BITS, bool BF16SUM>
inline void tf_rp_rows_pair_coded(const device uint8_t* w, const device uint8_t* cd, const device bfloat* tab,
                            const device bfloat* x0, const device bfloat* x1, int K, int GS, uint lane,
                            thread float (*acc)[RPS]) {
  const int KB = K * TF_RP_SB(BITS) / 8;
  const int KG = K / GS;
  const int FULL = K / 512 * 512;
  const int per_lane = GS / 16;
  w += lane * (16 * TF_RP_SB(BITS) / 8);
  cd += lane / per_lane;
  x0 += int(lane) * 16;
  x1 += int(lane) * 16;
  for (int j = 0; j < RPS; j++) {
    acc[0][j] = 0.0f;
    acc[1][j] = 0.0f;
  }
  for (int k0 = 0; k0 <= FULL; k0 += 512) {
    if (k0 == FULL && !(FULL < K && int(lane) < (K - FULL) / 16)) break;
    uint v[RPS][2]; // a column's 16 codes: a word at 2 bits, 8 codes a 24-bit half at 3
    for (int j = 0; j < RPS; j++) {
      const device uint8_t* p = w + j * KB;
      if (BITS == 2) {
        v[j][0] = *(const device uint*)p;
        v[j][1] = 0u;
      } else if (BITS == 14) {
        v[j][0] = ((const device uint*)p)[0];
        v[j][1] = ((const device uint*)p)[1];
      } else {
        v[j][0] = uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16);
        v[j][1] = uint(p[3]) | (uint(p[4]) << 8) | (uint(p[5]) << 16);
      }
    }
    float accum[2][RPS];
    for (int j = 0; j < RPS; j++) {
      accum[0][j] = 0.0f;
      accum[1][j] = 0.0f;
    }
    float sum0 = 0.0f, sum1 = 0.0f;
    for (int g = 0; g < 4; g++) {
      const int i = 4 * g;
      const bfloat a0 = x0[i], b0 = x0[i + 1], c0 = x0[i + 2], d0 = x0[i + 3];
      const bfloat a1 = x1[i], b1 = x1[i + 1], c1 = x1[i + 2], d1 = x1[i + 3];
      if (BF16SUM) {
        sum0 += float(bfloat(float(bfloat(float(bfloat(float(a0) + float(b0))) + float(c0))) + float(d0)));
        sum1 += float(bfloat(float(bfloat(float(bfloat(float(a1) + float(b1))) + float(c1))) + float(d1)));
      } else {
        sum0 += float(a0); sum0 += float(b0); sum0 += float(c0); sum0 += float(d0);
        sum1 += float(a1); sum1 += float(b1); sum1 += float(c1); sum1 += float(d1);
      }
      float xa[4], xb[4];
      xa[0] = BITS == 2 ? float(a0) * tf_rp_p2(2 * i) : float(a0);
      xa[1] = BITS == 2 ? float(b0) * tf_rp_p2(2 * i + 2) : float(b0);
      xa[2] = BITS == 2 ? float(c0) * tf_rp_p2(2 * i + 4) : float(c0);
      xa[3] = BITS == 2 ? float(d0) * tf_rp_p2(2 * i + 6) : float(d0);
      xb[0] = BITS == 2 ? float(a1) * tf_rp_p2(2 * i) : float(a1);
      xb[1] = BITS == 2 ? float(b1) * tf_rp_p2(2 * i + 2) : float(b1);
      xb[2] = BITS == 2 ? float(c1) * tf_rp_p2(2 * i + 4) : float(c1);
      xb[3] = BITS == 2 ? float(d1) * tf_rp_p2(2 * i + 6) : float(d1);
      for (int j = 0; j < RPS; j++) {
        float q[4];
        if (BITS == 2) {
          for (int u = 0; u < 4; u++) q[u] = float(v[j][0] & (3u << (2 * (i + u))));
        } else if (BITS == 14) {
          const uint eight = v[j][g / 2];
          for (int u = 0; u < 4; u++) q[u] = TF_FP4[(eight >> (4 * (4 * (g % 2) + u))) & 15u];
        } else {
          const uint eight = v[j][g / 2];
          for (int u = 0; u < 4; u++) q[u] = float((eight >> (3 * (4 * (g % 2) + u))) & 7u);
        }
        accum[0][j] += (xa[0] * q[0] + xa[1] * q[1] + xa[2] * q[2] + xa[3] * q[3]);
        accum[1][j] += (xb[0] * q[0] + xb[1] * q[1] + xb[2] * q[2] + xb[3] * q[3]);
      }
    }
    for (int j = 0; j < RPS; j++) {
      if (BITS == 14) {
        const float scale = as_type<float>(uint(cd[j * KG]) << 23);
        acc[0][j] += scale * accum[0][j];
        acc[1][j] += scale * accum[1][j];
      } else {
        const device bfloat* pr = tab + 2 * int(cd[j * KG]);
        const float scale = float(pr[0]), bias = float(pr[1]);
        acc[0][j] += scale * accum[0][j] + sum0 * bias;
        acc[1][j] += scale * accum[1][j] + sum1 * bias;
      }
    }
    w += 512 * TF_RP_SB(BITS) / 8; cd += 512 / GS;
    x0 += 512; x1 += 512;
  }
  for (int j = 0; j < RPS; j++) {
    acc[0][j] = simd_sum(acc[0][j]);
    acc[1][j] = simd_sum(acc[1][j]);
  }
}


// tf_row_projection_pairs over coded scales and biases.
template <int RPS, int SG, int BITS, bool BF16SUM>
[[kernel]] void tf_row_projection_pairs_coded(const device bfloat* X [[buffer(0)]],
                                        const device uint32_t* W [[buffer(1)]],
                                        const device uint8_t* CD [[buffer(2)]],
                                        const device bfloat* TAB [[buffer(3)]],
                                        constant int* dims [[buffer(4)]],
                                        device bfloat* OUT [[buffer(5)]],
                                        const device uint* LIST [[buffer(6)]],
                                        uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
                                        uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
                                        uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]) {
  const int K = dims[0], N = dims[1], GS = dims[2], repeat = dims[5];
  const uint lane = thread_index_in_simdgroup;
  const int row0 = (int(threadgroup_position_in_grid.x) * SG + int(simdgroup_index_in_threadgroup)) * RPS;
  if (row0 >= N) return;
  const device uint* un = LIST + size_t(threadgroup_position_in_grid.y) * 3;
  const size_t at = size_t(un[0]) * N + size_t(row0);
  const device uint8_t* wr = (const device uint8_t*)W + at * (K * TF_RP_SB(BITS) / 8);
  const device uint8_t* cr = CD + at * (K / GS);
  float acc[2][RPS];
  tf_rp_rows_pair_coded<RPS, BITS, BF16SUM>(wr, cr, TAB, X + size_t(un[1] / uint(repeat)) * K, X + size_t(un[2] / uint(repeat)) * K, K, GS, lane, acc);
  if (lane == 0)
    for (int b = 0; b < 2; b++)
      for (int j = 0; j < RPS; j++) OUT[size_t(un[1 + b]) * N + row0 + j] = bfloat(acc[b][j]);
}

template [[host_name("tf_row_projection_pairs_coded_q2_f32")]] [[kernel]] decltype(tf_row_projection_pairs_coded<4, 2, 2, false>) tf_row_projection_pairs_coded<4, 2, 2, false>;
template [[host_name("tf_row_projection_listed_coded1_q2_f32")]] [[kernel]] decltype(tf_row_projection_listed_coded<4, 2, 1, 2, false>) tf_row_projection_listed_coded<4, 2, 1, 2, false>;
template [[host_name("tf_row_projection_listed_coded2_q2_f32")]] [[kernel]] decltype(tf_row_projection_listed_coded<4, 2, 2, 2, false>) tf_row_projection_listed_coded<4, 2, 2, 2, false>;
template [[host_name("tf_row_projection_listed_coded4_q2_f32")]] [[kernel]] decltype(tf_row_projection_listed_coded<4, 2, 4, 2, false>) tf_row_projection_listed_coded<4, 2, 4, 2, false>;
template [[host_name("tf_row_projection_pairs_coded_q2_bf16")]] [[kernel]] decltype(tf_row_projection_pairs_coded<4, 2, 2, true>) tf_row_projection_pairs_coded<4, 2, 2, true>;
template [[host_name("tf_row_projection_listed_coded1_q2_bf16")]] [[kernel]] decltype(tf_row_projection_listed_coded<4, 2, 1, 2, true>) tf_row_projection_listed_coded<4, 2, 1, 2, true>;
template [[host_name("tf_row_projection_listed_coded2_q2_bf16")]] [[kernel]] decltype(tf_row_projection_listed_coded<4, 2, 2, 2, true>) tf_row_projection_listed_coded<4, 2, 2, 2, true>;
template [[host_name("tf_row_projection_listed_coded4_q2_bf16")]] [[kernel]] decltype(tf_row_projection_listed_coded<4, 2, 4, 2, true>) tf_row_projection_listed_coded<4, 2, 4, 2, true>;
template [[host_name("tf_row_projection_pairs_coded_q3_f32")]] [[kernel]] decltype(tf_row_projection_pairs_coded<4, 2, 3, false>) tf_row_projection_pairs_coded<4, 2, 3, false>;
template [[host_name("tf_row_projection_listed_coded1_q3_f32")]] [[kernel]] decltype(tf_row_projection_listed_coded<4, 2, 1, 3, false>) tf_row_projection_listed_coded<4, 2, 1, 3, false>;
template [[host_name("tf_row_projection_listed_coded2_q3_f32")]] [[kernel]] decltype(tf_row_projection_listed_coded<4, 2, 2, 3, false>) tf_row_projection_listed_coded<4, 2, 2, 3, false>;
template [[host_name("tf_row_projection_listed_coded4_q3_f32")]] [[kernel]] decltype(tf_row_projection_listed_coded<4, 2, 4, 3, false>) tf_row_projection_listed_coded<4, 2, 4, 3, false>;
template [[host_name("tf_row_projection_pairs_coded_q3_bf16")]] [[kernel]] decltype(tf_row_projection_pairs_coded<4, 2, 3, true>) tf_row_projection_pairs_coded<4, 2, 3, true>;
template [[host_name("tf_row_projection_listed_coded1_q3_bf16")]] [[kernel]] decltype(tf_row_projection_listed_coded<4, 2, 1, 3, true>) tf_row_projection_listed_coded<4, 2, 1, 3, true>;
template [[host_name("tf_row_projection_listed_coded2_q3_bf16")]] [[kernel]] decltype(tf_row_projection_listed_coded<4, 2, 2, 3, true>) tf_row_projection_listed_coded<4, 2, 2, 3, true>;
template [[host_name("tf_row_projection_listed_coded4_q3_bf16")]] [[kernel]] decltype(tf_row_projection_listed_coded<4, 2, 4, 3, true>) tf_row_projection_listed_coded<4, 2, 4, 3, true>;

// The same kernels over fp4 codes (BITS 14): CD the e8m0 scale bytes [experts, N, K/32], TAB 2^(byte - 127) and 0.
template [[host_name("tf_row_projection_indexed_fp4_f32")]] [[kernel]] decltype(tf_row_projection_indexed_coded<4, 2, 14, false>) tf_row_projection_indexed_coded<4, 2, 14, false>;
template [[host_name("tf_row_projection_indexed_fp4_bf16")]] [[kernel]] decltype(tf_row_projection_indexed_coded<4, 2, 14, true>) tf_row_projection_indexed_coded<4, 2, 14, true>;
template [[host_name("tf_row_projection_pairs_fp4_f32")]] [[kernel]] decltype(tf_row_projection_pairs_coded<4, 2, 14, false>) tf_row_projection_pairs_coded<4, 2, 14, false>;
template [[host_name("tf_row_projection_pairs_fp4_bf16")]] [[kernel]] decltype(tf_row_projection_pairs_coded<4, 2, 14, true>) tf_row_projection_pairs_coded<4, 2, 14, true>;
template [[host_name("tf_row_projection_listed1_fp4_f32")]] [[kernel]] decltype(tf_row_projection_listed_coded<4, 2, 1, 14, false>) tf_row_projection_listed_coded<4, 2, 1, 14, false>;
template [[host_name("tf_row_projection_listed2_fp4_f32")]] [[kernel]] decltype(tf_row_projection_listed_coded<4, 2, 2, 14, false>) tf_row_projection_listed_coded<4, 2, 2, 14, false>;
template [[host_name("tf_row_projection_listed4_fp4_f32")]] [[kernel]] decltype(tf_row_projection_listed_coded<4, 2, 4, 14, false>) tf_row_projection_listed_coded<4, 2, 4, 14, false>;
template [[host_name("tf_row_projection_listed1_fp4_bf16")]] [[kernel]] decltype(tf_row_projection_listed_coded<4, 2, 1, 14, true>) tf_row_projection_listed_coded<4, 2, 1, 14, true>;
template [[host_name("tf_row_projection_listed2_fp4_bf16")]] [[kernel]] decltype(tf_row_projection_listed_coded<4, 2, 2, 14, true>) tf_row_projection_listed_coded<4, 2, 2, 14, true>;
template [[host_name("tf_row_projection_listed4_fp4_bf16")]] [[kernel]] decltype(tf_row_projection_listed_coded<4, 2, 4, 14, true>) tf_row_projection_listed_coded<4, 2, 4, 14, true>;

// Batched grouped block-diagonal projection (wo_a): reads each group's weights ONCE for up to 8 rows,
// bit-identical sum order to tf_row_projection_indexed (RPS=2, SG=2 -> 2,048 TGs for 8 x 1024 outputs).
// dims: K, N, GS, rows, G (groups), unused. X: [rows, G, K]; W: [G, N, K*BITS/32]; OUT: [rows, G, N].
template <int RPS, int SG, int BITS>
[[kernel]] void tf_row_projection_woa(const device bfloat* X [[buffer(0)]],
                                      const device uint32_t* W [[buffer(1)]],
                                      const device bfloat* S [[buffer(2)]],
                                      const device bfloat* B [[buffer(3)]],
                                      constant int* dims [[buffer(4)]],
                                      device bfloat* OUT [[buffer(5)]],
                                      uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
                                      uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
                                      uint3 tg [[threadgroup_position_in_grid]]) {
  constexpr int MB = 8;
  const int K = dims[0], N = dims[1], GS = dims[2], rows = dims[3], G = dims[4];
  const uint lane = thread_index_in_simdgroup;
  const int row0 = (int(tg.x) * SG + int(simdgroup_index_in_threadgroup)) * RPS;
  if (row0 >= N) return;
  const int grp = int(tg.y);
  const int m0 = int(tg.z) * MB;
  const int nr = min(MB, rows - m0);
  if (nr <= 0) return;
  const int KB = K * BITS / 8;
  const int KG = K / GS;
  const int FULL = K / 512 * 512;
  const int per_lane = GS / 16;
  const size_t at = size_t(grp) * N + size_t(row0);
  const device uint8_t* w = (const device uint8_t*)W + at * KB + lane * (16 * BITS / 8);
  const device bfloat* sc = S + at * KG + lane / per_lane;
  const device bfloat* bi = B + at * KG + lane / per_lane;
  const int xl = int(lane) * 16;
  float acc[MB][RPS];
  for (int b = 0; b < MB; b++)
    for (int j = 0; j < RPS; j++) acc[b][j] = 0.0f;
  for (int k0 = 0; k0 <= FULL; k0 += 512) {
    if (k0 == FULL && !(FULL < K && int(lane) < (K - FULL) / 16)) break;
    uint raw[RPS][BITS == 8 ? 4 : 2];
    float sv[RPS], bv[RPS];
    for (int j = 0; j < RPS; j++) {
      if (BITS == 8) {
        const uint4 vw = *(const device uint4*)(w + j * KB);
        raw[j][0] = vw.x; raw[j][1] = vw.y; raw[j][2] = vw.z; raw[j][3] = vw.w;
      } else {
        const uint2 vw = *(const device uint2*)(w + j * KB);
        raw[j][0] = vw.x; raw[j][1] = vw.y;
      }
      sv[j] = float(sc[j * KG]);
      bv[j] = float(bi[j * KG]);
    }
    for (int b = 0; b < nr; b++) {
      const device uint4* xv = (const device uint4*)(X + (size_t(m0 + b) * G + grp) * K + xl + k0);
      float sum = 0.0f;
      float accum[RPS];
      for (int j = 0; j < RPS; j++) accum[j] = 0.0f;
      for (int h = 0; h < 2; h++) {
        const uint4 xw = xv[h];
        for (int p = 0; p < 2; p++) {
          const int i = 2 * h + p;
          const uint u0 = xw[2 * p], u1 = xw[2 * p + 1];
          const bfloat xa = as_type<bfloat>(ushort(u0 & 0xffffu));
          const bfloat xb = as_type<bfloat>(ushort(u0 >> 16));
          const bfloat xc = as_type<bfloat>(ushort(u1 & 0xffffu));
          const bfloat xd = as_type<bfloat>(ushort(u1 >> 16));
          sum += float(xa); sum += float(xb); sum += float(xc); sum += float(xd);
          const float f0 = float(xa);
          const float f1 = BITS == 4 ? float(xb) / 16.0f : float(xb);
          const float f2 = BITS == 4 ? float(xc) / 256.0f : float(xc);
          const float f3 = BITS == 4 ? float(xd) / 4096.0f : float(xd);
          for (int j = 0; j < RPS; j++) {
            if (BITS == 8) {
              const uchar4 qb = as_type<uchar4>(raw[j][i]);
              accum[j] += (f0 * float(qb.x) + f1 * float(qb.y) + f2 * float(qb.z) + f3 * float(qb.w));
            } else {
              const int v = int((raw[j][h] >> (16 * p)) & 0xffffu);
              accum[j] += (f0 * float(v & 0x000f) + f1 * float(v & 0x00f0) + f2 * float(v & 0x0f00) + f3 * float(v & 0xf000));
            }
          }
        }
      }
      for (int j = 0; j < RPS; j++) acc[b][j] += sv[j] * accum[j] + sum * bv[j];
    }
    w += 512 * BITS / 8; sc += 512 / GS; bi += 512 / GS;
  }
  for (int b = 0; b < nr; b++) {
    device bfloat* out = OUT + (size_t(m0 + b) * G + grp) * N + row0;
    for (int j = 0; j < RPS; j++) {
      const float s = simd_sum(acc[b][j]);
      if (lane == 0) out[j] = bfloat(s);
    }
  }
}

template [[host_name("tf_row_projection_woa_q4_f32")]] [[kernel]] decltype(tf_row_projection_woa<2, 2, 4>) tf_row_projection_woa<2, 2, 4>;
template [[host_name("tf_row_projection_woa_q8_f32")]] [[kernel]] decltype(tf_row_projection_woa<2, 2, 8>) tf_row_projection_woa<2, 2, 8>;
