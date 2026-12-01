// x W^T for MLX affine W on the tensor units: exact codes (4-bit ones plus 128) in the MMAs, fp32 group sums scaled, bias times fp32 row sums.
// M5 Metal 4 MPP cooperative-tensor, 8-simdgroup BM=128, and double-buffered staging patterns informed by Apache-2.0 incoai/splash & mlx-serve kernels.
#include <metal_stdlib>
using namespace metal;
#include "../nax.h"
using namespace tfp;

// Defines: TF_BITS (2-6 or 8), TF_GROUP (32, 64 or 128), TF_OUT_T (bfloat, or float for sums another pass adds).
#ifndef TF_OUT_T
#define TF_OUT_T bfloat
#endif
// TF_I8: x as int8 with an fp32 scale a TF_QG columns (32 or 64), int8 codes, int32 sums (affine_mm_i8.h).
#if defined(TF_I8)
#if TF_GROUP == 128 || TF_QG > TF_GROUP
#error "TF_I8 takes groups of 32 or 64, TF_QG within one"
#endif
typedef int8_t AM_T;   // x's and the code tile's element
typedef int32_t AM_ACC; // a group's sums
#define AM_XA , const device float* XA [[buffer(14)]]
#define AM_XA_ARG XA
#else
typedef bfloat AM_T;
typedef float AM_ACC;
#define AM_XA
#define AM_XA_ARG nullptr
#endif
// TF_FOLD (the fp4 int8 form): a weight row's scales are powers of two a few octaves apart, so each group's codes go
// into the tile shifted by its scale's octaves over the row's least one, and the int32 sums run on across groups:
// the only step left between multiply-accumulates is where x's scale changes, every TF_QF columns (64, 128 or 256),
// and the row's least scale multiplies its column once at the end. B holds a byte a weight row (its least scale
// byte, [experts * n]), then a byte an expert: 1 when one of its rows spans more octaves than an int8 holds; that
// expert's tiles keep the codes unshifted and scale each group's sums (`wide`).
#if defined(TF_FOLD)
#if !defined(TF_FP4) || !defined(TF_I8) || !defined(TF_CODED) || (TF_QF != 64 && TF_QF != 128 && TF_QF != 256)
#error "TF_FOLD takes the fp4 int8 form, x's scale a 64, 128 or 256 columns"
#endif
#define AM_QCOLS TF_QF
#define AM_WIDE(b, a, expert) (((const device uchar*)(b))[long((a).experts & 0xffff) * (a).n + (expert)] != 0)
#else
#define AM_WIDE(b, a, expert) false
// TF_SYM (8-bit codes, groups of 64): a weight row's scale is the same over each TF_QF columns (256) and its bias
// minus 128 scales, so a weight is its scale times the int8 code q - 128 (`row_projection.symScan` checks a matrix).
// The int32 sums then run on over those columns, as the folded form's: one step where x's scale and the row's
// change, no bias and no row sums.
#if defined(TF_SYM)
#if !defined(TF_I8) || TF_BITS != 8 || TF_GROUP != 64 || TF_QF != 256
#error "TF_SYM takes the int8 form at 8 bits, groups of 64, a scale a 256 columns"
#endif
#define AM_QCOLS TF_QF
#elif defined(TF_I8)
#define AM_QCOLS TF_QG
#endif
#endif
constant constexpr int STEP_BYTES = 8 * TF_BITS; // a weight row's bytes in one 64-deep step
constant constexpr int HALF_BYTES = 4 * TF_BITS; // a thread's half of them (32 codes)
constant constexpr int NG = TF_GROUP > 64 ? 1 : 64 / TF_GROUP; // groups a step touches (g128: one, over two steps)
#if defined(TF_I8)
constant constexpr int PAD = 64 + 16;             // 16-byte aligned tile row pitch for uint4 + MPP tensor loads
#else
constant constexpr int PAD = 64 + 8;              // the code tile's row pitch (elements)
#endif
#if defined(TF_FOLD) || defined(TF_SYM)
constant constexpr int AM_TILE_STRIDE = 64 * PAD;
constant constexpr int AM_SB_STRIDE = NG * 128;
#define AM_TILE_ELEMS (2 * AM_TILE_STRIDE)
#define AM_SB_ELEMS (2 * AM_SB_STRIDE)
#else
#define AM_TILE_ELEMS (64 * PAD)
#define AM_SB_ELEMS (NG * 128)
#endif
#if defined(TF_I8)
constant constexpr float OFF = TF_BITS == 8 ? -128.0f : 0.0f; // 8-bit codes as int8 (q - 128); bias + 128 scale undoes it
#else
constant constexpr float OFF = TF_BITS == 4 ? 128.0f : 0.0f; // bf16(128 + q) is q's bits ORed with 0x4300; bias - 128 scale undoes it
#endif

struct MmArgs {
  int rows, n, k, experts; // rows (sorted by expert for a gather), outputs a row, depth, experts (gather)
};

// A dense matmul's pitches, and each batch's start in x, y (elements), the sums and the weights (rows).
// depth > 0: the batches are stretches of the depth instead, a.k each of the weights' `depth` (batch b from b * a.k;
// x_batch a.k, sums_batch 1, w_batch 0): their sums go to y's batches, for a pass to add.
struct MmStrides {
  int x_row, y_row, sums_row, x_batch, y_batch, sums_batch, w_batch, depth;
};

// Each row's fp32 sum over each group of x (row pitch a.n, or a.k when 0), in order: the bias's operand.
#if !defined(TF_I8) // int8: affine_mm_i8.h
[[kernel]] void tf_affine_row_sums(const device bfloat* X [[buffer(0)]], constant MmArgs& a [[buffer(5)]],
                                   device float* XS [[buffer(6)]], uint2 gid [[thread_position_in_grid]]) {
  const int g = int(gid.x), r = int(gid.y), groups = a.k / TF_GROUP;
  if (g >= groups || r >= a.rows) return;
  const device bfloat4* xv = (const device bfloat4*)(X + long(r) * (a.n > 0 ? a.n : a.k) + g * TF_GROUP);
  float sum = 0.0f;
  for (int i = 0; i < TF_GROUP / 4; i++) {
    const float4 v = float4(xv[i]);
    sum += v.x;
    sum += v.y;
    sum += v.z;
    sum += v.w;
  }
  XS[long(r) * groups + g] = sum;
}
#endif

// (lo | hi) = a * (b0 | b1): a group's first 16-deep slice, its destination overwritten.
inline void am_first(thread frag<AM_ACC>& lo, thread frag<AM_ACC>& hi, thread const frag<AM_T>& a,
                     thread const frag<AM_T>& b0, thread const frag<AM_T>& b1) {
#ifndef TF_SIMD_FRAGS
  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<AM_T, AM_T, AM_ACC>();
  auto right = op.template get_right_input_cooperative_tensor<AM_T, AM_T, AM_ACC>();
  auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                            metal::remove_addrspace_t<decltype(right)>, AM_ACC>();
  TF_UNROLL
  for (short e = 0; e < 8; e++) {
    left[e] = a[e];
    right[e] = b0[e];
    right[8 + e] = b1[e];
  }
  op.run(left, right, acc);
  TF_UNROLL
  for (short e = 0; e < 8; e++) {
    lo[e] = acc[e];
    hi[e] = acc[8 + e];
  }
#else
  lo = frag<float>(0);
  hi = frag<float>(0);
  mma_16x32<false, true>(lo, hi, a, b0, b1);
#endif
}

// A thread's 32 codes of one weight row in a step (16-byte loads; 8 bytes at 2 bits; words at 3, 5 and 6 bits).
#if TF_BITS == 2
struct Codes {
  uint2 v;
};

inline Codes am_load(const device uchar* w) {
  return Codes{*(const device uint2*)w};
}
#elif TF_BITS % 4 != 0
struct Codes {
  uint v[TF_BITS];
};

inline Codes am_load(const device uchar* w) {
  Codes c;
  TF_UNROLL
  for (short i = 0; i < TF_BITS; i++) {
    c.v[i] = ((const device uint*)w)[i];
  }
  return c;
}
#else
struct Codes {
  uint4 v[TF_BITS / 4];
};

inline Codes am_load(const device uchar* w) {
  Codes c;
  TF_UNROLL
  for (short i = 0; i < TF_BITS / 4; i++) {
    c.v[i] = ((const device uint4*)w)[i];
  }
  return c;
}
#endif

// The codes plus OFF, exactly, as bf16 into the tile row (16-byte stores).
inline void am_codes(thread const Codes& c, threadgroup bfloat* out) {
  threadgroup uint4* o = (threadgroup uint4*)out;
#if TF_BITS == 2
  TF_UNROLL
  for (short i = 0; i < 2; i++) { // a word's 16 codes, as themselves (no offset): byte j holds codes 4j..4j+3
    const uint w = c.v[i];
    const float4 f0 = float4(as_type<uchar4>(w & 0x03030303u)), f1 = float4(as_type<uchar4>((w >> 2) & 0x03030303u));
    const float4 f2 = float4(as_type<uchar4>((w >> 4) & 0x03030303u)), f3 = float4(as_type<uchar4>((w >> 6) & 0x03030303u));
    TF_UNROLL
    for (short j = 0; j < 4; j++) {
      o[2 * i + j / 2][2 * (j % 2)] = as_type<uint>(ushort2(as_type<ushort>(bfloat(f0[j])), as_type<ushort>(bfloat(f1[j]))));
      o[2 * i + j / 2][2 * (j % 2) + 1] = as_type<uint>(ushort2(as_type<ushort>(bfloat(f2[j])), as_type<ushort>(bfloat(f3[j]))));
    }
  }
#elif TF_BITS % 4 != 0
  TF_UNROLL
  for (short i = 0; i < 8; i++) { // codes 4i .. 4i + 3 of the little-endian bit stream, as themselves
    float f[4];
    TF_UNROLL
    for (short j = 0; j < 4; j++) {
      const short at = TF_BITS * (4 * i + j), word = at / 32, shift = at % 32;
      uint v = c.v[word] >> shift;
      if (shift + TF_BITS > 32) v |= c.v[word + 1] << (32 - shift);
      f[j] = float(v & ((1u << TF_BITS) - 1u));
    }
    o[i / 2][2 * (i % 2)] = as_type<uint>(ushort2(as_type<ushort>(bfloat(f[0])), as_type<ushort>(bfloat(f[1]))));
    o[i / 2][2 * (i % 2) + 1] = as_type<uint>(ushort2(as_type<ushort>(bfloat(f[2])), as_type<ushort>(bfloat(f[3]))));
  }
#elif TF_BITS == 4
  TF_UNROLL
  for (short i = 0; i < 4; i++) {
    const uint w = c.v[0][i];
    const uint lo = w & 0x0f0f0f0fu, hi = (w >> 4) & 0x0f0f0f0fu;
    o[i] = uint4(0x43004300u | (lo & 0xffu) | ((hi & 0xffu) << 16),
                 0x43004300u | ((lo >> 8) & 0xffu) | (((hi >> 8) & 0xffu) << 16),
                 0x43004300u | ((lo >> 16) & 0xffu) | (((hi >> 16) & 0xffu) << 16),
                 0x43004300u | (lo >> 24) | ((hi >> 24) << 16));
  }
#else
  TF_UNROLL
  for (short i = 0; i < 8; i++) {
    const float4 f = float4(as_type<uchar4>(c.v[i / 4][i % 4]));
    o[i / 2][2 * (i % 2)] = as_type<uint>(ushort2(as_type<ushort>(bfloat(f.x)), as_type<ushort>(bfloat(f.y))));
    o[i / 2][2 * (i % 2) + 1] = as_type<uint>(ushort2(as_type<ushort>(bfloat(f.z)), as_type<ushort>(bfloat(f.w))));
  }
#endif
}


// A block of the code tile as the transposed right operand: 8-byte loads on M5 (PAD rows, 16-column blocks).
#if !defined(TF_I8) && !defined(TF_SIMD_FRAGS) // int8: affine_mm_i8.h
#define am_tile_frag frag_get_tg
#elif !defined(TF_I8)
#define am_tile_frag frag_get_t
#endif

// A lane's two rows (home.y and home.y + 8) of each of its TM fragments: their starts in x and in the row sums.
template <int TM>
struct AmRows {
  const device AM_T* x[TM][2];
  const device float* s[TM][2];
#if defined(TF_I8)
  const device float* a[TM][2]; // the rows' int8 scales, one a TF_QG columns
#endif
};

// The fragment of x at column c from a lane's two row starts (8-byte loads on M5).
#if defined(TF_I8)
#include "affine_mm_i8.h"
#else
inline frag<bfloat> am_frag(const device bfloat* r0, const device bfloat* r1, int c, short2 home) {
#ifndef TF_SIMD_FRAGS
  return frag<bfloat>(*(const device bfloat4*)(r0 + c + home.x), *(const device bfloat4*)(r1 + c + home.x));
#else
  frag<bfloat> f;
  TF_UNROLL
  for (short e = 0; e < 8; e++) {
    f[e] = (e < 4 ? r0 : r1)[c + home.x + TF_COL(e)];
  }
  return f;
#endif
}
#endif

// One step's MMAs and group epilogues for the first TL of TM row fragments (TL < TM: a tile's tail, the rest dead).
#if !defined(TF_I8) // int8: affine_mm_i8.h
template <int TM, int TL>
inline void am_step(thread frag<float> (&acc)[TM][2], thread const AmRows<TM>& rows, int k,
                    const threadgroup bfloat* tile, const threadgroup float* sb, int tn, short2 home) {
  frag<float> part[TL][2];
  TF_UNROLL
  for (short q = 0; q < 4; q++) { // the step's four 16-deep slices, every row fragment's chain interleaved
    frag<bfloat> b0, b1, a[TL];
    am_tile_frag(b0, tile, PAD, tn, 16 * q, home);
    am_tile_frag(b1, tile, PAD, tn + 16, 16 * q, home);
    TF_UNROLL
    for (short m = 0; m < TL; m++) {
      a[m] = am_frag(rows.x[m][0], rows.x[m][1], k + 16 * q, home);
    }
    TF_UNROLL
    for (short m = 0; m < TL; m++) {
      if (q % (TF_GROUP / 16) == 0) {
        am_first(part[m][0], part[m][1], a[m], b0, b1);
      } else {
        mma_16x32<false, true>(part[m][0], part[m][1], a[m], b0, b1);
      }
    }
    if ((q + 1) % (TF_GROUP / 16) == 0) { // a group's sums done: its scale, its bias times the row sums
      const int g = q / (TF_GROUP / 16);
      const threadgroup float* sg = sb + g * 128;
      TF_UNROLL
      for (short m = 0; m < TL; m++) {
        const float xr0 = rows.s[m][0][k / TF_GROUP + g], xr1 = rows.s[m][1][k / TF_GROUP + g];
        TF_UNROLL
        for (short j = 0; j < 2; j++) {
          TF_UNROLL
          for (short c = 0; c < 4; c++) {
            const int col = tn + 16 * j + home.x + TF_COL(c);
            const float s = sg[col], b = sg[64 + col];
            acc[m][j][c] += s * part[m][j][c] + b * xr0;
            acc[m][j][4 + c] += s * part[m][j][4 + c] + b * xr1;
          }
        }
      }
    }
  }
}
#endif

// am_step at g128: a group spans two steps, so its sums carry over (`part`) and its epilogue follows the second.
template <int TM, int TL>
inline void am_step128(thread frag<float> (&acc)[TM][2], thread frag<float> (&part)[TM][2], thread const AmRows<TM>& rows,
                       int k, const threadgroup bfloat* tile, const threadgroup float* sb, int tn, short2 home) {
  const bool opens = k % 128 == 0;
  TF_UNROLL
  for (short q = 0; q < 4; q++) {
    frag<bfloat> b0, b1, a[TL];
    frag_get_t(b0, tile, PAD, tn, 16 * q, home);
    frag_get_t(b1, tile, PAD, tn + 16, 16 * q, home);
    TF_UNROLL
    for (short m = 0; m < TL; m++) {
      a[m] = am_frag(rows.x[m][0], rows.x[m][1], k + 16 * q, home);
    }
    TF_UNROLL
    for (short m = 0; m < TL; m++) {
      if (opens && q == 0) {
        am_first(part[m][0], part[m][1], a[m], b0, b1);
      } else {
        mma_16x32<false, true>(part[m][0], part[m][1], a[m], b0, b1);
      }
    }
  }
  if (opens) return;
  TF_UNROLL
  for (short m = 0; m < TL; m++) {
    const float xr0 = rows.s[m][0][k / 128], xr1 = rows.s[m][1][k / 128];
    TF_UNROLL
    for (short j = 0; j < 2; j++) {
      TF_UNROLL
      for (short c = 0; c < 4; c++) {
        const int col = tn + 16 * j + home.x + TF_COL(c);
        const float s = sb[col], b = sb[64 + col];
        acc[m][j][c] += s * part[m][j][c] + b * xr0;
        acc[m][j][4 + c] += s * part[m][j][4 + c] + b * xr1;
      }
    }
  }
}

// TF_CODED: the scales and biases as a byte a group naming its pair in a table (row_projection.zig's encodePairs):
// S holds the bytes and B the table's [256][2] bf16, the values the checkpoint has for the group.
#if defined(TF_FOLD)
#define AM_S_T uchar
#define AM_B_AT(b, wrow, off) ((const device bfloat*)((const device uchar*)(b) + (wrow))) // the row's least scale byte
#elif defined(TF_CODED)
#define AM_S_T uchar
#define AM_B_AT(b, wrow, off) (b)
#else
#define AM_S_T bfloat
#define AM_B_AT(b, wrow, off) ((b) + (off))
#endif

#if defined(TF_FOLD)
// A folded tile's sums times their columns' least scales (sb's first 64: a value a weight row of the tile).
template <int TM>
inline void am_fold_scale(thread frag<float> (&acc)[TM][2], const threadgroup float* sb, int tn, short2 home) {
  const threadgroup float* cols = sb + tn + home.x;
  const float4 c0 = *(const threadgroup float4*)cols, c1 = *(const threadgroup float4*)(cols + 16);
  TF_UNROLL
  for (short i = 0; i < TM; i++) {
    acc[i][0] *= frag<float>(c0, c0);
    acc[i][1] *= frag<float>(c1, c1);
  }
}
#endif

// TM 16-row fragments (`live` rows; a dead row's start is a live one's) times a [64, K] code block.
template <int TM>
inline void am_k_loop(thread frag<float> (&acc)[TM][2], thread const AmRows<TM>& rows, int K, int live,
                      const device uchar* wq, const device AM_S_T* scales, const device bfloat* biases,
                      threadgroup AM_T* tile, threadgroup float* sb, int tn, uint t, short2 home, bool wide = false) {
  threadgroup AM_T* mine = tile + (t / 2) * PAD + 32 * (t % 2);
  const int g_mine = TF_GROUP == 32 ? int(t % 2) : 0; // at g32 each thread of a pair takes one group's scale and bias
#if TF_GROUP == 128
  frag<float> part[TM][2]; // a group's sums across its two steps
#endif
  TF_UNROLL
  for (short i = 0; i < TM; i++) {
    acc[i][0] = frag<float>(0);
    acc[i][1] = frag<float>(0);
  }
#if defined(TF_FOLD)
  const int least = int(*(const device uchar*)biases); // the weight row's least scale byte
  if (t % 2 == 0) sb[t / 2] = ldexp(0.5f, least - 127); // its value (the codes' values are in halves)
  {
    const int over0 = int(scales[g_mine]) - least;
    am_codes(am_load(wq), mine, wide ? 0 : over0);
    if (wide) sb[128 + g_mine * 64 + t / 2] = ldexp(1.0f, over0);
    wq += STEP_BYTES;
    scales += NG;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#if !defined(TF_SIMD_FRAGS)
  if (!wide) {
    using namespace mpp::tensor_ops;
    constexpr int SM = 16 * TM;
    constexpr int QF_STEPS = TF_QF / 64;
    constexpr auto d_set = matmul2d_descriptor(SM, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto d_acc = matmul2d_descriptor(SM, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d_set, execution_simdgroup> op_set;
    matmul2d<d_acc, execution_simdgroup> op_acc;
    const array<int, 2> tstr{1, PAD};
    auto ct_a = op_set.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto sB0 = tensor(tile + tn * PAD, extents<int, 16, 32>(), tstr);
    auto chain = op_set.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a)>,
                                                                    metal::remove_addrspace_t<decltype(sB0)>, int32_t>();
    thread uint* aw = (thread uint*)&ct_a;
    for (int k0 = 0; k0 < K; k0 += TF_QF) {
      TF_UNROLL
      for (short s = 0; s < QF_STEPS; s++) {
        const int k = k0 + int(s) * 64;
        if (k >= K) break;
        const int cur = (k >> 6) & 1, nxt = cur ^ 1;
        const bool more = k + 64 < K;
        Codes nw;
        int nover = 0;
        if (more) {
          nw = am_load(wq);
          nover = int(scales[g_mine]) - least;
        }
        if (live > 0) {
          TF_UNROLL
          for (short q = 0; q < 4; q++) {
            const int kk = k + int(q) * 16 + home.x;
            TF_UNROLL
            for (short m = 0; m < TM; m++) {
              aw[2 * m + 0] = *(const device uint*)(rows.x[m][0] + kk);
              aw[2 * m + 1] = *(const device uint*)(rows.x[m][1] + kk);
            }
            auto sB = tensor(tile + cur * AM_TILE_STRIDE + tn * PAD + int(q) * 16, extents<int, 16, 32>(), tstr);
            if (s == 0 && q == 0) op_set.run(ct_a, sB, chain); else op_acc.run(ct_a, sB, chain);
          }
        }
        if (more) {
#if !defined(AM_X_NODECODE)
          am_codes(nw, mine + nxt * AM_TILE_STRIDE, nover);
#endif
          wq += STEP_BYTES;
          scales += NG;
#if !defined(AM_X_NOBARRIER)
          threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
        }
      }
      if (live > 0) {
        const int b = k0 / TF_QF;
        TF_UNROLL
        for (short m = 0; m < TM; m++) {
          const float xa0 = rows.a[m][0][b], xa1 = rows.a[m][1][b];
          TF_UNROLL
          for (short j = 0; j < 2; j++) {
            const short base = 16 * m + 8 * j;
            const float4 p0 = float4(int4(chain[base + 0], chain[base + 1], chain[base + 2], chain[base + 3]));
            const float4 p1 = float4(int4(chain[base + 4], chain[base + 5], chain[base + 6], chain[base + 7]));
            acc[m][j] += frag<float>(xa0 * p0, xa1 * p1);
          }
        }
      }
    }
  } else
#endif
  {
    frag<AM_ACC> chain[TM][2];
    TF_UNROLL
    for (short i = 0; i < TM; i++) {
      chain[i][0] = frag<AM_ACC>(0);
      chain[i][1] = frag<AM_ACC>(0);
    }
    for (int k = 0; k < K; k += 64) {
      const int cur = (k >> 6) & 1, nxt = cur ^ 1;
      const bool more = k + 64 < K;
      Codes nw;
      int nover = 0;
      if (more) {
        nw = am_load(wq);
        nover = int(scales[g_mine]) - least;
      }
      const threadgroup AM_T* cur_tile = tile + cur * AM_TILE_STRIDE;
      if (wide) {
        if (live > 16 * (TM - 1)) {
          am_step_wide<TM, TM>(acc, chain, rows, k, cur_tile, sb + cur * 128, tn, home);
        } else if (TM > 1 && live > 0) {
          am_step_wide<TM, 1>(acc, chain, rows, k, cur_tile, sb + cur * 128, tn, home);
        }
      } else {
        const bool ends = (k + 64) % TF_QF == 0 || k + 64 >= K;
        if (live > 16 * (TM - 1)) {
          am_step_fold<TM, TM>(acc, chain, rows, k, ends, cur_tile, tn, home);
        } else if (TM > 1 && live > 0) {
          am_step_fold<TM, 1>(acc, chain, rows, k, ends, cur_tile, tn, home);
        }
      }
      if (more) {
#if !defined(AM_X_NODECODE)
        am_codes(nw, mine + nxt * AM_TILE_STRIDE, wide ? 0 : nover);
#endif
        if (wide) sb[128 + nxt * 128 + g_mine * 64 + t / 2] = ldexp(1.0f, nover);
        wq += STEP_BYTES;
        scales += NG;
#if !defined(AM_X_NOBARRIER)
        threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
      }
    }
  }
  am_fold_scale<TM>(acc, sb, tn, home);
#elif defined(TF_SYM)
  frag<AM_ACC> chain[TM][2]; // the int32 sums since x's and the row's scales last changed
  TF_UNROLL
  for (short i = 0; i < TM; i++) {
    chain[i][0] = frag<AM_ACC>(0);
    chain[i][1] = frag<AM_ACC>(0);
  }
  {
    am_codes(am_load(wq), mine);
    if (t % 2 == 0) sb[t / 2] = float(scales[0]);
    wq += STEP_BYTES;
    scales += NG;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (int k = 0; k < K; k += 64) {
    const int cur = (k >> 6) & 1, nxt = cur ^ 1;
    const int sb_cur = ((k / TF_QF) & 1) * 64;
    const bool more = k + 64 < K;
    const bool next_sb = more && ((k + 64) % TF_QF == 0);
    Codes nw;
    float ns = 0.0f;
    if (more) {
      nw = am_load(wq);
      if (next_sb && t % 2 == 0) ns = float(scales[0]);
    }
    const bool ends = (k + 64) % TF_QF == 0 || k + 64 >= K;
    if (live > 16 * (TM - 1)) {
      am_step_sym<TM, TM>(acc, chain, rows, k, ends, tile + cur * AM_TILE_STRIDE, sb + sb_cur, tn, home);
    } else if (TM > 1 && live > 0) {
      am_step_sym<TM, 1>(acc, chain, rows, k, ends, tile + cur * AM_TILE_STRIDE, sb + sb_cur, tn, home);
    }
    if (more) {
      am_codes(nw, mine + nxt * AM_TILE_STRIDE);
      if (next_sb && t % 2 == 0) sb[(((k + 64) / TF_QF) & 1) * 64 + t / 2] = ns;
      wq += STEP_BYTES;
      scales += NG;
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
#else
  for (int k = 0; k < K; k += 64) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
#if defined(AM_X_NODECODE) // a check's timing: the first step's codes stand for every step's
    if (k == 0)
#endif
    am_codes(am_load(wq), mine);
    if (TF_GROUP == 32 || t % 2 == 0) {
#if defined(TF_CODED)
      const device bfloat* pair = biases + 2 * int(scales[g_mine]);
#if defined(TF_FP4)
      const float s = 0.5f * float(pair[0]); // the tile holds the codes' values in halves
#else
      const float s = float(pair[0]);
#endif
      sb[g_mine * 128 + t / 2] = s;
      sb[g_mine * 128 + 64 + t / 2] = float(pair[1]) - OFF * s;
#else
      const float s = float(scales[g_mine]);
      sb[g_mine * 128 + t / 2] = s;
      sb[g_mine * 128 + 64 + t / 2] = float(biases[g_mine]) - OFF * s;
#endif
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#if TF_GROUP == 128
    if (live > 16 * (TM - 1)) {
      am_step128<TM, TM>(acc, part, rows, k, tile, sb, tn, home);
    } else if (TM > 1 && live > 0) {
      am_step128<TM, 1>(acc, part, rows, k, tile, sb, tn, home);
    }
    wq += STEP_BYTES;
    scales += k % 128 == 64 ? 1 : 0;
#if !defined(TF_CODED)
    biases += k % 128 == 64 ? 1 : 0;
#endif
#else
    if (live > 16 * (TM - 1)) {
      am_step<TM, TM>(acc, rows, k, tile, sb, tn, home);
    } else if (TM > 1 && live > 0) { // a tail with only the first fragment live
      am_step<TM, 1>(acc, rows, k, tile, sb, tn, home);
    }
    wq += STEP_BYTES;
    scales += NG;
#if !defined(TF_CODED)
    biases += NG;
#endif
#endif
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
}

// A simdgroup's TM x 2 fragments to rows dst[i] of y (ld N), rows below live only: rows put back in another order.
template <int TM>
inline void am_scatter(thread const frag<float> (&acc)[TM][2], device TF_OUT_T* y, const device int32_t* dst, int N,
                       int col, int live, short2 home) {
#ifndef TF_SIMD_FRAGS
  TF_UNROLL
  for (short i = 0; i < TM; i++) {
    TF_UNROLL
    for (short h = 0; h < 2; h++) {
      const int r = 16 * i + home.y + 8 * h;
      if (r < live) {
        device TF_OUT_T* yr = y + long(dst[r]) * N + col + home.x;
        const short o = 4 * h;
        *(device vec<TF_OUT_T, 4>*)yr = vec<TF_OUT_T, 4>(float4(acc[i][0][o], acc[i][0][o + 1], acc[i][0][o + 2], acc[i][0][o + 3]));
        *(device vec<TF_OUT_T, 4>*)(yr + 16) = vec<TF_OUT_T, 4>(float4(acc[i][1][o], acc[i][1][o + 1], acc[i][1][o + 2], acc[i][1][o + 3]));
      }
    }
  }
#else
  TF_UNROLL
  for (short i = 0; i < TM; i++) {
    TF_UNROLL
    for (short e = 0; e < 8; e++) {
      const int r = 16 * i + home.y + (e >> 2) * 8;
      if (r < live) {
        device TF_OUT_T* yr = y + long(dst[r]) * N + col + home.x + TF_COL(e);
        yr[0] = TF_OUT_T(acc[i][0][e]);
        yr[16] = TF_OUT_T(acc[i][1][e]);
      }
    }
  }
#endif
}

template <int TM>
inline void am_store(thread const frag<float> (&acc)[TM][2], device TF_OUT_T* out, int N, int live, int live_cols, short2 home) {
  if (live_cols <= 0) return;
  TF_UNROLL
  for (short i = 0; i < TM; i++) {
    TF_UNROLL
    for (short j = 0; j < 2; j++) {
      if (live == 16 * TM && live_cols >= 32) {
        frag_put(acc[i][j], out, N, 16 * i, 16 * j, home);
      } else {
        frag_put_in(acc[i][j], out, N, 16 * i, 16 * j, home, live, live_cols);
      }
    }
  }
}

// The tile'th BM-row tile over experts in order: its expert, first row and row count (false past the last tile).
template <int BM>
// `packed`: the expert count, and from bit 16 a row count at or under which an expert has no tiles (its rows run elsewhere).
inline bool am_tile(const device int32_t* offsets, int packed, int total, int tile, uint lane, thread int& expert,
                    thread int& row, thread int& rows) {
  const int experts = packed & 0xffff, least = packed >> 16;
  int before = 0;
  for (int base = 0; base < experts; base += 32) {
    const int e = base + int(lane);
#ifdef TF_OFFS_END
    const int first = e < experts ? offsets[e] : offsets[experts], last = e < experts ? offsets[e + 1] : offsets[experts];
#else
    const int first = e < experts ? offsets[e] : total, last = e + 1 < experts ? offsets[e + 1] : total;
#endif
    const int count = select((last - first + BM - 1) / BM, 0, last - first <= least);
    const int upto = before + simd_prefix_inclusive_sum(count);
    const int owner = simd_sum(int(upto <= tile));
    if (owner < 32) {
      expert = base + owner;
      row = simd_shuffle(first, ushort(owner)) + (tile - simd_shuffle(upto - count, ushort(owner))) * BM;
      rows = min(BM, simd_shuffle(last, ushort(owner)) - row);
      return true;
    }
    before = simd_shuffle(upto, ushort(31));
  }
  return false;
}

// A simdgroup's row starts: rows [row, row + rows) of x and its row sums, or with `order` sorted rows' token rows (order / topk).
template <int TM>
inline AmRows<TM> am_rows(const device AM_T* x, int ldx, const device float* xs, int ldxs, int row, int rows, int tm,
                          short2 home, const device int32_t* order, int topk, const device float* xa) {
  AmRows<TM> r;
  TF_UNROLL
  for (short m = 0; m < TM; m++) {
    TF_UNROLL
    for (short h = 0; h < 2; h++) {
      const int i = tm + 16 * m + home.y + 8 * h;
      const int at = row + (i < rows ? i : 0); // a dead row reads a live one; its sums never reach y
      const long src = order != nullptr ? long(order[at] / topk) : long(at);
      r.x[m][h] = x + src * ldx;
      r.s[m][h] = xs + src * ldxs;
#if defined(TF_I8)
      r.a[m][h] = xa + src * (ldxs * TF_GROUP / AM_QCOLS);
#endif
    }
  }
  return r;
}

// Rows [row, row + rows) of x times weight rows [wrow0, wrow0 + 64) of a [*, K] matrix into y (ld N) at column col.
template <int BM>
inline void am_block(const device AM_T* x, int ldx, const device float* xs, int ldxs, int row, int rows, int K,
                     int ldy, int col, long wrow0, const device uint32_t* w, const device AM_S_T* scales,
                     const device bfloat* biases, device TF_OUT_T* y, threadgroup AM_T* tile, threadgroup float* sb,
                     uint sg, uint lane, const device float* xa, const device int32_t* dst = nullptr,
                     const device int32_t* order = nullptr, int topk = 1, int kw = 0, int k0 = 0, bool wide = false,
                     int col_limit = 64) {
  const int KW = kw > 0 ? kw : K; // the weight rows' whole depth, of which this call takes K from k0 (a stretch)
  constexpr int SM = BM / 2;
  constexpr int TM = SM / 16;
  const int t = int(sg) * 32 + int(lane);
  const int tm = SM * int(sg / 2), tn = 32 * int(sg % 2), live = clamp(rows - tm, 0, SM);
  const int live_cols = clamp(col_limit - tn, 0, 32);
  const long wrow = wrow0 + t / 2;
  const short2 home = frag_home(ushort(lane));
  const AmRows<TM> starts = am_rows<TM>(x, ldx, xs, ldxs, row, rows, tm, home, order, topk, xa);
  frag<float> acc[TM][2];
  am_k_loop<TM>(acc, starts, K, live,
                (const device uchar*)w + wrow * (KW * TF_BITS / 8) + k0 * TF_BITS / 8 + HALF_BYTES * (t % 2),
                scales + wrow * (KW / TF_GROUP) + k0 / TF_GROUP, AM_B_AT(biases, wrow, wrow * (KW / TF_GROUP) + k0 / TF_GROUP), tile,
                sb, tn, uint(t), home, wide);
  if (dst != nullptr) {
    if (live > 0) am_scatter<TM>(acc, y, dst + row + tm, ldy, col + tn, live, home);
  } else {
    am_store<TM>(acc, y + long(row + tm) * ldy + col + tn, ldy, live, live_cols, home);
  }
}

// y [rows, n] = x [rows, k] W^T: 64x64 tiles (clamped at a.n when unaligned), a batch along tg.z (MmStrides).
[[kernel]] void tf_affine_mm(const device AM_T* X [[buffer(0)]], const device uint32_t* W [[buffer(1)]],
                             const device AM_S_T* S [[buffer(2)]], const device bfloat* B [[buffer(3)]],
                             const device float* XS [[buffer(4)]], constant MmArgs& a [[buffer(5)]],
                             device TF_OUT_T* Y [[buffer(6)]], constant MmStrides& st [[buffer(7)]] AM_XA,
                             uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                             uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup AM_T tile[AM_TILE_ELEMS];
  threadgroup float sb[AM_SB_ELEMS];
  const int row = int(tg.y) * 64, col = int(tg.x) * 64, b = int(tg.z);
  am_block<64>(X + long(b) * st.x_batch, st.x_row, XS + long(b) * st.sums_batch * (a.k / TF_GROUP),
               st.sums_row * (a.k / TF_GROUP), row, min(64, a.rows - row), a.k, st.y_row, col,
               long(b) * st.w_batch + col, W, S, B, Y + long(b) * st.y_batch, tile, sb, sg, lane,
#if defined(TF_I8)
               XA + long(b) * st.sums_batch * (a.k / AM_QCOLS),
#else
               nullptr,
#endif
               nullptr, nullptr, 1, st.depth, st.depth > 0 ? b * a.k : 0, false, min(64, a.n - col));
}

#define TF_GATHER(BM)                                                                                                   \
  [[kernel]] void tf_affine_gather_##BM(                                                                                \
      const device AM_T* X [[buffer(0)]], const device uint32_t* W [[buffer(1)]],                                      \
      const device AM_S_T* S [[buffer(2)]], const device bfloat* B [[buffer(3)]],                                      \
      const device float* XS [[buffer(4)]], constant MmArgs& a [[buffer(5)]], device TF_OUT_T* Y [[buffer(6)]],       \
      const device int32_t* OFFS [[buffer(7)]] AM_XA, uint sg [[simdgroup_index_in_threadgroup]],                     \
      uint lane [[thread_index_in_simdgroup]], uint3 tg [[threadgroup_position_in_grid]]) {                           \
    threadgroup AM_T tile[AM_TILE_ELEMS];                                                                              \
    threadgroup float sb[AM_SB_ELEMS];                                                                                 \
    int expert, row, rows;                                                                                             \
    if (!am_tile<BM>(OFFS, a.experts, a.rows, int(tg.y), lane, expert, row, rows)) return;                            \
    const int col = int(tg.x) * 64;                                                                                    \
    am_block<BM>(X, a.k, XS, a.k / TF_GROUP, row, rows, a.k, a.n, col, long(expert) * a.n + col, W, S, B, Y,   \
                 tile, sb, sg, lane, AM_XA_ARG, nullptr, nullptr, 1, 0, 0, AM_WIDE(B, a, expert));                     \
  }
TF_GATHER(32)
TF_GATHER(64)

// The gathers with each sorted row's output put back at row DST[row] (e.g. the (row, slot) pairs' own order).
#define TF_GATHER_SCATTER(BM)                                                                                           \
  [[kernel]] void tf_affine_gather_scatter_##BM(                                                                        \
      const device AM_T* X [[buffer(0)]], const device uint32_t* W [[buffer(1)]],                                      \
      const device AM_S_T* S [[buffer(2)]], const device bfloat* B [[buffer(3)]],                                      \
      const device float* XS [[buffer(4)]], constant MmArgs& a [[buffer(5)]], device TF_OUT_T* Y [[buffer(6)]],       \
      const device int32_t* OFFS [[buffer(7)]], const device int32_t* DST [[buffer(8)]] AM_XA,                        \
      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],                            \
      uint3 tg [[threadgroup_position_in_grid]]) {                                                                     \
    threadgroup AM_T tile[AM_TILE_ELEMS];                                                                              \
    threadgroup float sb[AM_SB_ELEMS];                                                                                 \
    int expert, row, rows;                                                                                             \
    if (!am_tile<BM>(OFFS, a.experts, a.rows, int(tg.y), lane, expert, row, rows)) return;                            \
    const int col = int(tg.x) * 64;                                                                                    \
    am_block<BM>(X, a.k, XS, a.k / TF_GROUP, row, rows, a.k, a.n, col, long(expert) * a.n + col, W, S, B, Y,   \
                 tile, sb, sg, lane, AM_XA_ARG, DST, nullptr, 1, 0, 0, AM_WIDE(B, a, expert));                         \
  }
TF_GATHER_SCATTER(32)
TF_GATHER_SCATTER(64)

#if defined(TF_GLU_WEIGHTED)
// DeepSeek-V4.1's SwiGLU: bf16-rounded gate and up, w * silu(min(g, limit)) * clamp(u, +-limit) in fp32, rounded once.
inline bfloat am_swiglu(float g, float u, float limit, float w) {
  const float gate = min(float(bfloat(g)), limit);
  const float up = clamp(float(bfloat(u)), -limit, limit);
  return bfloat(w * (gate / (1.0f + metal::precise::exp(-gate)) * up));
}
#elif defined(TF_GLU_PLAIN)
// mlx-lm's compiled SwiGLU on bf16 rows (LFM2): silu(g) * u, rounded to bf16 at each step; `limit` unused.
inline bfloat am_swiglu(float g, float u, float limit, float) {
  const float gt = float(bfloat(g));
  const bfloat s = static_cast<bfloat>(1.0f / (1.0f + metal::precise::exp(-gt)));
  const bfloat silu = static_cast<bfloat>(gt * float(s));
  return static_cast<bfloat>(float(silu) * float(bfloat(u)));
}
#else
// The glue's SwiGLU in bf16 (glm_act2): MLX's bf16 exp and abs, nn.silu's x * sigmoid(x), gate and up clipped at `limit`.
inline bfloat am_sigmoid(bfloat x) {
  const bfloat e = bfloat(__metal_exp(float(bfloat(__metal_fabs(float(x), __METAL_MAYBE_FAST_MATH__))), __METAL_MAYBE_FAST_MATH__));
  const bfloat y = bfloat(1) / (bfloat(1) + e);
  return (x < 0) ? y : (bfloat(1) - y);
}

inline bfloat am_swiglu(float g, float u, float limit, float) {
  const float lim = float(bfloat(limit));
  const bfloat gt = bfloat(metal::min(float(bfloat(g)), lim));
  const bfloat up = bfloat(metal::min(metal::max(float(bfloat(u)), -lim), lim));
  const bfloat sl = gt * am_sigmoid(gt);
  return sl * up;
}
#endif

// Gate (j 0) and up (j 1) fragments as SwiGLU outputs into y (ld N), rows below live only; ws: rows' route weights.
template <int TM>
inline void am_store_glu(thread const frag<float> (&acc)[TM][2], device bfloat* y, int N, int live, short2 home,
                         float limit, const device float* ws) {
#if !defined(TF_SIMD_FRAGS) && !defined(AM_X_NOGLU)
  TF_UNROLL
  for (short i = 0; i < TM; i++) {
    TF_UNROLL
    for (short h = 0; h < 2; h++) {
      const int r = 16 * i + home.y + 8 * h;
      if (r < live) {
#if defined(TF_GLU_WEIGHTED)
        const float w = ws[r];
#else
        const float w = 1.0f;
#endif
        const short o = 4 * h;
        *(device bfloat4*)(y + long(r) * N + home.x) = bfloat4(
            am_swiglu(acc[i][0][o + 0], acc[i][1][o + 0], limit, w),
            am_swiglu(acc[i][0][o + 1], acc[i][1][o + 1], limit, w),
            am_swiglu(acc[i][0][o + 2], acc[i][1][o + 2], limit, w),
            am_swiglu(acc[i][0][o + 3], acc[i][1][o + 3], limit, w));
      }
    }
  }
#else
  TF_UNROLL
  for (short i = 0; i < TM; i++) {
    TF_UNROLL
    for (short e = 0; e < 8; e++) {
      const int r = 16 * i + home.y + (e >> 2) * 8;
#if defined(TF_GLU_WEIGHTED)
      const float w = r < live ? ws[r] : 0.0f;
#else
      const float w = 1.0f;
#endif
#if defined(AM_X_NOGLU) // a check's timing: the sums stored as they are
      if (r < live) y[long(r) * N + home.x + TF_COL(e)] = bfloat(acc[i][0][e] + acc[i][1][e] + w);
#else
      if (r < live) y[long(r) * N + home.x + TF_COL(e)] = am_swiglu(acc[i][0][e], acc[i][1][e], limit, w);
#endif
    }
  }
#endif
}

#if defined(TF_GLU_WEIGHTED)
#define TF_GLU_WS , const device float *WS [[buffer(13)]]
#define TF_GLU_WS_AT(r) (WS + (r))
#else
#define TF_GLU_WS
#define TF_GLU_WS_AT(r) nullptr
#endif

// The routed experts' gate and up over token rows read through ORDER (pair / topk), SwiGLU'd into act [rows, n]: 32 columns a tile.
#define TF_GATHER_GLU(BM)                                                                                               \
  [[kernel]] void tf_affine_gather_glu_##BM(                                                                            \
      const device AM_T* X [[buffer(0)]], const device uint32_t* WG [[buffer(1)]],                                     \
      const device AM_S_T* SG [[buffer(2)]], const device bfloat* BG [[buffer(3)]],                                    \
      const device float* XS [[buffer(4)]], constant MmArgs& a [[buffer(5)]], device bfloat* Y [[buffer(6)]],          \
      const device int32_t* OFFS [[buffer(7)]], const device int32_t* ORDER [[buffer(8)]],                            \
      const device uint32_t* WU [[buffer(9)]], const device AM_S_T* SU [[buffer(10)]],                                 \
      const device bfloat* BU [[buffer(11)]], constant float2& glu [[buffer(12)]] TF_GLU_WS AM_XA,                     \
      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],                            \
      uint3 tg [[threadgroup_position_in_grid]]) {                                                                     \
    constexpr int SM = BM / 2;                                                                                         \
    constexpr int TM = SM / 16;                                                                                        \
    threadgroup AM_T tile[AM_TILE_ELEMS];                                                                              \
    threadgroup float sb[AM_SB_ELEMS];                                                                                 \
    int expert, row, rows;                                                                                             \
    if (!am_tile<BM>(OFFS, a.experts, a.rows, int(tg.y), lane, expert, row, rows)) return;                            \
    const int c0 = int(tg.x) * 32, t = int(sg) * 32 + int(lane), tr = t / 2;                                         \
    const bool up = ((tr >> 4) & 1) != 0; /* tile rows by 16: gate, up, gate, up for columns c0.., c0 + 16.. */        \
    const long wrow = long(expert) * a.n + c0 + (tr >> 5) * 16 + (tr & 15);                                           \
    const int tm = SM * int(sg / 2), tn = 32 * int(sg % 2), live = clamp(rows - tm, 0, SM);                           \
    const short2 home = frag_home(ushort(lane));                                                                       \
    const AmRows<TM> starts = am_rows<TM>(X, a.k, XS, a.k / TF_GROUP, row, rows, tm, home, ORDER, int(glu.x),        \
                                          AM_XA_ARG);                                                                  \
    frag<float> acc[TM][2];                                                                                            \
    am_k_loop<TM>(acc, starts, a.k, live,                                                                              \
                  (const device uchar*)(up ? WU : WG) + wrow * (a.k * TF_BITS / 8) + HALF_BYTES * (t % 2),            \
                  (up ? SU : SG) + wrow * (a.k / TF_GROUP), AM_B_AT((up ? BU : BG), wrow, wrow * (a.k / TF_GROUP)), tile, sb, tn, \
                  uint(t), home, AM_WIDE(BG, a, expert) || AM_WIDE(BU, a, expert));                                   \
    am_store_glu<TM>(acc, Y + long(row + tm) * a.n + c0 + tn / 2, a.n, live, home, glu.y, TF_GLU_WS_AT(row + tm));    \
  }
TF_GATHER_GLU(32)
TF_GATHER_GLU(64)

// =========================================================================
// 8-simdgroup (4x2 = 256 threads, BM=128, BN=64, SM=32, SN=32) M5 Metal 4 MPP kernels:
// - tf_affine_mm_128: TF_SYM dense (2x weight reuse, 1 uint4/thread/step, unroll4, 32x32x64)
// - tf_affine_gather_128 / gather_scatter_128 / gather_glu_128: TF_FOLD FP4 MoE (384 vs 516 tiles, 16 FP4 codes/thread)
// =========================================================================
#if defined(TF_FOLD) && !defined(TF_SIMD_FRAGS)
inline uint4 am_fp4_unpack16(uint2 w, uint over) {
  const uint keep = 0x01010101u * (0xffu >> over);
  return uint4(
      (am_fp4(am_spread4(w.x & 0xffffu)) & keep) << over,
      (am_fp4(am_spread4(w.x >> 16))     & keep) << over,
      (am_fp4(am_spread4(w.y & 0xffffu)) & keep) << over,
      (am_fp4(am_spread4(w.y >> 16))     & keep) << over);
}

inline void am_gather_128_fold(const device int8_t* X, const device uint32_t* W, const device uchar* S,
                               const device bfloat* B, constant MmArgs& a, device TF_OUT_T* Y,
                               const device int32_t* OFFS, const device int32_t* DST, const device float* XA,
                               threadgroup int8_t* tile, threadgroup float* sb,
                               uint sg, uint lane, uint3 tg) {
  using namespace mpp::tensor_ops;
  int expert, row, rows;
  if (!am_tile<128>(OFFS, a.experts, a.rows, int(tg.y), lane, expert, row, rows)) return;
  const bool wide = AM_WIDE(B, a, expert);
  const int t = int(sg) * 32 + int(lane);
  const int tm = int(sg / 2) * 32, tn = int(sg % 2) * 32;
  const int live = clamp(rows - tm, 0, 32);
  const int n0 = int(tg.x) * 64;
  const short2 home = frag_home(ushort(lane));
  const int wr = t / 4, q4 = t & 3, wc = 16 * q4, g_mine = q4 >> 1;
  const long wrow = long(expert) * a.n + n0 + wr;
  const int least = int(((const device uchar*)B)[wrow]);
  if (q4 == 0) sb[wr] = ldexp(0.5f, least - 127);

  const device uint2* wq = (const device uint2*)((const device uchar*)W + wrow * (a.k / 2) + 8 * q4);
  const device uchar* sp = S + wrow * (a.k / 32) + g_mine;
  threadgroup uint4* mine0 = (threadgroup uint4*)(tile + wr * PAD + wc);
  threadgroup uint4* mine1 = (threadgroup uint4*)(tile + AM_TILE_STRIDE + wr * PAD + wc);

  tensor<device int8_t, dextents<int, 2>, tensor_inline> tA((device int8_t*)(X + long(row + tm) * a.k),
                                                            dextents<int, 2>(a.k, max(live, 1)));
  const array<int, 2> tstr{1, PAD};
  const int blocks = a.k / TF_QF;
  frag<float> acc[2][2];
  TF_UNROLL
  for (short i = 0; i < 2; i++) {
    acc[i][0] = frag<float>(0);
    acc[i][1] = frag<float>(0);
  }

  {
    const uint ov0 = uint(int(*sp) - least);
    *mine0 = am_fp4_unpack16(*wq, wide ? 0u : ov0);
    if (wide && (q4 & 1) == 0) sb[128 + g_mine * 64 + wr] = ldexp(1.0f, int(ov0));
    wq += 4;
    sp += 2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (!wide) {
    constexpr int QF_STEPS = TF_QF / 64;
    constexpr auto d_set = matmul2d_descriptor(32, 32, 64, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto d_acc = matmul2d_descriptor(32, 32, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d_set, execution_simdgroup> op_set;
    matmul2d<d_acc, execution_simdgroup> op_acc;
    auto sA0 = tA.template slice<64, 32>(0, 0);
    auto sB0 = tensor(tile + tn * PAD, extents<int, 64, 32>(), tstr);
    auto chain = op_set.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(sA0)>,
                                                                    metal::remove_addrspace_t<decltype(sB0)>, int32_t>();
    const int nblocks = a.k / TF_QF;
    for (int b = 0; b < nblocks; b++) {
      const int k0 = b * TF_QF;
      TF_UNROLL
      for (short s = 0; s < QF_STEPS; s++) {
        const int k = k0 + int(s) * 64;
        const int cur = int(s) & 1, nxt = cur ^ 1;
        const bool more = k + 64 < a.k;
        uint2 nw = uint2(0);
        uint nov = 0;
        if (more) {
          nw = *wq;
          nov = uint(int(*sp) - least);
        }
        if (live > 0) {
          auto sA = tA.template slice<64, 32>(k, 0);
          auto sB = tensor(tile + cur * AM_TILE_STRIDE + tn * PAD, extents<int, 64, 32>(), tstr);
          if (s == 0) op_set.run(sA, sB, chain); else op_acc.run(sA, sB, chain);
        }
        if (more) {
          *(nxt ? mine1 : mine0) = am_fp4_unpack16(nw, nov);
          wq += 4;
          sp += 2;
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
      }
      if (live > 0) {
        TF_UNROLL
        for (short m = 0; m < 2; m++) {
          const float xa0 = XA[long(row + tm + min(16 * m + int(home.y), live - 1)) * blocks + b];
          const float xa1 = XA[long(row + tm + min(16 * m + int(home.y) + 8, live - 1)) * blocks + b];
          TF_UNROLL
          for (short j = 0; j < 2; j++) {
            const short base = 16 * m + 8 * j;
            const float4 p0 = float4(int4(chain[base + 0], chain[base + 1], chain[base + 2], chain[base + 3]));
            const float4 p1 = float4(int4(chain[base + 4], chain[base + 5], chain[base + 6], chain[base + 7]));
            acc[m][j] += frag<float>(xa0 * p0, xa1 * p1);
          }
        }
      }
    }
  } else {
    constexpr auto d_set32 = matmul2d_descriptor(32, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<d_set32, execution_simdgroup> op_set32;
    auto sA0 = tA.template slice<32, 32>(0, 0);
    auto sB0 = tensor(tile + tn * PAD, extents<int, 32, 32>(), tstr);
    auto part = op_set32.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(sA0)>,
                                                                     metal::remove_addrspace_t<decltype(sB0)>, int32_t>();
    for (int k = 0; k < a.k; k += 64) {
      const int cur = (k >> 6) & 1, nxt = cur ^ 1;
      const bool more = k + 64 < a.k;
      uint2 nw = uint2(0);
      uint nov = 0;
      if (more) {
        nw = *wq;
        nov = uint(int(*sp) - least);
      }
      if (live > 0) {
        const int b = k / TF_QF;
        TF_UNROLL
        for (short h = 0; h < 2; h++) {
          auto sA = tA.template slice<32, 32>(k + 32 * h, 0);
          auto sB = tensor(tile + cur * AM_TILE_STRIDE + tn * PAD + 32 * h, extents<int, 32, 32>(), tstr);
          op_set32.run(sA, sB, part);
          const threadgroup float* cols = sb + 128 + cur * 128 + h * 64 + tn + home.x;
          const float4 sc[2] = {*(const threadgroup float4*)cols, *(const threadgroup float4*)(cols + 16)};
          TF_UNROLL
          for (short m = 0; m < 2; m++) {
            const float xa0 = XA[long(row + tm + min(16 * m + int(home.y), live - 1)) * blocks + b];
            const float xa1 = XA[long(row + tm + min(16 * m + int(home.y) + 8, live - 1)) * blocks + b];
            TF_UNROLL
            for (short j = 0; j < 2; j++) {
              const short base = 16 * m + 8 * j;
              const float4 p0 = float4(int4(part[base + 0], part[base + 1], part[base + 2], part[base + 3]));
              const float4 p1 = float4(int4(part[base + 4], part[base + 5], part[base + 6], part[base + 7]));
              acc[m][j] += frag<float>(sc[j] * (xa0 * p0), sc[j] * (xa1 * p1));
            }
          }
        }
      }
      if (more) {
        *(nxt ? mine1 : mine0) = am_fp4_unpack16(nw, 0u);
        if ((q4 & 1) == 0) sb[128 + nxt * 128 + g_mine * 64 + wr] = ldexp(1.0f, int(nov));
        wq += 4;
        sp += 2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }
  if (live > 0) {
    am_fold_scale<2>(acc, sb, tn, home);
    if (DST != nullptr) {
      am_scatter<2>(acc, Y, DST + row + tm, a.n, n0 + tn, live, home);
    } else {
      am_store<2>(acc, Y + long(row + tm) * a.n + n0 + tn, a.n, live, 32, home);
    }
  }
}
#endif

#if defined(TF_I8) && !defined(TF_FOLD) && !defined(TF_CODED) && TF_GROUP == 64 && TF_QG == 64 && TF_BITS == 4 && !defined(TF_SIMD_FRAGS)
inline void am_load_tile16(const device uchar* wp, threadgroup uint4* dst) {
  const uint2 w2 = *(const device uint2*)wp;
  *dst = uint4(am_spread4(w2.x & 0xffffu), am_spread4(w2.x >> 16), am_spread4(w2.y & 0xffffu), am_spread4(w2.y >> 16));
}
#endif

[[kernel]] void tf_affine_mm_128(const device AM_T* X [[buffer(0)]], const device uint32_t* W [[buffer(1)]],
                                 const device AM_S_T* S [[buffer(2)]], const device bfloat* B [[buffer(3)]],
                                 const device float* XS [[buffer(4)]], constant MmArgs& a [[buffer(5)]],
                                 device TF_OUT_T* Y [[buffer(6)]], constant MmStrides& st [[buffer(7)]] AM_XA,
                                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                 uint3 tg [[threadgroup_position_in_grid]]) {
#if defined(TF_SYM) && !defined(TF_SIMD_FRAGS)
  using namespace mpp::tensor_ops;
  threadgroup int8_t tile[AM_TILE_ELEMS];
  threadgroup float sb[128];
  const int row = int(tg.y) * 128, col = int(tg.x) * 64, bz = int(tg.z);
  const int rows = min(128, a.rows - row);
  const int col_limit = min(64, a.n - col);
  const int tm = int(sg / 2) * 32, tn = int(sg % 2) * 32;
  const int live = clamp(rows - tm, 0, 32);
  const int live_cols = clamp(col_limit - tn, 0, 32);
  const int t = int(sg) * 32 + int(lane);
  const short2 home = frag_home(ushort(lane));
  const int KW = st.depth > 0 ? st.depth : a.k;
  const int k_off = st.depth > 0 ? bz * a.k : 0;
  const int wr = t / 4, q4 = t & 3, wc = 16 * q4;
  const long wrow = long(bz) * st.w_batch + col + wr;

  const device uint4* wq = (const device uint4*)((const device uchar*)W + wrow * KW + k_off + wc);
  const device bfloat* sp = S + wrow * (KW / TF_GROUP) + k_off / TF_GROUP;
  threadgroup uint4* mine0 = (threadgroup uint4*)(tile + wr * PAD + wc);
  threadgroup uint4* mine1 = (threadgroup uint4*)(tile + AM_TILE_STRIDE + wr * PAD + wc);

  const device int8_t* x_base = X + long(bz) * st.x_batch + long(row + tm) * st.x_row;
  const device float* xa_base = XA + long(bz) * st.sums_batch * (a.k / AM_QCOLS);
  const long xa_stride = long(st.sums_row) * (a.k / AM_QCOLS);

  tensor<device int8_t, dextents<int, 2>, tensor_inline> tA((device int8_t*)x_base,
                                                            dextents<int, 2>(st.x_row, max(live, 1)));
  constexpr int QF_STEPS = TF_QF / 64;
  constexpr auto d_set = matmul2d_descriptor(32, 32, 64, false, true, true, matmul2d_descriptor::mode::multiply);
  constexpr auto d_acc = matmul2d_descriptor(32, 32, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d_set, execution_simdgroup> op_set;
  matmul2d<d_acc, execution_simdgroup> op_acc;
  const array<int, 2> tstr{1, PAD};
  auto sA0 = tA.template slice<64, 32>(0, 0);
  auto sB0 = tensor(tile + tn * PAD, extents<int, 64, 32>(), tstr);
  auto chain = op_set.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(sA0)>,
                                                                  metal::remove_addrspace_t<decltype(sB0)>, int32_t>();
  frag<float> acc[2][2];
  TF_UNROLL
  for (short i = 0; i < 2; i++) {
    acc[i][0] = frag<float>(0);
    acc[i][1] = frag<float>(0);
  }

  {
    *mine0 = (*wq) ^ uint4(0x80808080u);
    if (q4 == 0) sb[wr] = float(sp[0]);
    wq += 4;
    sp += NG;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const int nblocks = a.k / TF_QF;
  for (int b = 0; b < nblocks; b++) {
    const int k0 = b * TF_QF;
    const int sb_cur = (b & 1) * 64;
    TF_UNROLL
    for (short s = 0; s < QF_STEPS; s++) {
      const int k = k0 + int(s) * 64;
      const int cur = int(s) & 1, nxt = cur ^ 1;
      const bool more = k + 64 < a.k;
      const bool next_sb = more && (s == QF_STEPS - 1);
      uint4 nv = uint4(0);
      float ns = 0.0f;
      if (more) {
        nv = *wq;
        if (next_sb && q4 == 0) ns = float(sp[0]);
      }
      if (live > 0) {
        auto sA = tA.template slice<64, 32>(k, 0);
        auto sB = tensor(tile + cur * AM_TILE_STRIDE + tn * PAD, extents<int, 64, 32>(), tstr);
        if (s == 0) op_set.run(sA, sB, chain); else op_acc.run(sA, sB, chain);
      }
      if (more) {
        *(nxt ? mine1 : mine0) = nv ^ uint4(0x80808080u);
        if (next_sb && q4 == 0) sb[(sb_cur ^ 64) + wr] = ns;
        wq += 4;
        sp += NG;
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
    if (live > 0) {
      const threadgroup float* cols = sb + sb_cur + tn + home.x;
      const float4 sc[2] = {*(const threadgroup float4*)cols, *(const threadgroup float4*)(cols + 16)};
      TF_UNROLL
      for (short m = 0; m < 2; m++) {
        const float xa0 = xa_base[long(row + tm + min(16 * m + int(home.y), live - 1)) * xa_stride + b];
        const float xa1 = xa_base[long(row + tm + min(16 * m + int(home.y) + 8, live - 1)) * xa_stride + b];
        TF_UNROLL
        for (short j = 0; j < 2; j++) {
          const short base = 16 * m + 8 * j;
          const float4 p0 = float4(int4(chain[base + 0], chain[base + 1], chain[base + 2], chain[base + 3]));
          const float4 p1 = float4(int4(chain[base + 4], chain[base + 5], chain[base + 6], chain[base + 7]));
          acc[m][j] += frag<float>(sc[j] * (xa0 * p0), sc[j] * (xa1 * p1));
        }
      }
    }
  }
  if (live > 0) {
    am_store<2>(acc, Y + long(bz) * st.y_batch + long(row + tm) * st.y_row + col + tn, st.y_row, live, live_cols, home);
  }
#elif defined(TF_I8) && !defined(TF_FOLD) && !defined(TF_CODED) && TF_GROUP == 64 && TF_QG == 64 && TF_BITS == 4 && !defined(TF_SIMD_FRAGS)
  // 8-SG BM=128 BN=64 double-buffered matmul2d(32,32,64) for 4-bit g64 affine.
  using namespace mpp::tensor_ops;
  threadgroup int8_t tile[2][64 * PAD];
  threadgroup float sb[2][128];
  const int row = int(tg.y) * 128, col = int(tg.x) * 64, bz = int(tg.z);
  const int rows = min(128, a.rows - row);
  const int col_limit = min(64, a.n - col);
  const int tm = int(sg / 2) * 32, tn = int(sg % 2) * 32;
  const int live = clamp(rows - tm, 0, 32);
  const int live_cols = clamp(col_limit - tn, 0, 32);
  const int t = int(sg) * 32 + int(lane);
  const int KW = st.depth > 0 ? st.depth : a.k;
  const int k_off = st.depth > 0 ? bz * a.k : 0;
  const int wr = t / 4, q4 = t & 3, wc = 16 * q4;
  const long wrow = long(bz) * st.w_batch + col + min(wr, max(col_limit - 1, 0));

  const device uchar* wq = (const device uchar*)W + wrow * (KW / 2) + k_off / 2 + q4 * 8;
  const device bfloat* sp = S + wrow * (KW / 64) + k_off / 64;
  const device bfloat* bp = B + wrow * (KW / 64) + k_off / 64;
  threadgroup uint4* mine0 = (threadgroup uint4*)(tile[0] + wr * PAD + wc);
  threadgroup uint4* mine1 = (threadgroup uint4*)(tile[1] + wr * PAD + wc);

  am_load_tile16(wq, mine0);
  if (q4 == 0) {
    sb[0][wr] = float(sp[0]);
    sb[0][64 + wr] = float(bp[0]);
  }
  wq += STEP_BYTES;
  sp += 1;
  bp += 1;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto d_set = matmul2d_descriptor(32, 32, 64, false, true, true, matmul2d_descriptor::mode::multiply);
  matmul2d<d_set, execution_simdgroup> op_set;
  const array<int, 2> tstr{1, PAD};
  const int sm0 = row + min(tm, max(rows - 1, 0));
  device int8_t* x_base = (device int8_t*)(X + long(bz) * st.x_batch + long(sm0) * st.x_row);
  const int groups = a.k / 64;
  const int ldxs = st.sums_row * groups;
  const device float* xsb = XS + long(bz) * st.sums_batch * groups + long(sm0) * ldxs;
  const device float* xab = XA + long(bz) * st.sums_batch * groups + long(sm0) * ldxs;

  tensor<device int8_t, dextents<int, 2>, tensor_inline> tA(x_base, dextents<int, 2>(st.x_row, max(live, 1)));
  auto tA0 = tA.template slice<64, 32>(0, 0);
  auto tB0 = tensor(tile[0] + tn * PAD, extents<int, 64, 32>(), tstr);
  auto part = op_set.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(tA0)>,
                                                                  metal::remove_addrspace_t<decltype(tB0)>, int32_t>();
  float4 acc[8];
  TF_UNROLL
  for (short i = 0; i < 8; i++) acc[i] = float4(0.0f);

  const int r0 = int(part.get_multidimensional_index(ushort(0))[1]);
  const int r1 = int(part.get_multidimensional_index(ushort(4))[1]);
  const int r2 = int(part.get_multidimensional_index(ushort(16))[1]);
  const int r3 = int(part.get_multidimensional_index(ushort(20))[1]);
  const int c0 = int(part.get_multidimensional_index(ushort(0))[0]);
  const int c1 = int(part.get_multidimensional_index(ushort(8))[0]);
  const int o0 = min(r0, max(live - 1, 0)) * ldxs;
  const int o1 = min(r1, max(live - 1, 0)) * ldxs;
  const int o2 = min(r2, max(live - 1, 0)) * ldxs;
  const int o3 = min(r3, max(live - 1, 0)) * ldxs;

  for (int step = 0; step < groups; step++) {
    const int cur = step & 1, nxt = cur ^ 1;
    const bool more = step + 1 < groups;
    if (more) {
      am_load_tile16(wq, nxt ? mine1 : mine0);
      if (q4 == 0) {
        sb[nxt][wr] = float(sp[0]);
        sb[nxt][64 + wr] = float(bp[0]);
      }
      wq += STEP_BYTES;
      sp += 1;
      bp += 1;
    }
    if (live > 0) {
      auto sA = tA.template slice<64, 32>(step * 64, 0);
      auto sB = tensor(tile[cur] + tn * PAD, extents<int, 64, 32>(), tstr);
      op_set.run(sA, sB, part);

      const threadgroup float* sbp = sb[cur] + tn;
      const float4 sc0 = *(const threadgroup float4*)(sbp + c0);
      const float4 sc1 = *(const threadgroup float4*)(sbp + c1);
      const float4 bs0 = *(const threadgroup float4*)(sbp + 64 + c0);
      const float4 bs1 = *(const threadgroup float4*)(sbp + 64 + c1);

      const float a0v = xab[o0 + step], s0v = xsb[o0 + step];
      acc[0] += sc0 * (a0v * float4(int4(part[0], part[1], part[2], part[3]))) + bs0 * s0v;
      acc[2] += sc1 * (a0v * float4(int4(part[8], part[9], part[10], part[11]))) + bs1 * s0v;

      const float a1v = xab[o1 + step], s1v = xsb[o1 + step];
      acc[1] += sc0 * (a1v * float4(int4(part[4], part[5], part[6], part[7]))) + bs0 * s1v;
      acc[3] += sc1 * (a1v * float4(int4(part[12], part[13], part[14], part[15]))) + bs1 * s1v;

      const float a2v = xab[o2 + step], s2v = xsb[o2 + step];
      acc[4] += sc0 * (a2v * float4(int4(part[16], part[17], part[18], part[19]))) + bs0 * s2v;
      acc[6] += sc1 * (a2v * float4(int4(part[24], part[25], part[26], part[27]))) + bs1 * s2v;

      const float a3v = xab[o3 + step], s3v = xsb[o3 + step];
      acc[5] += sc0 * (a3v * float4(int4(part[20], part[21], part[22], part[23]))) + bs0 * s3v;
      acc[7] += sc1 * (a3v * float4(int4(part[28], part[29], part[30], part[31]))) + bs1 * s3v;
    }

    if (more) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (live > 0 && live_cols > 0) {
    device TF_OUT_T* y_base = Y + long(bz) * st.y_batch + long(row + tm) * st.y_row + col + tn;
    const int rr[4] = {r0, r1, r2, r3};
    const int cc[2] = {c0, c1};
    TF_UNROLL
    for (short g = 0; g < 8; g++) {
      const int r = rr[(g >= 4 ? 2 : 0) + (g & 1)];
      const int c = cc[(g >> 1) & 1];
      if (r < live) {
        if (c + 4 <= live_cols) {
          *(device vec<TF_OUT_T, 4>*)(y_base + long(r) * st.y_row + c) = vec<TF_OUT_T, 4>(acc[g]);
        } else {
          TF_UNROLL
          for (short j = 0; j < 4; j++) {
            if (c + j < live_cols) y_base[long(r) * st.y_row + c + j] = TF_OUT_T(acc[g][j]);
          }
        }
      }
    }
  }
#elif defined(TF_I8) && !defined(TF_FOLD) && !defined(TF_SYM) && !defined(TF_CODED) && TF_GROUP == 64 && TF_QG == 64 && TF_BITS == 8 && !defined(TF_SIMD_FRAGS)
  // 8-SG BM=128 BN=64 double-buffered matmul2d(32,32,64) for non-symmetric 8-bit g64 affine (LM head).
  using namespace mpp::tensor_ops;
  threadgroup int8_t tile[2][64 * PAD];
  threadgroup float sb[2][128];
  const int row = int(tg.y) * 128, col = int(tg.x) * 64, bz = int(tg.z);
  const int rows = min(128, a.rows - row);
  const int col_limit = min(64, a.n - col);
  const int tm = int(sg / 2) * 32, tn = int(sg % 2) * 32;
  const int live = clamp(rows - tm, 0, 32);
  const int live_cols = clamp(col_limit - tn, 0, 32);
  const int t = int(sg) * 32 + int(lane);
  const int KW = st.depth > 0 ? st.depth : a.k;
  const int k_off = st.depth > 0 ? bz * a.k : 0;
  const int wr = t / 4, q4 = t & 3, wc = 16 * q4;
  const long wrow = long(bz) * st.w_batch + col + min(wr, max(col_limit - 1, 0));

  const device uint4* wq = (const device uint4*)((const device uchar*)W + wrow * KW + k_off + wc);
  const device bfloat* sp = S + wrow * (KW / 64) + k_off / 64;
  const device bfloat* bp = B + wrow * (KW / 64) + k_off / 64;
  threadgroup uint4* mine0 = (threadgroup uint4*)(tile[0] + wr * PAD + wc);
  threadgroup uint4* mine1 = (threadgroup uint4*)(tile[1] + wr * PAD + wc);

  *mine0 = (*wq) ^ uint4(0x80808080u);
  if (q4 == 0) {
    const float s0 = float(sp[0]);
    sb[0][wr] = s0;
    sb[0][64 + wr] = float(bp[0]) + 128.0f * s0;
  }
  wq += 4;
  sp += 1;
  bp += 1;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto d_set = matmul2d_descriptor(32, 32, 64, false, true, true, matmul2d_descriptor::mode::multiply);
  matmul2d<d_set, execution_simdgroup> op_set;
  const array<int, 2> tstr{1, PAD};
  const int sm0 = row + min(tm, max(rows - 1, 0));
  device int8_t* x_base = (device int8_t*)(X + long(bz) * st.x_batch + long(sm0) * st.x_row);
  const int groups = a.k / 64;
  const int ldxs = st.sums_row * groups;
  const device float* xsb = XS + long(bz) * st.sums_batch * groups + long(sm0) * ldxs;
  const device float* xab = XA + long(bz) * st.sums_batch * groups + long(sm0) * ldxs;

  tensor<device int8_t, dextents<int, 2>, tensor_inline> tA(x_base, dextents<int, 2>(st.x_row, max(live, 1)));
  auto tA0 = tA.template slice<64, 32>(0, 0);
  auto tB0 = tensor(tile[0] + tn * PAD, extents<int, 64, 32>(), tstr);
  auto part = op_set.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(tA0)>,
                                                                  metal::remove_addrspace_t<decltype(tB0)>, int32_t>();
  float4 acc[8];
  TF_UNROLL
  for (short i = 0; i < 8; i++) acc[i] = float4(0.0f);

  const int r0 = int(part.get_multidimensional_index(ushort(0))[1]);
  const int r1 = int(part.get_multidimensional_index(ushort(4))[1]);
  const int r2 = int(part.get_multidimensional_index(ushort(16))[1]);
  const int r3 = int(part.get_multidimensional_index(ushort(20))[1]);
  const int c0 = int(part.get_multidimensional_index(ushort(0))[0]);
  const int c1 = int(part.get_multidimensional_index(ushort(8))[0]);
  const int o0 = min(r0, max(live - 1, 0)) * ldxs;
  const int o1 = min(r1, max(live - 1, 0)) * ldxs;
  const int o2 = min(r2, max(live - 1, 0)) * ldxs;
  const int o3 = min(r3, max(live - 1, 0)) * ldxs;

  for (int step = 0; step < groups; step++) {
    const int cur = step & 1, nxt = cur ^ 1;
    const bool more = step + 1 < groups;
    if (more) {
      *(nxt ? mine1 : mine0) = (*wq) ^ uint4(0x80808080u);
      if (q4 == 0) {
        const float sn = float(sp[0]);
        sb[nxt][wr] = sn;
        sb[nxt][64 + wr] = float(bp[0]) + 128.0f * sn;
      }
      wq += 4;
      sp += 1;
      bp += 1;
    }
    if (live > 0) {
      auto sA = tA.template slice<64, 32>(step * 64, 0);
      auto sB = tensor(tile[cur] + tn * PAD, extents<int, 64, 32>(), tstr);
      op_set.run(sA, sB, part);

      const threadgroup float* sbp = sb[cur] + tn;
      const float4 sc0 = *(const threadgroup float4*)(sbp + c0);
      const float4 sc1 = *(const threadgroup float4*)(sbp + c1);
      const float4 bs0 = *(const threadgroup float4*)(sbp + 64 + c0);
      const float4 bs1 = *(const threadgroup float4*)(sbp + 64 + c1);

      const float a0v = xab[o0 + step], s0v = xsb[o0 + step];
      acc[0] += sc0 * (a0v * float4(int4(part[0], part[1], part[2], part[3]))) + bs0 * s0v;
      acc[2] += sc1 * (a0v * float4(int4(part[8], part[9], part[10], part[11]))) + bs1 * s0v;

      const float a1v = xab[o1 + step], s1v = xsb[o1 + step];
      acc[1] += sc0 * (a1v * float4(int4(part[4], part[5], part[6], part[7]))) + bs0 * s1v;
      acc[3] += sc1 * (a1v * float4(int4(part[12], part[13], part[14], part[15]))) + bs1 * s1v;

      const float a2v = xab[o2 + step], s2v = xsb[o2 + step];
      acc[4] += sc0 * (a2v * float4(int4(part[16], part[17], part[18], part[19]))) + bs0 * s2v;
      acc[6] += sc1 * (a2v * float4(int4(part[24], part[25], part[26], part[27]))) + bs1 * s2v;

      const float a3v = xab[o3 + step], s3v = xsb[o3 + step];
      acc[5] += sc0 * (a3v * float4(int4(part[20], part[21], part[22], part[23]))) + bs0 * s3v;
      acc[7] += sc1 * (a3v * float4(int4(part[28], part[29], part[30], part[31]))) + bs1 * s3v;
    }

    if (more) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (live > 0 && live_cols > 0) {
    device TF_OUT_T* y_base = Y + long(bz) * st.y_batch + long(row + tm) * st.y_row + col + tn;
    const int rr[4] = {r0, r1, r2, r3};
    const int cc[2] = {c0, c1};
    TF_UNROLL
    for (short g = 0; g < 8; g++) {
      const int r = rr[(g >= 4 ? 2 : 0) + (g & 1)];
      const int c = cc[(g >> 1) & 1];
      if (r < live) {
        if (c + 4 <= live_cols) {
          *(device vec<TF_OUT_T, 4>*)(y_base + long(r) * st.y_row + c) = vec<TF_OUT_T, 4>(acc[g]);
        } else {
          TF_UNROLL
          for (short j = 0; j < 4; j++) {
            if (c + j < live_cols) y_base[long(r) * st.y_row + c + j] = TF_OUT_T(acc[g][j]);
          }
        }
      }
    }
  }
#else
  (void)X; (void)W; (void)S; (void)B; (void)XS; (void)a; (void)Y; (void)st; (void)sg; (void)lane; (void)tg;
#endif
}

[[kernel]] void tf_affine_gather_128(
    const device AM_T* X [[buffer(0)]], const device uint32_t* W [[buffer(1)]],
    const device AM_S_T* S [[buffer(2)]], const device bfloat* B [[buffer(3)]],
    const device float* XS [[buffer(4)]], constant MmArgs& a [[buffer(5)]], device TF_OUT_T* Y [[buffer(6)]],
    const device int32_t* OFFS [[buffer(7)]] AM_XA, uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint3 tg [[threadgroup_position_in_grid]]) {
#if defined(TF_FOLD) && !defined(TF_SIMD_FRAGS)
  threadgroup int8_t tile[AM_TILE_ELEMS];
  threadgroup float sb[AM_SB_ELEMS];
  am_gather_128_fold(X, W, S, B, a, Y, OFFS, nullptr, AM_XA_ARG, tile, sb, sg, lane, tg);
#else
  (void)X; (void)W; (void)S; (void)B; (void)XS; (void)a; (void)Y; (void)OFFS; (void)sg; (void)lane; (void)tg;
#endif
}

[[kernel]] void tf_affine_gather_scatter_128(
    const device AM_T* X [[buffer(0)]], const device uint32_t* W [[buffer(1)]],
    const device AM_S_T* S [[buffer(2)]], const device bfloat* B [[buffer(3)]],
    const device float* XS [[buffer(4)]], constant MmArgs& a [[buffer(5)]], device TF_OUT_T* Y [[buffer(6)]],
    const device int32_t* OFFS [[buffer(7)]], const device int32_t* DST [[buffer(8)]] AM_XA,
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
#if defined(TF_FOLD) && !defined(TF_SIMD_FRAGS)
  threadgroup int8_t tile[AM_TILE_ELEMS];
  threadgroup float sb[AM_SB_ELEMS];
  am_gather_128_fold(X, W, S, B, a, Y, OFFS, DST, AM_XA_ARG, tile, sb, sg, lane, tg);
#elif defined(TF_I8) && !defined(TF_CODED) && TF_GROUP == 64 && TF_QG == 64 && TF_BITS == 4 && !defined(TF_SIMD_FRAGS)
  // 8-SG BM=128 BN=64 double-buffered matmul2d(32,32,64) gather-scatter for 4-bit g64 MoE w_down.
  using namespace mpp::tensor_ops;
  threadgroup int8_t tile[2][64 * PAD];
  threadgroup float sb[2][128];
  int expert, row, rows;
  if (!am_tile<128>(OFFS, a.experts, a.rows, int(tg.y), lane, expert, row, rows)) return;
  const int col = int(tg.x) * 64;
  const int tm = int(sg / 2) * 32, tn = int(sg % 2) * 32;
  const int live = clamp(rows - tm, 0, 32);
  const int t = int(sg) * 32 + int(lane);
  const int wr = t / 4, q4 = t & 3, wc = 16 * q4;
  const long wrow = long(expert) * a.n + col + wr;
  const int groups = a.k / 64;

  const device uchar* wq = (const device uchar*)W + wrow * (a.k / 2) + q4 * 8;
  const device bfloat* sp = S + wrow * groups;
  const device bfloat* bp = B + wrow * groups;
  threadgroup uint4* mine0 = (threadgroup uint4*)(tile[0] + wr * PAD + wc);
  threadgroup uint4* mine1 = (threadgroup uint4*)(tile[1] + wr * PAD + wc);

  am_load_tile16(wq, mine0);
  if (q4 == 0) {
    sb[0][wr] = float(sp[0]);
    sb[0][64 + wr] = float(bp[0]);
  }
  wq += STEP_BYTES;
  sp += 1;
  bp += 1;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto d_set = matmul2d_descriptor(32, 32, 64, false, true, true, matmul2d_descriptor::mode::multiply);
  matmul2d<d_set, execution_simdgroup> op_set;
  const array<int, 2> tstr{1, PAD};
  const int sm0 = row + min(tm, max(rows - 1, 0));
  device int8_t* x_base = (device int8_t*)(X + long(sm0) * a.k);
  const device float* xsb = XS + long(sm0) * groups;
  const device float* xab = XA + long(sm0) * groups;

  tensor<device int8_t, dextents<int, 2>, tensor_inline> tA(x_base, dextents<int, 2>(a.k, max(live, 1)));
  auto tA0 = tA.template slice<64, 32>(0, 0);
  auto tB0 = tensor(tile[0] + tn * PAD, extents<int, 64, 32>(), tstr);
  auto part = op_set.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(tA0)>,
                                                                  metal::remove_addrspace_t<decltype(tB0)>, int32_t>();
  float4 acc[8];
  TF_UNROLL
  for (short i = 0; i < 8; i++) acc[i] = float4(0.0f);

  const int r0 = int(part.get_multidimensional_index(ushort(0))[1]);
  const int r1 = int(part.get_multidimensional_index(ushort(4))[1]);
  const int r2 = int(part.get_multidimensional_index(ushort(16))[1]);
  const int r3 = int(part.get_multidimensional_index(ushort(20))[1]);
  const int c0 = int(part.get_multidimensional_index(ushort(0))[0]);
  const int c1 = int(part.get_multidimensional_index(ushort(8))[0]);
  const int o0 = min(r0, max(live - 1, 0)) * groups;
  const int o1 = min(r1, max(live - 1, 0)) * groups;
  const int o2 = min(r2, max(live - 1, 0)) * groups;
  const int o3 = min(r3, max(live - 1, 0)) * groups;

  for (int step = 0; step < groups; step++) {
    const int cur = step & 1, nxt = cur ^ 1;
    const bool more = step + 1 < groups;
    if (more) {
      am_load_tile16(wq, nxt ? mine1 : mine0);
      if (q4 == 0) {
        sb[nxt][wr] = float(sp[0]);
        sb[nxt][64 + wr] = float(bp[0]);
      }
      wq += STEP_BYTES;
      sp += 1;
      bp += 1;
    }
    if (live > 0) {
      auto sA = tA.template slice<64, 32>(step * 64, 0);
      auto sB = tensor(tile[cur] + tn * PAD, extents<int, 64, 32>(), tstr);
      op_set.run(sA, sB, part);

      const threadgroup float* sbp = sb[cur] + tn;
      const float4 sc0 = *(const threadgroup float4*)(sbp + c0);
      const float4 sc1 = *(const threadgroup float4*)(sbp + c1);
      const float4 bs0 = *(const threadgroup float4*)(sbp + 64 + c0);
      const float4 bs1 = *(const threadgroup float4*)(sbp + 64 + c1);

      const float a0v = xab[o0 + step], s0v = xsb[o0 + step];
      acc[0] += sc0 * (a0v * float4(int4(part[0], part[1], part[2], part[3]))) + bs0 * s0v;
      acc[2] += sc1 * (a0v * float4(int4(part[8], part[9], part[10], part[11]))) + bs1 * s0v;

      const float a1v = xab[o1 + step], s1v = xsb[o1 + step];
      acc[1] += sc0 * (a1v * float4(int4(part[4], part[5], part[6], part[7]))) + bs0 * s1v;
      acc[3] += sc1 * (a1v * float4(int4(part[12], part[13], part[14], part[15]))) + bs1 * s1v;

      const float a2v = xab[o2 + step], s2v = xsb[o2 + step];
      acc[4] += sc0 * (a2v * float4(int4(part[16], part[17], part[18], part[19]))) + bs0 * s2v;
      acc[6] += sc1 * (a2v * float4(int4(part[24], part[25], part[26], part[27]))) + bs1 * s2v;

      const float a3v = xab[o3 + step], s3v = xsb[o3 + step];
      acc[5] += sc0 * (a3v * float4(int4(part[20], part[21], part[22], part[23]))) + bs0 * s3v;
      acc[7] += sc1 * (a3v * float4(int4(part[28], part[29], part[30], part[31]))) + bs1 * s3v;
    }

    if (more) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (live > 0) {
    const device int32_t* dst = DST + row + tm;
    const int rr[4] = {r0, r1, r2, r3};
    const int cc[2] = {c0, c1};
    TF_UNROLL
    for (short g = 0; g < 8; g++) {
      const int r = rr[(g >= 4 ? 2 : 0) + (g & 1)];
      const int c = cc[(g >> 1) & 1];
      if (r < live) {
        *(device vec<TF_OUT_T, 4>*)(Y + long(dst[r]) * a.n + col + tn + c) = vec<TF_OUT_T, 4>(acc[g]);
      }
    }
  }
#else
  (void)X; (void)W; (void)S; (void)B; (void)XS; (void)a; (void)Y; (void)OFFS; (void)DST; (void)sg; (void)lane; (void)tg;
#endif
}

[[kernel]] void tf_affine_gather_glu_128(
    const device AM_T* X [[buffer(0)]], const device uint32_t* WG [[buffer(1)]],
    const device AM_S_T* SG [[buffer(2)]], const device bfloat* BG [[buffer(3)]],
    const device float* XS [[buffer(4)]], constant MmArgs& a [[buffer(5)]], device bfloat* Y [[buffer(6)]],
    const device int32_t* OFFS [[buffer(7)]], const device int32_t* ORDER [[buffer(8)]],
    const device uint32_t* WU [[buffer(9)]], const device AM_S_T* SU [[buffer(10)]],
    const device bfloat* BU [[buffer(11)]], constant float2& glu [[buffer(12)]] TF_GLU_WS AM_XA,
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
#if defined(TF_FOLD) && !defined(TF_SIMD_FRAGS)
  using namespace mpp::tensor_ops;
  threadgroup int8_t tile[AM_TILE_ELEMS];
  threadgroup float sb[AM_SB_ELEMS];
  int expert, row, rows;
  if (!am_tile<128>(OFFS, a.experts, a.rows, int(tg.y), lane, expert, row, rows)) return;
  const bool wide = AM_WIDE(BG, a, expert) || AM_WIDE(BU, a, expert);
  const int c0 = int(tg.x) * 32, t = int(sg) * 32 + int(lane);
  const int tm = int(sg / 2) * 32, tn = int(sg % 2) * 32;
  const int live = clamp(rows - tm, 0, 32);
  const short2 home = frag_home(ushort(lane));
  const int wr = t / 4, q4 = t & 3, wc = 16 * q4, g_mine = q4 >> 1;
  const bool up = ((wr >> 4) & 1) != 0;
  const long wrow = long(expert) * a.n + c0 + (wr >> 5) * 16 + (wr & 15);
  const int least = int(((const device uchar*)(up ? BU : BG))[wrow]);
  if (q4 == 0) sb[wr] = ldexp(0.5f, least - 127);

  const device uint2* wq = (const device uint2*)((const device uchar*)(up ? WU : WG) + wrow * (a.k / 2) + 8 * q4);
  const device uchar* sp = (up ? SU : SG) + wrow * (a.k / 32) + g_mine;
  threadgroup uint4* mine0 = (threadgroup uint4*)(tile + wr * PAD + wc);
  threadgroup uint4* mine1 = (threadgroup uint4*)(tile + AM_TILE_STRIDE + wr * PAD + wc);

  const int topk = int(glu.x);
  const int blocks = a.k / TF_QF;
  const device int8_t* xp[4];
  int tok_r[4];
  TF_UNROLL
  for (short m = 0; m < 2; m++) {
    tok_r[2 * m + 0] = ORDER[row + tm + min(16 * int(m) + int(home.y), max(live - 1, 0))] / topk;
    tok_r[2 * m + 1] = ORDER[row + tm + min(16 * int(m) + int(home.y) + 8, max(live - 1, 0))] / topk;
    xp[2 * m + 0] = X + long(tok_r[2 * m + 0]) * a.k + home.x;
    xp[2 * m + 1] = X + long(tok_r[2 * m + 1]) * a.k + home.x;
  }

  const array<int, 2> tstr{1, PAD};
  constexpr auto d_set = matmul2d_descriptor(32, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply);
  constexpr auto d_acc = matmul2d_descriptor(32, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d_set, execution_simdgroup> op_set;
  matmul2d<d_acc, execution_simdgroup> op_acc;
  auto ct_a = op_set.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto sB0 = tensor(tile + tn * PAD, extents<int, 16, 32>(), tstr);
  auto chain = op_set.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a)>,
                                                                  metal::remove_addrspace_t<decltype(sB0)>, int32_t>();
  thread uint* aw = (thread uint*)&ct_a;

  frag<float> acc[2][2];
  TF_UNROLL
  for (short i = 0; i < 2; i++) {
    acc[i][0] = frag<float>(0);
    acc[i][1] = frag<float>(0);
  }

  {
    const uint ov0 = uint(int(*sp) - least);
    *mine0 = am_fp4_unpack16(*wq, wide ? 0u : ov0);
    if (wide && (q4 & 1) == 0) sb[128 + g_mine * 64 + wr] = ldexp(1.0f, int(ov0));
    wq += 4;
    sp += 2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (!wide) {
    constexpr int QF_STEPS = TF_QF / 64;
    const int nblocks = a.k / TF_QF;
    for (int b = 0; b < nblocks; b++) {
      const int k0 = b * TF_QF;
      TF_UNROLL
      for (short s = 0; s < QF_STEPS; s++) {
        const int k = k0 + int(s) * 64;
        const int cur = int(s) & 1, nxt = cur ^ 1;
        const bool more = k + 64 < a.k;
        uint2 nw = uint2(0);
        uint nov = 0;
        if (more) {
          nw = *wq;
          nov = uint(int(*sp) - least);
        }
        if (live > 0) {
          TF_UNROLL
          for (short q = 0; q < 4; q++) {
            const int kk = k + int(q) * 16;
            aw[0] = *(const device uint*)(xp[0] + kk);
            aw[1] = *(const device uint*)(xp[1] + kk);
            aw[2] = *(const device uint*)(xp[2] + kk);
            aw[3] = *(const device uint*)(xp[3] + kk);
            auto sB = tensor(tile + cur * AM_TILE_STRIDE + tn * PAD + int(q) * 16, extents<int, 16, 32>(), tstr);
            if (s == 0 && q == 0) op_set.run(ct_a, sB, chain); else op_acc.run(ct_a, sB, chain);
          }
        }
        if (more) {
          *(nxt ? mine1 : mine0) = am_fp4_unpack16(nw, nov);
          wq += 4;
          sp += 2;
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
      }
      if (live > 0) {
        TF_UNROLL
        for (short m = 0; m < 2; m++) {
          const float xa0 = XA[long(tok_r[2 * m + 0]) * blocks + b];
          const float xa1 = XA[long(tok_r[2 * m + 1]) * blocks + b];
          TF_UNROLL
          for (short j = 0; j < 2; j++) {
            const short base = 16 * m + 8 * j;
            const float4 p0 = float4(int4(chain[base + 0], chain[base + 1], chain[base + 2], chain[base + 3]));
            const float4 p1 = float4(int4(chain[base + 4], chain[base + 5], chain[base + 6], chain[base + 7]));
            acc[m][j] += frag<float>(xa0 * p0, xa1 * p1);
          }
        }
      }
    }
  } else {
    for (int k = 0; k < a.k; k += 64) {
      const int cur = (k >> 6) & 1, nxt = cur ^ 1;
      const bool more = k + 64 < a.k;
      uint2 nw = uint2(0);
      uint nov = 0;
      if (more) {
        nw = *wq;
        nov = uint(int(*sp) - least);
      }
      if (live > 0) {
        const int b = k / TF_QF;
        TF_UNROLL
        for (short h = 0; h < 2; h++) {
          TF_UNROLL
          for (short q = 0; q < 2; q++) {
            const int kk = k + int(h) * 32 + int(q) * 16;
            aw[0] = *(const device uint*)(xp[0] + kk);
            aw[1] = *(const device uint*)(xp[1] + kk);
            aw[2] = *(const device uint*)(xp[2] + kk);
            aw[3] = *(const device uint*)(xp[3] + kk);
            auto sB = tensor(tile + cur * AM_TILE_STRIDE + tn * PAD + int(h) * 32 + int(q) * 16, extents<int, 16, 32>(), tstr);
            if (q == 0) op_set.run(ct_a, sB, chain); else op_acc.run(ct_a, sB, chain);
          }
          const threadgroup float* cols = sb + 128 + cur * 128 + h * 64 + tn + home.x;
          const float4 sc[2] = {*(const threadgroup float4*)cols, *(const threadgroup float4*)(cols + 16)};
          TF_UNROLL
          for (short m = 0; m < 2; m++) {
            const float xa0 = XA[long(tok_r[2 * m + 0]) * blocks + b];
            const float xa1 = XA[long(tok_r[2 * m + 1]) * blocks + b];
            TF_UNROLL
            for (short j = 0; j < 2; j++) {
              const short base = 16 * m + 8 * j;
              const float4 p0 = float4(int4(chain[base + 0], chain[base + 1], chain[base + 2], chain[base + 3]));
              const float4 p1 = float4(int4(chain[base + 4], chain[base + 5], chain[base + 6], chain[base + 7]));
              acc[m][j] += frag<float>(sc[j] * (xa0 * p0), sc[j] * (xa1 * p1));
            }
          }
        }
      }
      if (more) {
        *(nxt ? mine1 : mine0) = am_fp4_unpack16(nw, 0u);
        if ((q4 & 1) == 0) sb[128 + nxt * 128 + g_mine * 64 + wr] = ldexp(1.0f, int(nov));
        wq += 4;
        sp += 2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }
  if (live > 0) {
    am_fold_scale<2>(acc, sb, tn, home);
    am_store_glu<2>(acc, Y + long(row + tm) * a.n + c0 + tn / 2, a.n, live, home, glu.y, TF_GLU_WS_AT(row + tm));
  }
#else
  (void)X; (void)WG; (void)SG; (void)BG; (void)XS; (void)a; (void)Y; (void)OFFS; (void)ORDER; (void)WU; (void)SU; (void)BU; (void)glu; (void)sg; (void)lane; (void)tg;
#endif
}
