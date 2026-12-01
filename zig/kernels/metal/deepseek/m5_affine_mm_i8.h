// int8 forms of affine_mm.metal's tile pieces (TF_I8), inlined there below AmRows: x and the codes as int8, int32 sums.

#if TF_BITS == 4
// A word's low sixteen bits as four codes, a byte each (code j from bits 4j).
inline uint am_spread4(uint h) {
  const uint x = (h | (h << 8)) & 0x00ff00ffu;
  return (x | (x << 4)) & 0x0f0f0f0fu;
}
#endif
#if defined(TF_FP4)
// Four fp4 e2m1 codes (a byte each: sign, two exponent bits, a mantissa bit) as their values in halves, int8, all
// four in one word's arithmetic: the low three bits m are the value itself up to 4, and past it (the exponent's high
// bit set) m + (m & 3) + 2 where both low bits are set (6, 8, 12); a negative byte is 0x80 + v, then the 0x80 off.
inline uint am_fp4(uint x) {
  const uint both = x & (x >> 1) & 0x01010101u;
  const uint big = ((x >> 2) & 0x01010101u) * 7u;
  const uint mag = (x & 0x07070707u) + (((x & 0x03030303u) + (both << 1)) & big);
  const uint neg = ((x >> 3) & 0x01010101u) * 255u;
  return ((mag | 0x80808080u) - ((mag << 1) & neg)) ^ 0x80808080u;
}
#endif

// The codes as int8 into the tile row (q - 128 at 8 bits): code i of the little-endian bit stream at byte i.
// TF_FOLD: each value doubled `over` times (0 to 3: an fp4 value in halves takes five bits of its int8).
#if defined(TF_FOLD)
inline void am_codes(thread const Codes& c, threadgroup int8_t* out, int over) {
  const uint keep = 0x01010101u * (0xffu >> uint(over));
#else
inline void am_codes(thread const Codes& c, threadgroup int8_t* out) {
#endif
  threadgroup uint* o = (threadgroup uint*)out;
#if TF_BITS == 2
  TF_UNROLL
  for (short i = 0; i < 2; i++) { // byte j of a word holds codes 4j..4j+3, two bits each from the low end
    const uint w = c.v[i];
    TF_UNROLL
    for (short j = 0; j < 4; j++) { // a byte's four codes spread to four bytes in two steps
      const uint b = (w >> (8 * j)) & 0xffu;
      const uint x = (b | (b << 12)) & 0x000f000fu;
      o[4 * i + j] = (x | (x << 6)) & 0x03030303u;
    }
  }
#elif TF_BITS == 8
  threadgroup uint4* o4 = (threadgroup uint4*)out;
  o4[0] = c.v[0] ^ uint4(0x80808080u);
  o4[1] = c.v[1] ^ uint4(0x80808080u);
#elif TF_BITS == 4
  threadgroup uint4* o4 = (threadgroup uint4*)out;
  uint4 r0, r1;
  TF_UNROLL
  for (short i = 0; i < 4; i++) {
    const uint w = c.v[0][i];
#if defined(TF_FOLD)
    const uint a = (am_fp4(am_spread4(w & 0xffffu)) & keep) << uint(over);
    const uint b = (am_fp4(am_spread4(w >> 16)) & keep) << uint(over);
#elif defined(TF_FP4) // fp4 e2m1 codes: each as its value in halves (0, 1, 2, 3, 4, 6, 8, 12, signed), an int8
    const uint a = am_fp4(am_spread4(w & 0xffffu));
    const uint b = am_fp4(am_spread4(w >> 16));
#else
    const uint a = am_spread4(w & 0xffffu);
    const uint b = am_spread4(w >> 16);
#endif
    if (i < 2) {
      r0[2 * i] = a;
      r0[2 * i + 1] = b;
    } else {
      r1[2 * (i - 2)] = a;
      r1[2 * (i - 2) + 1] = b;
    }
  }
  o4[0] = r0;
  o4[1] = r1;
#elif TF_BITS == 3
  TF_UNROLL
  for (short i = 0; i < 8; i++) { // codes 4i..4i+3: twelve bits of the stream, spread to four bytes in two steps
    const short at = 12 * i, word = at / 32, shift = at % 32;
    uint t = c.v[word] >> shift;
    if (shift > 20) t |= c.v[word + 1] << (32 - shift);
    t &= 0xfffu;
    const uint x = (t | (t << 10)) & 0x003f003fu;
    o[i] = (x | (x << 5)) & 0x07070707u;
  }
#else
  TF_UNROLL
  for (short i = 0; i < 8; i++) {
    uint packed = 0;
    TF_UNROLL
    for (short j = 0; j < 4; j++) {
      const short at = TF_BITS * (4 * i + j), word = at / 32, shift = at % 32;
      uint v = c.v[word] >> shift;
      if (shift + TF_BITS > 32) v |= c.v[word + 1] << (32 - shift);
      packed |= (v & ((1u << TF_BITS) - 1u)) << (8 * j);
    }
    o[i] = packed;
  }
#endif
}

// A block of the int8 code tile as the transposed right operand (PAD rows, 16-column blocks).
inline void am_tile_frag(thread frag<int8_t>& f, const threadgroup int8_t* p, int ld, int r, int c, short2 home) {
  const threadgroup int8_t* q = p + (r + home.y) * ld + (c + home.x);
  const char4 v0 = *(const threadgroup char4*)q, v1 = *(const threadgroup char4*)(q + 8 * ld);
  f = frag<int8_t>(v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w);
}

// The fragment of x at column c from a lane's two row starts, int8.
inline frag<int8_t> am_frag(const device int8_t* r0, const device int8_t* r1, int c, short2 home) {
  const char4 v0 = *(const device char4*)(r0 + c + home.x), v1 = *(const device char4*)(r1 + c + home.x);
  return frag<int8_t>(v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w);
}

// am_step in int8: each TF_QG columns' int32 sums scaled by the weights' and x's scales; at a group's end its bias.
template <int TM, int TL>
inline void am_step(thread frag<float> (&acc)[TM][2], thread const AmRows<TM>& rows, int k,
                    const threadgroup AM_T* tile, const threadgroup float* sb, int tn, short2 home) {
  frag<AM_ACC> part[TL][2];
  TF_UNROLL
  for (short q = 0; q < 4; q++) { // the step's four 16-deep slices, every row fragment's chain interleaved
    frag<AM_T> b0, b1, a[TL];
    am_tile_frag(b0, tile, PAD, tn, 16 * q, home);
    am_tile_frag(b1, tile, PAD, tn + 16, 16 * q, home);
    TF_UNROLL
    for (short m = 0; m < TL; m++) {
      a[m] = am_frag(rows.x[m][0], rows.x[m][1], k + 16 * q, home);
    }
#if defined(AM_X_NOMMA) // a check's timing: no multiply-accumulates (the operands' first elements stand for the sums)
    TF_UNROLL
    for (short m = 0; m < TL; m++) {
      part[m][0] = frag<AM_ACC>(int(a[m][0]) + int(b0[0]));
      part[m][1] = frag<AM_ACC>(int(a[m][1]) + int(b1[0]));
    }
#else
    TF_UNROLL
    for (short m = 0; m < TL; m++) {
#if defined(AM_X_NOEPI) // a check's timing: one chain a step, a plain sum of it at the step's end
      if (q == 0) {
#else
      if (q % (TF_QG / 16) == 0) {
#endif
        am_first(part[m][0], part[m][1], a[m], b0, b1);
      } else {
        mma_16x32<false, true>(part[m][0], part[m][1], a[m], b0, b1);
      }
    }
#endif
#if defined(AM_X_NOEPI)
    if (q == 3) {
      TF_UNROLL
      for (short m = 0; m < TL; m++) {
        TF_UNROLL
        for (short j = 0; j < 2; j++) {
          TF_UNROLL
          for (short c = 0; c < 8; c++) acc[m][j][c] += float(part[m][j][c]);
        }
      }
    }
    if (false) {
#else
    if ((q + 1) % (TF_QG / 16) == 0) { // a scale's columns done: weight scale times x's scale; at a group's end its bias
#endif
      const int g = q / (TF_GROUP / 16), h = q / (TF_QG / 16);
      const bool ends = (q + 1) % (TF_GROUP / 16) == 0;
      const threadgroup float* sg = sb + g * 128;
#if !defined(TF_SIMD_FRAGS)
      // a lane's four columns of each half are next to each other: their scales and biases in 16-byte loads
      const threadgroup float* mine = sg + tn + home.x;
      const float4 sc[2] = {*(const threadgroup float4*)mine, *(const threadgroup float4*)(mine + 16)};
      const float4 bs[2] = {ends ? *(const threadgroup float4*)(mine + 64) : float4(0.0f),
                            ends ? *(const threadgroup float4*)(mine + 80) : float4(0.0f)};
      TF_UNROLL
      for (short m = 0; m < TL; m++) {
        const float xa0 = rows.a[m][0][k / TF_QG + h], xa1 = rows.a[m][1][k / TF_QG + h];
        const float xr0 = ends ? rows.s[m][0][k / TF_GROUP + g] : 0.0f, xr1 = ends ? rows.s[m][1][k / TF_GROUP + g] : 0.0f;
        TF_UNROLL
        for (short j = 0; j < 2; j++) {
          const thread frag<AM_ACC>& p = part[m][j];
          const float4 p0 = float4(int4(p[0], p[1], p[2], p[3])), p1 = float4(int4(p[4], p[5], p[6], p[7]));
          acc[m][j] += frag<float>(sc[j] * (xa0 * p0) + bs[j] * xr0, sc[j] * (xa1 * p1) + bs[j] * xr1);
        }
      }
#else
      TF_UNROLL
      for (short m = 0; m < TL; m++) {
        const float xa0 = rows.a[m][0][k / TF_QG + h], xa1 = rows.a[m][1][k / TF_QG + h];
        const float xr0 = ends ? rows.s[m][0][k / TF_GROUP + g] : 0.0f, xr1 = ends ? rows.s[m][1][k / TF_GROUP + g] : 0.0f;
        TF_UNROLL
        for (short j = 0; j < 2; j++) {
          TF_UNROLL
          for (short c = 0; c < 4; c++) {
            const int col = tn + 16 * j + home.x + TF_COL(c);
            const float s = sg[col], b = ends ? sg[64 + col] : 0.0f;
            acc[m][j][c] += s * (xa0 * float(part[m][j][c])) + b * xr0;
            acc[m][j][4 + c] += s * (xa1 * float(part[m][j][4 + c])) + b * xr1;
          }
        }
      }
#endif
    }
  }
}

#if defined(TF_FOLD)
// A folded step: its four slices onto the running int32 sums; where x's scale ends (`ends`), the sums times it.
template <int TM, int TL>
inline void am_step_fold(thread frag<float> (&acc)[TM][2], thread frag<AM_ACC> (&chain)[TM][2],
                         thread const AmRows<TM>& rows, int k, bool ends, const threadgroup AM_T* tile, int tn,
                         short2 home) {
  TF_UNROLL
  for (short q = 0; q < 4; q++) {
    frag<AM_T> b0, b1, a[TL];
    am_tile_frag(b0, tile, PAD, tn, 16 * q, home);
    am_tile_frag(b1, tile, PAD, tn + 16, 16 * q, home);
    TF_UNROLL
    for (short m = 0; m < TL; m++) {
#if defined(AM_X_NOX) // a check's timing: x's first 64 columns stand for every step's
      a[m] = am_frag(rows.x[m][0], rows.x[m][1], 16 * q, home);
#else
      a[m] = am_frag(rows.x[m][0], rows.x[m][1], k + 16 * q, home);
#endif
    }
    TF_UNROLL
    for (short m = 0; m < TL; m++) {
#if defined(AM_X_NOMMA) // a check's timing: no multiply-accumulates (the operands' first elements stand for the sums)
      chain[m][0] = frag<AM_ACC>(int(a[m][0]) + int(b0[0]) + chain[m][0][0]);
      chain[m][1] = frag<AM_ACC>(int(a[m][1]) + int(b1[0]) + chain[m][1][0]);
#else
      mma_16x32<false, true>(chain[m][0], chain[m][1], a[m], b0, b1);
#endif
    }
  }
  if (ends) {
    TF_UNROLL
    for (short m = 0; m < TL; m++) {
      const float xa0 = rows.a[m][0][k / TF_QF], xa1 = rows.a[m][1][k / TF_QF];
      TF_UNROLL
      for (short j = 0; j < 2; j++) {
        const thread frag<AM_ACC>& p = chain[m][j];
        const float4 p0 = float4(int4(p[0], p[1], p[2], p[3])), p1 = float4(int4(p[4], p[5], p[6], p[7]));
        acc[m][j] += frag<float>(xa0 * p0, xa1 * p1);
        chain[m][j] = frag<AM_ACC>(0);
      }
    }
  }
}

// A wide expert's step: the codes unshifted, each group's sums times its scale over the row's least (sb from 128:
// a value a tile row for each of the step's two groups) and x's scale.
template <int TM, int TL>
inline void am_step_wide(thread frag<float> (&acc)[TM][2], thread frag<AM_ACC> (&chain)[TM][2],
                         thread const AmRows<TM>& rows, int k, const threadgroup AM_T* tile,
                         const threadgroup float* sb, int tn, short2 home) {
  TF_UNROLL
  for (short q = 0; q < 4; q++) {
    frag<AM_T> b0, b1, a[TL];
    am_tile_frag(b0, tile, PAD, tn, 16 * q, home);
    am_tile_frag(b1, tile, PAD, tn + 16, 16 * q, home);
    TF_UNROLL
    for (short m = 0; m < TL; m++) {
      a[m] = am_frag(rows.x[m][0], rows.x[m][1], k + 16 * q, home);
    }
    TF_UNROLL
    for (short m = 0; m < TL; m++) {
      mma_16x32<false, true>(chain[m][0], chain[m][1], a[m], b0, b1);
    }
    if (q % 2 == 1) {
      const threadgroup float* cols = sb + 128 + (q / 2) * 64 + tn + home.x;
      const float4 sc[2] = {*(const threadgroup float4*)cols, *(const threadgroup float4*)(cols + 16)};
      TF_UNROLL
      for (short m = 0; m < TL; m++) {
        const float xa0 = rows.a[m][0][k / TF_QF], xa1 = rows.a[m][1][k / TF_QF];
        TF_UNROLL
        for (short j = 0; j < 2; j++) {
          const thread frag<AM_ACC>& p = chain[m][j];
          const float4 p0 = float4(int4(p[0], p[1], p[2], p[3])), p1 = float4(int4(p[4], p[5], p[6], p[7]));
          acc[m][j] += frag<float>(sc[j] * (xa0 * p0), sc[j] * (xa1 * p1));
          chain[m][j] = frag<AM_ACC>(0);
        }
      }
    }
  }
}

#endif

#if defined(TF_SYM)
// A step of the symmetric form: its four slices onto the running int32 sums; where the scales end (`ends`), the sums
// times x's scale and the weight row's (sb: a value a tile row).
template <int TM, int TL>
inline void am_step_sym(thread frag<float> (&acc)[TM][2], thread frag<AM_ACC> (&chain)[TM][2],
                        thread const AmRows<TM>& rows, int k, bool ends, const threadgroup AM_T* tile,
                        const threadgroup float* sb, int tn, short2 home) {
  TF_UNROLL
  for (short q = 0; q < 4; q++) {
    frag<AM_T> b0, b1, a[TL];
    am_tile_frag(b0, tile, PAD, tn, 16 * q, home);
    am_tile_frag(b1, tile, PAD, tn + 16, 16 * q, home);
    TF_UNROLL
    for (short m = 0; m < TL; m++) {
      a[m] = am_frag(rows.x[m][0], rows.x[m][1], k + 16 * q, home);
    }
    TF_UNROLL
    for (short m = 0; m < TL; m++) {
      mma_16x32<false, true>(chain[m][0], chain[m][1], a[m], b0, b1);
    }
  }
  if (ends) {
    const threadgroup float* cols = sb + tn + home.x;
    const float4 sc[2] = {*(const threadgroup float4*)cols, *(const threadgroup float4*)(cols + 16)};
    TF_UNROLL
    for (short m = 0; m < TL; m++) {
      const float xa0 = rows.a[m][0][k / TF_QF], xa1 = rows.a[m][1][k / TF_QF];
      TF_UNROLL
      for (short j = 0; j < 2; j++) {
        const thread frag<AM_ACC>& p = chain[m][j];
        const float4 p0 = float4(int4(p[0], p[1], p[2], p[3])), p1 = float4(int4(p[4], p[5], p[6], p[7]));
        acc[m][j] += frag<float>(sc[j] * (xa0 * p0), sc[j] * (xa1 * p1));
        chain[m][j] = frag<AM_ACC>(0);
      }
    }
  }
}
#endif

#if defined(TF_FOLD) || defined(TF_SYM)
// x as int8 (XQ [rows, k]) with a scale a TF_QF columns (XA [rows, k / TF_QF], max |x| / 127); no sums: no bias to take them.
[[kernel]] void tf_affine_row_sums(const device bfloat* X [[buffer(0)]], constant MmArgs& a [[buffer(5)]],
                                   device float* XS [[buffer(6)]], device int8_t* XQ [[buffer(7)]],
                                   device float* XA [[buffer(8)]], uint2 gid [[thread_position_in_grid]]) {
  const int b = int(gid.x), r = int(gid.y), blocks = a.k / TF_QF;
  if (b >= blocks || r >= a.rows) return;
  const device bfloat4* xv = (const device bfloat4*)(X + long(r) * (a.n > 0 ? a.n : a.k) + b * TF_QF);
  float4 top4 = float4(0.0f);
  for (int i = 0; i < TF_QF / 4; i++) top4 = max(top4, fabs(float4(xv[i])));
  const float top = max(max(top4.x, top4.y), max(top4.z, top4.w));
  const float inv = top > 0.0f ? 127.0f / top : 0.0f;
  device char4* qv = (device char4*)(XQ + long(r) * a.k + b * TF_QF);
  for (int i = 0; i < TF_QF / 4; i++) qv[i] = char4(clamp(rint(float4(xv[i]) * inv), -127.0f, 127.0f));
  XA[long(r) * blocks + b] = top / 127.0f;
}
#else
// The row sums, and x as int8 (XQ [rows, k]) with each scale (XA, max |x| / 127): x ~ a * q, q rounded to nearest.
[[kernel]] void tf_affine_row_sums(const device bfloat* X [[buffer(0)]], constant MmArgs& a [[buffer(5)]],
                                   device float* XS [[buffer(6)]], device int8_t* XQ [[buffer(7)]],
                                   device float* XA [[buffer(8)]], uint2 gid [[thread_position_in_grid]]) {
  const int g = int(gid.x), r = int(gid.y), groups = a.k / TF_GROUP;
  if (g >= groups || r >= a.rows) return;
  const device bfloat* x = X + long(r) * (a.n > 0 ? a.n : a.k) + g * TF_GROUP;
  const device bfloat4* xv = (const device bfloat4*)x;
  float sum = 0.0f;
  for (int i = 0; i < TF_GROUP / 4; i++) {
    const float4 v = float4(xv[i]);
    sum += v.x;
    sum += v.y;
    sum += v.z;
    sum += v.w;
  }
  XS[long(r) * groups + g] = sum;
  for (int h = 0; h < TF_GROUP / TF_QG; h++) {
    float top = 0.0f;
#if defined(AM_X_QW) // a check: x's scale over a wider block of columns (the same scale for each of its TF_QG parts)
    const int w0 = (g * TF_GROUP + TF_QG * h) / AM_X_QW * AM_X_QW - g * TF_GROUP;
    for (int i = w0; i < w0 + AM_X_QW && g * TF_GROUP + i < a.k; i++) top = max(top, fabs(float(x[i])));
#else
    float4 top4 = float4(0.0f);
    for (int i = (TF_QG / 4) * h; i < (TF_QG / 4) * (h + 1); i++) top4 = max(top4, fabs(float4(xv[i])));
    top = max(max(top4.x, top4.y), max(top4.z, top4.w));
#endif
    const float inv = top > 0.0f ? 127.0f / top : 0.0f;
    device char4* qv = (device char4*)(XQ + long(r) * a.k + g * TF_GROUP);
    for (int i = (TF_QG / 4) * h; i < (TF_QG / 4) * (h + 1); i++) qv[i] = char4(clamp(rint(float4(xv[i]) * inv), -127.0f, 127.0f));
    XA[(long(r) * groups + g) * (TF_GROUP / TF_QG) + h] = top / 127.0f;
  }
}
#endif
