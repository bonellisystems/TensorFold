// DeepSeek-V4.1-Flash's MoE, engram and image-tower kernels, compiled after v41_attend.metal.

// ---------------------------------------------------------------- MoE

struct RouteArgs {
  int experts;
  int topk;
  float scale;
};

// Routing a threadgroup a row: top-k of sqrt(softplus) + bias (lower id on ties, bias_vl on images), expert order.
// Double-buffered cross-SG reduction: 1 barrier/iter (3x fewer barriers) + 4-step SIMD reduce instead of serial t==0 scan.
[[kernel]] void ds_route(const device float* LOGITS [[buffer(0)]], const device float* BIAS [[buffer(1)]],
                         device uint* PICK [[buffer(2)]], device float* WEIGHT [[buffer(3)]],
                         constant RouteArgs& a [[buffer(4)]], const device int* IMG [[buffer(5)]],
                         const device float* BIAS_VL [[buffer(6)]], uint r [[threadgroup_position_in_grid]],
                         uint t [[thread_position_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
  threadgroup float best_v[2][16];
  threadgroup int best_i[2][16];
  threadgroup float best_s[2][16];
  const device float* z = LOGITS + size_t(r) * a.experts;
  float score = 0.0f, key = -INFINITY;
  if (int(t) < a.experts) {
    const float x = z[t];
    score = precise::sqrt(x > 20.0f ? x : precise::log(1.0f + precise::exp(x)));
    key = score + (IMG[r] ? BIAS_VL[t] : BIAS[t]);  // an image span's rows steer by their own bias
  }
  int s2[16];
  float w2[16];
  float sum = 0.0f;
  for (int k = 0; k < a.topk; k++) {
    const int cur = k & 1;
    float v = key;
    int id = int(t) < a.experts ? int(t) : 0x7fffffff;
    float sc = score;
    for (ushort o = 16; o > 0; o >>= 1) {
      const float ov = simd_shuffle_down(v, o);
      const int oi = simd_shuffle_down(id, o);
      const float os = simd_shuffle_down(sc, o);
      if (ov > v || (ov == v && oi < id)) {
        v = ov;
        id = oi;
        sc = os;
      }
    }
    if (lane == 0) {
      best_v[cur][sg] = v;
      best_i[cur][sg] = id;
      best_s[cur][sg] = sc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint g = lane & 15u;
    float bv = g < nsg ? best_v[cur][g] : -INFINITY;
    int bi = g < nsg ? best_i[cur][g] : 0x7fffffff;
    float bs = g < nsg ? best_s[cur][g] : 0.0f;
    for (ushort o = 8; o > 0; o >>= 1) {
      const float ov = simd_shuffle_xor(bv, o);
      const int oi = simd_shuffle_xor(bi, o);
      const float os = simd_shuffle_xor(bs, o);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
        bs = os;
      }
    }
    if (int(t) == bi) key = -INFINITY;
    if (t == 0) {
      s2[k] = bi;
      w2[k] = bs;
      sum += bs;
    }
  }
  if (t == 0) {
    for (int k = 0; k < a.topk; k++) w2[k] = w2[k] / (sum + 1e-20f) * a.scale;
    for (int i = 1; i < a.topk; i++)
      for (int j = i; j > 0 && s2[j - 1] > s2[j]; j--) {
        const int ts = s2[j];
        s2[j] = s2[j - 1];
        s2[j - 1] = ts;
        const float tw = w2[j];
        w2[j] = w2[j - 1];
        w2[j - 1] = tw;
      }
    for (int k = 0; k < a.topk; k++) {
      PICK[r * a.topk + k] = uint(s2[k]);
      WEIGHT[r * a.topk + k] = w2[k];
    }
  }
}

struct RerouteArgs {
  int experts;
  int topk;
  float scale;
  int keep;      // a row's own first picks, kept
  int among;     // its ranks the round's core may fill the others from (at most 24)
  int rows;
  int core_only; // 1: drop non-core picks at n >= core_mink (Sparks DSGB10_MOE_PRUNE_WIDE core_only)
  int core_mink; // minimum picks kept per row when core_only=1
};

// ds_route's ranking a threadgroup a row, carried to `among` ranks: each rank's expert and score, for ds_route_shared.
// Double-buffered cross-SG reduction: 1 barrier/iter (24 vs 72) + 4-step SIMD reduce, direct RANK/SCORE write by t==0.
[[kernel]] void ds_route_rank(const device float* LOGITS [[buffer(0)]], const device float* BIAS [[buffer(1)]],
                              device uint* RANK [[buffer(2)]], device float* SCORE [[buffer(3)]],
                              constant RerouteArgs& a [[buffer(4)]], const device int* IMG [[buffer(5)]],
                              const device float* BIAS_VL [[buffer(6)]], uint r [[threadgroup_position_in_grid]],
                              uint t [[thread_position_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
  threadgroup float best_v[2][16];
  threadgroup int best_i[2][16];
  threadgroup float best_s[2][16];
  const device float* z = LOGITS + size_t(r) * a.experts;
  float score = 0.0f, key = -INFINITY;
  if (int(t) < a.experts) {
    const float x = z[t];
    score = precise::sqrt(x > 20.0f ? x : precise::log(1.0f + precise::exp(x)));
    key = score + (IMG[r] ? BIAS_VL[t] : BIAS[t]);
  }
  for (int k = 0; k < a.among; k++) {
    const int cur = k & 1;
    float v = key;
    int id = int(t) < a.experts ? int(t) : 0x7fffffff;
    float sc = score;
    for (ushort o = 16; o > 0; o >>= 1) {
      const float ov = simd_shuffle_down(v, o);
      const int oi = simd_shuffle_down(id, o);
      const float os = simd_shuffle_down(sc, o);
      if (ov > v || (ov == v && oi < id)) {
        v = ov;
        id = oi;
        sc = os;
      }
    }
    if (lane == 0) {
      best_v[cur][sg] = v;
      best_i[cur][sg] = id;
      best_s[cur][sg] = sc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint g = lane & 15u;
    float bv = g < nsg ? best_v[cur][g] : -INFINITY;
    int bi = g < nsg ? best_i[cur][g] : 0x7fffffff;
    float bs = g < nsg ? best_s[cur][g] : 0.0f;
    for (ushort o = 8; o > 0; o >>= 1) {
      const float ov = simd_shuffle_xor(bv, o);
      const int oi = simd_shuffle_xor(bi, o);
      const float os = simd_shuffle_xor(bs, o);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
        bs = os;
      }
    }
    if (int(t) == bi) key = -INFINITY;
    if (t == 0) {
      RANK[r * 24 + k] = uint(bi);
      SCORE[r * 24 + k] = bs;
    }
  }
}

// Lossy (TF_DS_REROUTE, a shared round's rows only): a row keeps its first `keep` experts; its other picks prefer the
// experts some row of the round keeps (the round's core), in the row's own rank order among its first `among`; picks
// the core does not fill are the row's next by rank (or dropped past `core_mink` when `core_only != 0`).
// One threadgroup of 256 threads builds the core bitmap once in threadgroup memory (O(rows), bit-exact to per-thread scan).
[[kernel]] void ds_route_shared(const device uint* RANK [[buffer(0)]], const device float* SCORE [[buffer(1)]],
                                device uint* PICK [[buffer(2)]], device float* WEIGHT [[buffer(3)]],
                                constant RerouteArgs& a [[buffer(4)]], uint t [[thread_position_in_threadgroup]]) {
  threadgroup atomic_uint core_a[32];
  if (t < 32u) atomic_store_explicit(&core_a[t], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int total_keep = a.rows * a.keep;
  for (int i = int(t); i < total_keep; i += 256) {
    const int q = i / a.keep;
    const int k = i % a.keep;
    const uint e = RANK[q * 24 + k];
    atomic_fetch_or_explicit(&core_a[(e >> 5) & 31u], 1u << (e & 31u), memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint core[32];
  for (int i = 0; i < 32; i++) core[i] = atomic_load_explicit(&core_a[i], memory_order_relaxed);
  const int fill_to = a.core_only ? min(a.topk, max(a.keep, a.core_mink)) : a.topk;
  for (int r = int(t); r < a.rows; r += 256) {
    int s2[16];
    float w2[16];
    int n = 0;
    uint used = 0u;
    for (int k = 0; k < a.keep; k++) {
      s2[n] = int(RANK[r * 24 + k]);
      w2[n] = SCORE[r * 24 + k];
      n++;
      used |= 1u << uint(k);
    }
    for (int k = a.keep; k < a.among && n < a.topk; k++) {
      const uint e = RANK[r * 24 + k];
      if ((core[(e >> 5) & 31u] >> (e & 31u)) & 1u) {
        s2[n] = int(e);
        w2[n] = SCORE[r * 24 + k];
        n++;
        used |= 1u << uint(k);
      }
    }
    for (int k = a.keep; k < a.among && n < fill_to; k++)
      if (!((used >> uint(k)) & 1u)) {
        s2[n] = int(RANK[r * 24 + k]);
        w2[n] = SCORE[r * 24 + k];
        n++;
      }
    float sum = 0.0f;
    for (int k = 0; k < n; k++) sum += w2[k];
    for (int k = 0; k < n; k++) w2[k] = w2[k] / (sum + 1e-20f) * a.scale;
    for (int i = 1; i < n; i++)
      for (int j = i; j > 0 && s2[j - 1] > s2[j]; j--) {
        const int ts = s2[j];
        s2[j] = s2[j - 1];
        s2[j - 1] = ts;
        const float tw = w2[j];
        w2[j] = w2[j - 1];
        w2[j - 1] = tw;
      }
    for (int k = 0; k < n; k++) {
      PICK[r * a.topk + k] = uint(s2[k]);
      WEIGHT[r * a.topk + k] = w2[k];
    }
    for (int k = n; k < a.topk; k++) {
      PICK[r * a.topk + k] = 0xFFFFFFFFu;
      WEIGHT[r * a.topk + k] = 0.0f;
    }
  }
}

struct PruneArgs {
  int rows;
  int topk;
  int experts;
  int mink;
  int sing_mink;
  int row0;       // 1: also prune row 0; 0: keep row 0 untouched when rows > 1
  float tau;      // drop any expert ranked >= mink with weight < tau * sum_all
  float sing_tau; // drop singleton expert (count == 1 across window) ranked >= sing_mink with weight < sing_tau * sum_all
  float scale;
};

// Lossy opt-in (TF_DS_MOE_PRUNE / TF_DS_MOE_PRUNE_WIDE): singleton-aware MoE tail pruning (ported from 4x DGX Spark).
// One threadgroup of 256 threads: counts expert frequency across all rows*topk slots, then prunes low-weight / singleton
// tail picks per row (marking dropped PICK[slot] = 0xFFFFFFFFu, WEIGHT[slot] = 0) and renormalizes kept weights.
[[kernel]] void ds_route_prune(device uint* PICK [[buffer(0)]], device float* WEIGHT [[buffer(1)]],
                               constant PruneArgs& a [[buffer(2)]], uint t [[thread_position_in_threadgroup]]) {
  threadgroup atomic_int cnt[1024];
  const int E = min(a.experts, 1024);
  for (int e = int(t); e < E; e += 256) atomic_store_explicit(&cnt[e], 0, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int slots = a.rows * a.topk;
  for (int i = int(t); i < slots; i += 256) {
    const uint e = PICK[i];
    if (e < uint(E)) atomic_fetch_add_explicit(&cnt[e], 1, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int r = int(t); r < a.rows; r += 256) {
    if (r == 0 && a.row0 == 0 && a.rows > 1) continue;
    int ord[16];
    float ws[16];
    float sum_all = 0.0f;
    for (int k = 0; k < a.topk; k++) {
      ord[k] = k;
      ws[k] = WEIGHT[r * a.topk + k];
      sum_all += ws[k];
    }
    if (sum_all <= 0.0f) continue;
    // Sort slot indices by descending weight to assign rank 0..topk-1
    for (int i = 1; i < a.topk; i++) {
      const int oi = ord[i];
      const float wi = ws[oi];
      int j = i;
      while (j > 0 && ws[ord[j - 1]] < wi) {
        ord[j] = ord[j - 1];
        j--;
      }
      ord[j] = oi;
    }
    float kept_sum = 0.0f;
    bool drop[16];
    for (int k = 0; k < a.topk; k++) drop[k] = false;
    for (int rank = 0; rank < a.topk; rank++) {
      const int k = ord[rank];
      const uint e = PICK[r * a.topk + k];
      const int c = e < uint(E) ? atomic_load_explicit(&cnt[e], memory_order_relaxed) : 0;
      const bool is_sing = (c <= 1);
      bool d = false;
      if (rank >= a.mink && ws[k] < a.tau * sum_all) d = true;
      if (is_sing && a.rows > 1 && rank >= a.sing_mink && ws[k] < a.sing_tau * sum_all) d = true;
      if (d) {
        drop[k] = true;
      } else {
        kept_sum += ws[k];
      }
    }
    if (kept_sum <= 0.0f) continue;
    const float renorm = a.scale / kept_sum;
    for (int k = 0; k < a.topk; k++) {
      if (drop[k]) {
        PICK[r * a.topk + k] = 0xFFFFFFFFu;
        WEIGHT[r * a.topk + k] = 0.0f;
      } else {
        WEIGHT[r * a.topk + k] = ws[k] * renorm;
      }
    }
  }
}

// Zeroes s.experts[slot] for pruned slots (PICK[slot] >= experts) so grouped/gather wide rounds leave clean zeros.
[[kernel]] void ds_zero_skipped(const device uint* PICK [[buffer(0)]], device bfloat* Y [[buffer(1)]],
                                constant int2& exp_d [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
  const uint e = PICK[g.y];
  if (e < uint(exp_d.x)) return;
  const int col = int(g.x) * 4;
  if (col >= exp_d.y) return;
  *(device bfloat4*)(Y + size_t(g.y) * exp_d.y + col) = bfloat4(0);
}

struct GluArgs {
  int width;    // the intermediate width
  int weighted; // multiply by WEIGHT[slot] (routed experts) or not (the shared expert)
  float limit;
};

// silu(min(gate, limit)) * clamp(up, +-limit) [* weight], bf16 out.
[[kernel]] void ds_swiglu(const device bfloat* G [[buffer(0)]], const device bfloat* U [[buffer(1)]],
                          const device float* WEIGHT [[buffer(2)]], device bfloat* OUT [[buffer(3)]],
                          constant GluArgs& a [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
  const size_t i = size_t(g.y) * a.width + g.x;
  const float gate = min(float(G[i]), a.limit);
  const float up = clamp(float(U[i]), -a.limit, a.limit);
  float v = gate / (1.0f + precise::exp(-gate)) * up;
  if (a.weighted) v = WEIGHT[g.y] * v;
  OUT[i] = bfloat(v);
}

struct SortArgs {
  int slots;
  int experts;
  // the tiles the two gathers that follow take (ds_sort_scan counts them for their dispatches): an expert of more
  // than `few` slots has a tile every bm_a (the gate and up) or bm_b (w2) of them, over cols_a or cols_b columns
  int few;
  int bm_a;
  int cols_a;
  int bm_b;
  int cols_b;
};

// A chunk's routed slots sorted by expert (stable) for core/affine_mm's gathers, SORT_BLOCK slots a threadgroup.
constant int SORT_BLOCK = 256;

// Each block's count of each expert's slots.

// A window's routed slots grouped by expert, one thread, for core/row_projection.metal's listed kernels: units of
// 1, 2 and 3-4 slots that share an expert. UNITS: six indirect dispatch triples (the three classes' unit counts for a
// matrix of nx1 threadgroups across, then nx2), then from word 32 the classes' lists (core/row_projection.zig).
struct GroupArgs { int slots; int experts; int nx1; int nx2; int single; int most; };  // most > 0: only experts of at most that many slots
// One threadgroup of 1024 threads: thread t counts and places slots t, t + 1024, ...; thread 0 sums the experts' units.
[[kernel]] void ds_group_units(const device uint* PICK [[buffer(0)]], device uint* UNITS [[buffer(1)]],
                               constant GroupArgs& a [[buffer(2)]], uint t [[thread_position_in_threadgroup]]) {
  threadgroup atomic_int cnt[1024];
  threadgroup atomic_int seen[1024];
  threadgroup ushort ua[1024], ub[1024], uc[1024];
  const int E = min(a.experts, 1024);
  atomic_store_explicit(&cnt[t], 0, memory_order_relaxed);
  atomic_store_explicit(&seen[t], 0, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (a.single == 1) {  // a check: every slot its own unit (no shared reads), to time the listed kernels' own cost
    if (t == 0)
      for (int m = 0; m < 2; m++)
        for (int k = 0; k < 3; k++) {
          UNITS[(m * 3 + k) * 3] = uint(m == 0 ? a.nx1 : a.nx2);
          UNITS[(m * 3 + k) * 3 + 1] = k == 0 ? uint(a.slots) : 0u;
          UNITS[(m * 3 + k) * 3 + 2] = 1u;
        }
    for (int i = int(t); i < a.slots; i += 1024) {
      UNITS[32 + 2 * i] = uint(min(int(PICK[i]), E - 1));
      UNITS[32 + 2 * i + 1] = uint(i);
    }
    return;
  }
  for (int i = int(t); i < a.slots; i += 1024) {
    const uint pe = PICK[i];
    if (pe < uint(E)) atomic_fetch_add_explicit(&cnt[pe], 1, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0) {
    int na = 0, nb = 0, nc = 0;
    for (int e = 0; e < E; e++) {
      const int c = atomic_load_explicit(&cnt[e], memory_order_relaxed), r = c % 4;
      ua[e] = ushort(na); ub[e] = ushort(nb); uc[e] = ushort(nc);
      if (a.most > 0 && c > a.most) continue;
      if (a.single == 2) {  // pairs and singles only
        nb += c / 2;
        na += c % 2;
        continue;
      }
      nc += c / 4 + (r == 3 ? 1 : 0);
      nb += r == 2 ? 1 : 0;
      na += r == 1 ? 1 : 0;
    }
    const int counts[3] = {na, nb, nc};
    for (int m = 0; m < 2; m++)
      for (int k = 0; k < 3; k++) {
        UNITS[(m * 3 + k) * 3] = uint(m == 0 ? a.nx1 : a.nx2);
        UNITS[(m * 3 + k) * 3 + 1] = uint(counts[k]);
        UNITS[(m * 3 + k) * 3 + 2] = 1u;
      }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device uint* la = UNITS + 32;
  device uint* lb = la + 2 * a.slots;
  device uint* lc = lb + 3 * (a.slots / 2 + 1);
  for (int i = int(t); i < a.slots; i += 1024) {
    const uint pe = PICK[i];
    if (pe >= uint(E)) continue;
    const int e = int(pe);
    const int c = atomic_load_explicit(&cnt[e], memory_order_relaxed), full = c / 4, r = c % 4;
    const int k = atomic_fetch_add_explicit(&seen[e], 1, memory_order_relaxed);
    if (a.most > 0 && c > a.most) continue;
    if (a.single == 2) {
      if (k < (c / 2) * 2) {
        device uint* un = lb + size_t(int(ub[e]) + k / 2) * 3;
        un[0] = uint(e);
        un[1 + k % 2] = uint(i);
      } else {
        device uint* un = la + size_t(ua[e]) * 2;
        un[0] = uint(e);
        un[1] = uint(i);
      }
      continue;
    }
    if (k < full * 4 || r == 3) {
      device uint* un = lc + size_t(int(uc[e]) + k / 4) * 6;
      un[0] = uint(e);
      un[1] = k < full * 4 ? 4u : 3u;
      un[2 + k % 4] = uint(i);
    } else if (r == 2) {
      device uint* un = lb + size_t(ub[e]) * 3;
      un[0] = uint(e);
      un[1 + (k - full * 4)] = uint(i);
    } else {
      device uint* un = la + size_t(ua[e]) * 2;
      un[0] = uint(e);
      un[1] = uint(i);
    }
  }
}

[[kernel]] void ds_sort_count(const device uint* PICK [[buffer(0)]], device int* COUNTS [[buffer(1)]],
                              constant SortArgs& a [[buffer(2)]], uint t [[thread_position_in_threadgroup]],
                              uint b [[threadgroup_position_in_grid]]) {
  threadgroup atomic_int n[1024];
  for (int e = int(t); e < a.experts; e += SORT_BLOCK) atomic_store_explicit(&n[e], 0, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int i = int(b) * SORT_BLOCK + int(t);
  if (i < a.slots) {
    const uint pe = PICK[i];
    if (pe < uint(a.experts)) atomic_fetch_add_explicit(&n[pe], 1, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int e = int(t); e < a.experts; e += SORT_BLOCK)
    COUNTS[size_t(b) * a.experts + e] = atomic_load_explicit(&n[e], memory_order_relaxed);
}

// One threadgroup, a thread an expert: COUNTS becomes each block's first place for it, OFFS each expert's first;
// TILES the tile counts of the gathers over them (two indirect dispatches' arguments).
[[kernel]] void ds_sort_scan(device int* COUNTS [[buffer(0)]], device int* OFFS [[buffer(1)]],
                             constant SortArgs& a [[buffer(2)]], device uint* TILES [[buffer(3)]],
                             uint t [[thread_position_in_threadgroup]]) {
  threadgroup int base[1024];
  const int blocks = (a.slots + SORT_BLOCK - 1) / SORT_BLOCK;
  const bool mine = int(t) < a.experts;
  int total = 0;
  if (mine)
    for (int b = 0; b < blocks; b++) total += COUNTS[size_t(b) * a.experts + t];
  base[t] = total;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0) {
    int at = 0, ta = 0, tb = 0;
    for (int e = 0; e < a.experts; e++) {
      const int n = base[e];
      base[e] = at;
      at += n;
      if (n > a.few && a.bm_a > 0) {
        ta += (n + a.bm_a - 1) / a.bm_a;
        tb += (n + a.bm_b - 1) / a.bm_b;
      }
    }
    OFFS[a.experts] = at;
    // the gathers' threadgroup counts, as their indirect dispatches read them
    TILES[0] = uint(a.cols_a);
    TILES[1] = uint(max(ta, 1)); // none: one tile row that finds no tile
    TILES[2] = 1u;
    TILES[3] = uint(a.cols_b);
    TILES[4] = uint(max(tb, 1));
    TILES[5] = 1u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!mine) return;
  int at = base[t];
  OFFS[t] = at;
  for (int b = 0; b < blocks; b++) {
    const int n = COUNTS[size_t(b) * a.experts + t];
    COUNTS[size_t(b) * a.experts + t] = at;
    at += n;
  }
}

// Each slot's place: its block's first for its expert plus its rank among the block's earlier slots of that expert.
[[kernel]] void ds_sort_place(const device uint* PICK [[buffer(0)]], const device float* WEIGHT [[buffer(1)]],
                              const device int* COUNTS [[buffer(2)]], device int* ORDER [[buffer(3)]],
                              device float* WS [[buffer(4)]], constant SortArgs& a [[buffer(5)]],
                              uint t [[thread_position_in_threadgroup]], uint b [[threadgroup_position_in_grid]]) {
  threadgroup uint picks[SORT_BLOCK];
  const int i = int(b) * SORT_BLOCK + int(t);
  const uint pe = i < a.slots ? PICK[i] : 0xffffffffu;
  const uint e = pe < uint(a.experts) ? pe : 0xffffffffu;
  picks[t] = e;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (i >= a.slots || e >= uint(a.experts)) return;
  int rank = 0;
  for (uint k = 0; k < t; k++) rank += picks[k] == e;
  const int at = COUNTS[size_t(b) * a.experts + e] + rank;
  ORDER[at] = i;
  WS[at] = WEIGHT[i];
}

// The mean of a row's four streams (bf16) into Y at column `col` of `ld`-wide rows: a DSpark target layer's input.
[[kernel]] void ds_stream_mean(const device bfloat* X [[buffer(0)]], device bfloat* Y [[buffer(1)]],
                               constant int2& col_ld [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
  const device bfloat* x = X + size_t(g.y) * F;
  const float v = (float(x[g.x]) + float(x[D + g.x]) + float(x[2 * D + g.x]) + float(x[3 * D + g.x])) / 4.0f;
  Y[size_t(g.y) * col_ld.y + col_ld.x + g.x] = bfloat(v);
}

struct MarkovArgs {
  int vocab;
  int rank;
  int step;   // which draft row's logits, and IDS[step] the token whose Markov embedding biases them
};

// A draft step's logits plus the Markov bias (embed[tok] . head[v]); each threadgroup's best (value, id) to PART and
// its sum of exp(value - best) to SUMS (the pick's softmax denominator).
[[kernel]] void ds_markov(const device bfloat* LOGITS [[buffer(0)]], const device bfloat* EMB [[buffer(1)]],
                          const device bfloat* HEAD [[buffer(2)]], const device uint* IDS [[buffer(3)]],
                          device float2* PART [[buffer(4)]], constant MarkovArgs& a [[buffer(5)]],
                          device float* SUMS [[buffer(6)]],
                          uint tg [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float e[256];
  threadgroup float bv[8];
  threadgroup int bi[8];
  threadgroup float bs[8];
  const uint tok = IDS[a.step];
  for (int j = int(t); j < a.rank; j += 256) e[j] = float(EMB[size_t(tok) * a.rank + j]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int v = int(tg) * 256 + int(t);
  float val = -INFINITY;
  int id = 0x7fffffff;
  if (v < a.vocab) {
    const device bfloat* h = HEAD + size_t(v) * a.rank;
    float bias = 0.0f;
    for (int j = 0; j < a.rank; j++) bias += e[j] * float(h[j]);
    val = float(LOGITS[size_t(a.step) * a.vocab + v]) + bias;
    id = v;
  }
  const float mine = val;
  for (ushort o = 16; o > 0; o >>= 1) {
    const float ov = simd_shuffle_down(val, o);
    const int oi = simd_shuffle_down(id, o);
    if (ov > val || (ov == val && oi < id)) {
      val = ov;
      id = oi;
    }
  }
  if (lane == 0) {
    bv[sg] = val;
    bi[sg] = id;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float m = bv[0];
  int mi = bi[0];
  for (int k = 1; k < 8; k++)
    if (bv[k] > m || (bv[k] == m && bi[k] < mi)) {
      m = bv[k];
      mi = bi[k];
    }
  const float part = simd_sum(v < a.vocab ? exp(mine - m) : 0.0f);
  if (lane == 0) bs[sg] = part;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0) {
    float sum = 0.0f;
    for (int k = 0; k < 8; k++) sum += bs[k];
    PART[tg] = float2(m, as_type<float>(mi));
    SUMS[tg] = sum;
  }
}

// Phase two (one simdgroup): the step's token, the best of the threadgroups' bests (the lowest id among equals),
// into IDS[step + 1], and its softmax probability into PROBS[step].
[[kernel]] void ds_markov_pick(const device float2* PART [[buffer(0)]], device uint* IDS [[buffer(1)]],
                               constant int2& n_step [[buffer(2)]], const device float* SUMS [[buffer(3)]],
                               device float* PROBS [[buffer(4)]], uint t [[thread_position_in_grid]]) {
  float m = -INFINITY;
  int mi = 0x7fffffff;
  for (int k = int(t); k < n_step.x; k += 32) {
    const float v = PART[k].x;
    const int i = as_type<int>(PART[k].y);
    if (v > m || (v == m && i < mi)) {
      m = v;
      mi = i;
    }
  }
  const float best = simd_max(m);
  const int id = simd_min(m == best ? mi : 0x7fffffff);
  float z = 0.0f;
  for (int k = int(t); k < n_step.x; k += 32) z += SUMS[k] * exp(PART[k].x - best);
  z = simd_sum(z);
  if (t == 0) {
    IDS[n_step.y + 1] = uint(id);
    PROBS[n_step.y] = 1.0f / z;
  }
}

struct MarkovBatchArgs {
  int vocab;
  int rank;
  int step;
  int streams;
  int n_rows;
  int groups;
};

// Wide single-read ds_markov: up to S_BLK=16 streams share one bfloat4 scan of HEAD[vocab, 256] (16x less DRAM traffic, 100% bit-exact FP32 sum order).
constant constexpr int MARKOV_S_BLK = 16;

[[kernel]] void ds_markov_batch(const device bfloat* LOGITS [[buffer(0)]], const device bfloat* EMB [[buffer(1)]],
                                const device bfloat* HEAD [[buffer(2)]], const device uint* IDS [[buffer(3)]],
                                device float2* PART [[buffer(4)]], constant MarkovBatchArgs& a [[buffer(5)]],
                                device float* SUMS [[buffer(6)]],
                                uint2 tg [[threadgroup_position_in_grid]], uint2 tpos [[thread_position_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint t = tpos.x;
  const int s0 = int(tg.y) * MARKOV_S_BLK;
  const int ns = min(MARKOV_S_BLK, a.streams - s0);
  threadgroup bfloat eb[MARKOV_S_BLK][256];
  threadgroup float bv[8];
  threadgroup int bi[8];
  threadgroup float bs[8];
  for (int u = 0; u < MARKOV_S_BLK; u++) {
    const int si = s0 + (u < ns ? u : 0);
    const uint tok = IDS[size_t(si) * (a.n_rows + 1) + a.step];
    for (int j = int(t); j < a.rank; j += 256) eb[u][j] = EMB[size_t(tok) * a.rank + j];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int v = int(tg.x) * 256 + int(t);
  float bias[MARKOV_S_BLK];
  for (int u = 0; u < MARKOV_S_BLK; u++) bias[u] = 0.0f;
  if (v < a.vocab) {
    const device bfloat4* h4 = (const device bfloat4*)(HEAD + size_t(v) * a.rank);
    for (int j = 0; j < a.rank; j += 4) {
      const bfloat4 hv = h4[j / 4];
      const float hx = float(hv.x), hy = float(hv.y), hz = float(hv.z), hw = float(hv.w);
      for (int u = 0; u < MARKOV_S_BLK; u++) {
        const threadgroup bfloat4* e4 = (const threadgroup bfloat4*)(eb[u]);
        const bfloat4 ev = e4[j / 4];
        bias[u] += float(ev.x) * hx;
        bias[u] += float(ev.y) * hy;
        bias[u] += float(ev.z) * hz;
        bias[u] += float(ev.w) * hw;
      }
    }
  }
  for (int u = 0; u < ns; u++) {
    const int si = s0 + u;
    float val = -INFINITY;
    int id = 0x7fffffff;
    if (v < a.vocab) {
      val = float(LOGITS[size_t(si * a.n_rows + a.step) * a.vocab + v]) + bias[u];
      id = v;
    }
    const float mine = val;
    for (ushort o = 16; o > 0; o >>= 1) {
      const float ov = simd_shuffle_down(val, o);
      const int oi = simd_shuffle_down(id, o);
      if (ov > val || (ov == val && oi < id)) {
        val = ov;
        id = oi;
      }
    }
    if (lane == 0) {
      bv[sg] = val;
      bi[sg] = id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m = bv[0];
    int mi = bi[0];
    for (int k = 1; k < 8; k++)
      if (bv[k] > m || (bv[k] == m && bi[k] < mi)) {
        m = bv[k];
        mi = bi[k];
      }
    const float part = simd_sum(v < a.vocab ? exp(mine - m) : 0.0f);
    if (lane == 0) bs[sg] = part;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
      float sum = 0.0f;
      for (int k = 0; k < 8; k++) sum += bs[k];
      PART[size_t(si) * a.groups + tg.x] = float2(m, as_type<float>(mi));
      SUMS[size_t(si) * a.groups + tg.x] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Batched ds_markov_pick across all streams in one dispatch (tg.y = stream index).
[[kernel]] void ds_markov_pick_batch(const device float2* PART [[buffer(0)]], device uint* IDS [[buffer(1)]],
                                     constant MarkovBatchArgs& a [[buffer(2)]], const device float* SUMS [[buffer(3)]],
                                     device float* PROBS [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                                     uint t [[thread_index_in_simdgroup]]) {
  const int si = int(tg.y);
  const device float2* part = PART + size_t(si) * a.groups;
  const device float* sums = SUMS + size_t(si) * a.groups;
  float m = -INFINITY;
  int mi = 0x7fffffff;
  for (int k = int(t); k < a.groups; k += 32) {
    const float v = part[k].x;
    const int i = as_type<int>(part[k].y);
    if (v > m || (v == m && i < mi)) {
      m = v;
      mi = i;
    }
  }
  const float best = simd_max(m);
  const int id = simd_min(m == best ? mi : 0x7fffffff);
  float z = 0.0f;
  for (int k = int(t); k < a.groups; k += 32) z += sums[k] * exp(part[k].x - best);
  z = simd_sum(z);
  if (t == 0) {
    IDS[size_t(si) * (a.n_rows + 1) + a.step + 1] = uint(id);
    PROBS[size_t(si) * 8 + a.step] = 1.0f / z;
  }
}

// ---------------------------------------------------------------- engram

struct EngramArgs {
  float eps;
};

// A threadgroup (256) a (row, copy): gate = sigmoid(signed sqrt(normalized <h, w * key>)), h += gate * value.
[[kernel]] void ds_engram(device bfloat* X [[buffer(0)]], const device bfloat* KV [[buffer(1)]],
                          const device bfloat* QW [[buffer(2)]], const device bfloat* KW [[buffer(3)]],
                          constant EngramArgs& a [[buffer(4)]], const device int* IMG [[buffer(5)]],
                          uint2 tg [[threadgroup_position_in_grid]],
                          uint2 tpos [[thread_position_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint t = tpos.x;
  const int c = int(tg.x), r = int(tg.y);
  if (IMG[r]) return;  // an image span's rows take no lookup (the reference shuts their gate)
  threadgroup float red[3][8];
  threadgroup float gate_s;
  device bfloat* x = X + (size_t(r) * S + c) * D;
  const device bfloat* key = KV + size_t(r) * (S + 1) * D + size_t(c) * D;
  const device bfloat* val = KV + size_t(r) * (S + 1) * D + size_t(S) * D;
  float hh = 0.0f, kk = 0.0f, hk = 0.0f;
  for (int d = int(t); d < D; d += 256) {
    const float h = float(x[d]), k = float(key[d]);
    const float w = float(QW[c * D + d]) * float(KW[c * D + d]);
    hh += h * h;
    kk += k * k;
    hk += h * w * k;
  }
  hh = simd_sum(hh);
  kk = simd_sum(kk);
  hk = simd_sum(hk);
  if (lane == 0) {
    red[0][sg] = hh;
    red[1][sg] = kk;
    red[2][sg] = hk;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0) {
    float s0 = 0, s1 = 0, s2 = 0;
    for (int i = 0; i < 8; i++) {
      s0 += red[0][i];
      s1 += red[1][i];
      s2 += red[2][i];
    }
    const float rstd = precise::rsqrt(s0 / float(D) + a.eps) * precise::rsqrt(s1 / float(D) + a.eps);
    const float dot = s2 * rstd * precise::rsqrt(float(D));
    const float sq = precise::sqrt(max(fabs(dot), 1e-6f));
    gate_s = 1.0f / (1.0f + precise::exp(-copysign(sq, dot)));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int d = int(t); d < D; d += 256) x[d] = bfloat(float(x[d]) + gate_s * float(val[d]));
}

// ---------------------------------------------------------------- the vision tower (vision.py) and aligner

constant constexpr int VD = 1024;  // the tower's width
constant constexpr int VH = 16;    // its heads
constant constexpr int VHD = 64;   // a head's width

struct LinArgs {
  int rows;
  int n;
  int k;
};

// y[r, j] = bf16(sum_k x[r, k] W[j, k] + b[j]), any k (the 588-wide patch embedding): a column a simdgroup.
[[kernel]] void ds_linear_bias(const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]],
                               const device bfloat* B [[buffer(2)]], device bfloat* Y [[buffer(3)]],
                               constant LinArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  const int j = int(tg.x) * 8 + int(sg);
  if (j >= a.n) return;
  const int r0 = int(tg.y) * 8, nr = min(8, a.rows - r0);
  const device bfloat* w = W + size_t(j) * a.k;
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int kk = int(lane); kk < a.k; kk += 32) {
    const float wv = float(w[kk]);
    for (int i = 0; i < nr; i++) acc[i] += float(X[size_t(r0 + i) * a.k + kk]) * wv;
  }
  for (int i = 0; i < nr; i++) {
    const float s = simd_sum(acc[i]);
    if (lane == 0) Y[size_t(r0 + i) * a.n + j] = bfloat(s + float(B[j]));
  }
}

// erf (Metal has none): Numerical Recipes' erfc, fractional error under 1.2e-7, far inside a bf16 step.
inline float ds_erf(float x) {
  const float z = fabs(x);
  const float t = 1.0f / (1.0f + 0.5f * z);
  const float r = t * precise::exp(-z * z - 1.26551223f +
                                   t * (1.00002368f + t * (0.37409196f + t * (0.09678418f + t * (-0.18628806f +
                                   t * (0.27886807f + t * (-1.13520398f + t * (1.48851587f + t * (-0.82215223f + t * 0.17087277f)))))))));
  return x >= 0.0f ? 1.0f - r : r - 1.0f;
}

// y = bf16(y + b) by column, and with `gelu` then GELU (erf form) on the sum: a Linear's bias, the aligner's w1.
[[kernel]] void ds_bias(device bfloat* Y [[buffer(0)]], const device bfloat* B [[buffer(1)]],
                        constant int2& n_gelu [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
  const size_t i = size_t(g.y) * n_gelu.x + g.x;
  float v = float(bfloat(float(Y[i]) + float(B[g.x])));
  if (n_gelu.y) v = 0.5f * v * (1.0f + ds_erf(v * 0.70710678118654752f));
  Y[i] = bfloat(v);
}

// x = bf16(x + y): a residual branch.
[[kernel]] void ds_add(device bfloat* X [[buffer(0)]], const device bfloat* Y [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  X[i] = bfloat(float(X[i]) + float(Y[i]));
}

// The tower's 2D RoPE on qkv's q and k: a patch's row then column frequencies, half a head against the other.
[[kernel]] void ds_vit_rope(device bfloat* QKV [[buffer(0)]], const device float* FREQ [[buffer(1)]],
                            constant int& n_w [[buffer(2)]], uint3 g [[thread_position_in_grid]]) {
  const int i = int(g.x), h = int(g.y), r = int(g.z);  // i < 32, h < 32 (q's 16 heads, then k's)
  const int f = i < 16 ? (r / n_w) : (r % n_w);
  const float ang = float(f) * FREQ[i % 16];
  const float cs = precise::cos(ang), sn = precise::sin(ang);
  device bfloat* x = QKV + size_t(r) * 3 * VD + size_t(h) * VHD;
  const float x1 = float(x[i]), x2 = float(x[i + 32]);
  x[i] = bfloat(x1 * cs - x2 * sn);
  x[i + 32] = bfloat(x2 * cs + x1 * sn);
}

// The tower's bidirectional attention: a simdgroup a (patch, head), 32 keys a step, online fp32 softmax.
[[kernel]] void ds_vit_attend(const device bfloat* QKV [[buffer(0)]], device bfloat* O [[buffer(1)]],
                              constant int& n [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float qs[8][VHD];
  const int h = int(tg.x), r = int(tg.y) * 8 + int(sg);
  const bool live = r < n;
  const int rr = live ? r : n - 1;
  const device bfloat* q = QKV + size_t(rr) * 3 * VD + h * VHD;
  qs[sg][lane] = float(q[lane]);
  qs[sg][lane + 32] = float(q[lane + 32]);
  simdgroup_barrier(mem_flags::mem_threadgroup);
  const float scale = 0.125f;  // 1 / sqrt(64)
  float m = -INFINITY, l = 0.0f, o0 = 0.0f, o1 = 0.0f;
  for (int k0 = 0; k0 < n; k0 += 32) {
    const int key = k0 + int(lane);
    float s = -INFINITY;
    if (key < n) {
      const device bfloat* kr = QKV + size_t(key) * 3 * VD + VD + h * VHD;
      float d = 0.0f;
      for (int i = 0; i < VHD; i++) d += qs[sg][i] * float(kr[i]);
      s = d * scale;
    }
    const float bm = simd_max(s);
    const float mn = max(m, bm);
    const float corr = precise::exp(m - mn);
    const float p = key < n ? precise::exp(s - mn) : 0.0f;
    l = l * corr + simd_sum(p);
    o0 *= corr;
    o1 *= corr;
    const int kn = min(32, n - k0);
    for (int j = 0; j < kn; j++) {
      const float pj = simd_shuffle(p, ushort(j));
      const device bfloat* v = QKV + size_t(k0 + j) * 3 * VD + 2 * VD + h * VHD;
      o0 += pj * float(v[lane]);
      o1 += pj * float(v[lane + 32]);
    }
    m = mn;
  }
  if (live) {
    O[size_t(r) * VD + h * VHD + lane] = bfloat(o0 / l);
    O[size_t(r) * VD + h * VHD + lane + 32] = bfloat(o1 / l);
  }
}

// The tower's MLP gate: [rows, 2 x 2816] -> bf16(bf16(silu(gate)) * up) [rows, 2816].
[[kernel]] void ds_vit_glu(const device bfloat* H [[buffer(0)]], device bfloat* Y [[buffer(1)]],
                           constant int& inter [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
  const device bfloat* h = H + size_t(g.y) * 2 * inter;
  const float gt = float(h[g.x]);
  const float sl = float(bfloat(gt / (1.0f + precise::exp(-gt))));
  Y[size_t(g.y) * inter + g.x] = bfloat(sl * float(h[inter + g.x]));
}

struct UnfoldArgs {
  int n_h;
  int n_w;
  int out_w;  // ceil(n_w / 3)
};

// The aligner's zero-padded 3x3 unfold: token (oy, ox) row c x 9 + ky x 3 + kx = tower[(3oy+ky) n_w + 3ox+kx][c].
[[kernel]] void ds_unfold(const device bfloat* T [[buffer(0)]], device bfloat* Y [[buffer(1)]],
                          constant UnfoldArgs& a [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
  const int f = int(g.x), t = int(g.y);
  const int c = f / 9, ky = (f % 9) / 3, kx = f % 3;
  const int y = 3 * (t / a.out_w) + ky, x = 3 * (t % a.out_w) + kx;
  Y[size_t(t) * 9 * VD + f] = (y < a.n_h && x < a.n_w) ? T[size_t(y * a.n_w + x) * VD + c] : bfloat(0);
}

// Image spans into every stream: CODE >= 0 an aligner row, -2 / -3 / -4 start, end and line break, -1 text.
[[kernel]] void ds_put_image(device bfloat* X [[buffer(0)]], const device int* CODE [[buffer(1)]],
                             const device bfloat* ROWS [[buffer(2)]], const device bfloat* START [[buffer(3)]],
                             const device bfloat* END [[buffer(4)]], const device bfloat* NL [[buffer(5)]],
                             uint2 g [[thread_position_in_grid]]) {
  const int code = CODE[g.y];
  if (code == -1) return;
  const bfloat v = code >= 0 ? ROWS[size_t(code) * D + g.x] : (code == -2 ? START[g.x] : (code == -3 ? END[g.x] : NL[g.x]));
  for (int s = 0; s < S; s++) X[(size_t(g.y) * S + s) * D + g.x] = v;
}
