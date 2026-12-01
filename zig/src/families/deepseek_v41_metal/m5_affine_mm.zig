//! x W^T for affine-quantized W on the tensor units, dense or by expert: exact codes, fp32 group sums and fp32 row sums.
const std = @import("std");
const mtl = @import("metal");
const ks = @import("kernel_sources");
const frags = @import("../../core/frags.zig");

/// The gather GLU's SwiGLU: GLM's clipped bf16 form, mlx-lm's silu(g) * u (LFM2), or DeepSeek-V4.1's weighted one.
pub const Glu = enum { clipped, plain, weighted };

/// The weights' bits (2-6 or 8) and group (32, 64 or 128), the output's type and the GLU epilogue.
/// `coded`: the scales and biases bound as a byte a group and the table of pairs the bytes name (row_projection.encodePairs).
pub const Format = struct { bits: u8 = 4, group: u16 = 64, out_f32: bool = false, glu: Glu = .clipped, int8: bool = false, int8_cols: u8 = 32, coded: bool = false,
    /// The codes are fp4 e2m1 values with an e8m0 scale a group (row_projection's `Weights.fp4`): 4 bits, groups of
    /// 32, int8 tiles, the scale bytes and their table bound as `coded` ones.
    fp4: bool = false,
    /// The fp4 form with each weight row's scales folded into its int8 codes (`row_projection.foldBases` bound as
    /// the biases): the columns a scale of x (64, 128 or 256), where the only step between multiply-accumulates is; 0: off.
    fold: u16 = 0,
    /// 8-bit codes whose scale is the same over each 256 columns of a row and whose bias is minus 128 scales
    /// (`row_projection.symScan`): int8 tiles of q - 128, the int32 sums run on over those columns (x's scale a 256
    /// too), no bias and no row sums. `quantRows` takes 256 as its group.
    sym: bool = false,
    /// When true, `offsets[experts]` holds the end of the last active expert (allowing trailing pruned slots).
    offs_end: bool = false };

/// The kernel source for `f` (nax.h inlined for this GPU).
pub fn source(device: mtl.Device, a: std.mem.Allocator, f: Format) ![]u8 {
    const group_ok = f.group == 32 or f.group == 64 or f.group == 128;
    if (f.bits < 2 or f.bits > 8 or f.bits == 7 or !group_ok or (f.int8 and f.group == 128)) return error.UnsupportedFormat;
    if (f.fp4 and (f.bits != 4 or f.group != 32 or !f.int8 or !f.coded or f.int8_cols != 32)) return error.UnsupportedFormat;
    if (f.fold != 0 and (!f.fp4 or (f.fold != 64 and f.fold != 128 and f.fold != 256))) return error.UnsupportedFormat;
    if (f.sym and (f.bits != 8 or f.group != 64 or !f.int8 or f.int8_cols != 64 or f.fp4 or f.coded)) return error.UnsupportedFormat;
    const with_i8 = try std.mem.replaceOwned(u8, a, ks.m5_affine_mm, "#include \"affine_mm_i8.h\"", ks.m5_affine_mm_i8);
    defer a.free(with_i8);
    const body = try frags.source(device, a, with_i8);
    defer a.free(body);
    const glu = switch (f.glu) {
        .clipped => "",
        .plain => "#define TF_GLU_PLAIN 1\n",
        .weighted => "#define TF_GLU_WEIGHTED 1\n",
    };
    const out = if (f.out_f32) "float" else "bfloat";
    const head = "#define TF_BITS {d}\n#define TF_GROUP {d}\n#define TF_OUT_T {s}\n{s}{s}{s}{s}{s}{s}{s}{s}";
    var line: [48]u8 = undefined;
    const int8 = if (f.int8) try std.fmt.bufPrint(&line, "#define TF_I8 1\n#define TF_QG {d}\n", .{f.int8_cols}) else "";
    var fold_line: [48]u8 = undefined;
    const fold = if (f.fold != 0) try std.fmt.bufPrint(&fold_line, "#define TF_FOLD 1\n#define TF_QF {d}\n", .{f.fold}) else "";
    return std.fmt.allocPrint(a, head, .{ f.bits, f.group, out, glu, int8, if (f.coded) "#define TF_CODED 1\n" else "", if (f.fp4) "#define TF_FP4 1\n" else "", fold, if (f.sym) "#define TF_SYM 1\n#define TF_QF 256\n" else "", if (f.offs_end) "#define TF_OFFS_END 1\n" else "", body });
}

/// Entry points: row sums, the dense matmul, gathers by tile height, scattering gathers, the experts' gate and up through a pair order into SwiGLU, plus 8-simdgroup BM=128 variants.
pub const names = [12][:0]const u8{
    "tf_affine_row_sums",           "tf_affine_mm",
    "tf_affine_gather_32",          "tf_affine_gather_64",
    "tf_affine_gather_scatter_32",  "tf_affine_gather_scatter_64",
    "tf_affine_gather_glu_32",      "tf_affine_gather_glu_64",
    "tf_affine_mm_128",             "tf_affine_gather_128",
    "tf_affine_gather_scatter_128", "tf_affine_gather_glu_128",
};

/// A format's pipelines, in `names` order.
pub const Pipes = [12]mtl.Pipeline;

pub const Args = extern struct { rows: i32, n: i32, k: i32, experts: i32 };

/// A dense matmul's pitches and batch offsets, in elements (the sums' in rows); the default is one plain [rows, k] x [k, n] product.
pub const Strides = extern struct { x_row: i32 = 0, y_row: i32 = 0, sums_row: i32 = 1, x_batch: i32 = 0, y_batch: i32 = 0, sums_batch: i32 = 0, w_batch: i32 = 0, depth: i32 = 0 };

fn bind(e: mtl.ComputeEncoder, i: usize, r: anytype) void {
    e.setBuffer(r.buf, r.off, i);
}

/// Each row's sum over each group of x [rows, k] into `sums` (fp32 [rows, k / group]): the bias's operand.
pub fn rowSums(e: mtl.ComputeEncoder, p: Pipes, group: u32, x: anytype, sums: anytype, rows: u32, k: u32) void {
    rowSumsAt(e, p, group, x, sums, rows, k, k);
}

/// `rowSums` over rows `ld` elements apart (k of them each).
pub fn rowSumsAt(e: mtl.ComputeEncoder, p: Pipes, group: u32, x: anytype, sums: anytype, rows: u32, k: u32, ld: u32) void {
    e.setPipeline(p[0]);
    bind(e, 0, x);
    e.setValue(Args{ .rows = @intCast(rows), .n = @intCast(ld), .k = @intCast(k), .experts = 0 }, 5);
    bind(e, 6, sums);
    e.dispatchThreads(mtl.Size.of(k / group, rows, 1), mtl.Size.of(@min(k / group, 64), 1, 1));
}

/// An int8 format's `rowSums`: also x as int8 (`xq`, [rows, k]) and each group's scale (`xa`, fp32 [rows, k / group]).
pub fn quantRows(e: mtl.ComputeEncoder, p: Pipes, group: u32, x: anytype, sums: anytype, xq: anytype, xa: anytype, rows: u32, k: u32) void {
    quantRowsAt(e, p, group, x, sums, xq, xa, rows, k, k);
}

/// `quantRows` over rows `ld` elements apart (k of them each; `xq` is written packed with row pitch `k`).
pub fn quantRowsAt(e: mtl.ComputeEncoder, p: Pipes, group: u32, x: anytype, sums: anytype, xq: anytype, xa: anytype, rows: u32, k: u32, ld: u32) void {
    bind(e, 7, xq);
    bind(e, 8, xa);
    rowSumsAt(e, p, group, x, sums, rows, k, ld);
}

/// An int8 format's matmuls read x's group scales (`quantRows`' `xa`) from slot 14: bound before the gathers.
pub fn bindScales(e: mtl.ComputeEncoder, xa: anytype) void {
    bind(e, 14, xa);
}

/// y [rows, n] = x [rows, q.k] W^T with x's group sums `sums`; n is q.n rounded up to 64 (the padded weight rows, y's pitch).
pub fn dense(e: mtl.ComputeEncoder, p: Pipes, x: anytype, sums: anytype, q: anytype, y: anytype, rows: u32) void {
    const n = std.mem.alignForward(u32, q.n, 64);
    denseBatch(e, p, x, sums, q, y, rows, 1, .{ .x_row = @intCast(q.k), .y_row = @intCast(n) });
}

/// `batch` dense products at once, each over its own rows of the weights (`s`; q.n a multiple of 64), e.g. a per-head projection.
pub fn denseBatch(e: mtl.ComputeEncoder, p: Pipes, x: anytype, sums: anytype, q: anytype, y: anytype, rows: u32, batch: u32, s: Strides) void {
    const n = std.mem.alignForward(u32, q.n, 64);
    const eff_n: u32 = if (s.y_row > 0 and s.y_row < @as(i32, @intCast(n))) q.n else n;
    e.setPipeline(p[1]);
    bind(e, 0, x);
    bind(e, 1, q.w);
    bind(e, 2, q.s);
    bind(e, 3, q.b);
    bind(e, 4, sums);
    e.setValue(Args{ .rows = @intCast(rows), .n = @intCast(eff_n), .k = @intCast(q.k), .experts = 0 }, 5);
    bind(e, 6, y);
    e.setValue(s, 7);
    e.dispatchGroups(mtl.Size.of(n / 64, (rows + 63) / 64, batch), mtl.Size.of(32, 2, 2));
}

/// y [rows, n] = x [rows, q.k] W^T on 8-simdgroup BM=128 tiles (for TF_SYM 8-bit symmetric dense projections).
pub fn dense128(e: mtl.ComputeEncoder, p: Pipes, x: anytype, sums: anytype, q: anytype, y: anytype, rows: u32) void {
    const n = std.mem.alignForward(u32, q.n, 64);
    denseBatch128(e, p, x, sums, q, y, rows, 1, .{ .x_row = @intCast(q.k), .y_row = @intCast(n) });
}

/// `batch` dense products on 8-simdgroup BM=128 tiles (TF_SYM 8-bit symmetric dense projections).
pub fn denseBatch128(e: mtl.ComputeEncoder, p: Pipes, x: anytype, sums: anytype, q: anytype, y: anytype, rows: u32, batch: u32, s: Strides) void {
    const n = std.mem.alignForward(u32, q.n, 64);
    const eff_n: u32 = if (s.y_row > 0 and s.y_row < @as(i32, @intCast(n))) q.n else n;
    e.setPipeline(p[8]);
    bind(e, 0, x);
    bind(e, 1, q.w);
    bind(e, 2, q.s);
    bind(e, 3, q.b);
    bind(e, 4, sums);
    e.setValue(Args{ .rows = @intCast(rows), .n = @intCast(eff_n), .k = @intCast(q.k), .experts = 0 }, 5);
    bind(e, 6, y);
    e.setValue(s, 7);
    e.dispatchGroups(mtl.Size.of(n / 64, (rows + 127) / 128, batch), mtl.Size.of(32, 4, 2));
}

/// `dense` with the depth in `segs` equal stretches, a threadgroup a (tile, stretch): each stretch's sums as fp32
/// [segs, rows, n] into `parts` for a pass to add (`p` a float-output format's). A tile's depth loop is its latency:
/// stretched over threadgroups, a few rows' projection takes the GPU's width instead of 80 steps in a row.
/// `x_row`: x's row pitch (0: q.k); `sums_row`: the sums' groups a row (0: q.k / group); `group`: the format's.
pub fn denseSplit(e: mtl.ComputeEncoder, p: Pipes, x: anytype, sums: anytype, q: anytype, parts: anytype, rows: u32, segs: u32, group: u32, x_row: u32, sums_row: u32) void {
    std.debug.assert(q.n % 64 == 0 and q.k % segs == 0 and (q.k / segs) % 64 == 0);
    const seg = q.k / segs;
    const row_groups = if (sums_row > 0) sums_row else q.k / group;
    e.setPipeline(p[1]);
    bind(e, 0, x);
    bind(e, 1, q.w);
    bind(e, 2, q.s);
    bind(e, 3, q.b);
    bind(e, 4, sums);
    e.setValue(Args{ .rows = @intCast(rows), .n = @intCast(q.n), .k = @intCast(seg), .experts = 0 }, 5);
    bind(e, 6, parts);
    e.setValue(Strides{ .x_row = @intCast(if (x_row > 0) x_row else q.k), .y_row = @intCast(q.n), .sums_row = @intCast(row_groups / (seg / group)), .x_batch = @intCast(seg), .y_batch = @intCast(rows * q.n), .sums_batch = 1, .w_batch = 0, .depth = @intCast(q.k) }, 7);
    e.dispatchGroups(mtl.Size.of(q.n / 64, (rows + 63) / 64, segs), mtl.Size.of(32, 2, 2));
}

/// y [rows, q.n] = x times each row's expert's W^T, rows sorted by expert with `offsets` (each expert's first row); q is [experts, n, k].
pub fn gather(e: mtl.ComputeEncoder, p: Pipes, x: anytype, sums: anytype, q: anytype, offsets: anytype, y: anytype, rows: u32, experts: u32) void {
    gatherTo(e, p, x, sums, q, offsets, y, null, rows, experts);
}

/// `gather` with sorted row i's output at row dst[i] of y (i32 [rows]; null: in sorted order).
pub fn gatherTo(e: mtl.ComputeEncoder, p: Pipes, x: anytype, sums: anytype, q: anytype, offsets: anytype, y: anytype, dst: anytype, rows: u32, experts_packed: u32) void {
    gatherToCounted(e, p, x, sums, q, offsets, y, dst, rows, experts_packed, null);
}

/// `gatherTo` with its threadgroup counts read from `counted` (3 u32 at .off of .buf: columns, tiles, 1) when the
/// dispatch runs: exactly the tiles there are (the plain form dispatches the most there could be: an empty tile row
/// costs about 0.55 us). null: the plain form.
pub fn gatherToCounted(e: mtl.ComputeEncoder, p: Pipes, x: anytype, sums: anytype, q: anytype, offsets: anytype, y: anytype, dst: anytype, rows: u32, experts_packed: u32, counted: anytype) void {
    const experts = experts_packed & 0xffff;
    gatherToCountedBm(e, p, x, sums, q, offsets, y, dst, rows, experts_packed, counted, tileRows(rows, experts, false));
}

pub fn gatherToCountedBm(e: mtl.ComputeEncoder, p: Pipes, x: anytype, sums: anytype, q: anytype, offsets: anytype, y: anytype, dst: anytype, rows: u32, experts_packed: u32, counted: anytype, bm: u32) void {
    std.debug.assert(q.n % 64 == 0 and q.k % 64 == 0);
    const pk = experts_packed; // from bit 16: a row count at or under which an expert has no tiles (am_tile)
    const few = pk >> 16;
    const experts = pk & 0xffff;
    const scatter = @TypeOf(dst) != @TypeOf(null);
    const pipe_idx: usize = if (bm == 128) (if (scatter) 10 else 9) else (@as(usize, if (bm == 64) 3 else 2) + if (scatter) @as(usize, 2) else 0);
    const tg = if (bm == 128) mtl.Size.of(32, 4, 2) else mtl.Size.of(32, 2, 2);
    e.setPipeline(p[pipe_idx]);
    if (scatter) bind(e, 8, dst);
    bind(e, 0, x);
    bind(e, 1, q.w);
    bind(e, 2, q.s);
    bind(e, 3, q.b);
    bind(e, 4, sums);
    e.setValue(Args{ .rows = @intCast(rows), .n = @intCast(q.n), .k = @intCast(q.k), .experts = @intCast(pk) }, 5);
    bind(e, 6, y);
    bind(e, 7, offsets);
    if (@TypeOf(counted) != @TypeOf(null)) {
        e.dispatchIndirect(counted.buf, counted.off, tg);
        return;
    }
    const tiles = @min(rows / (few + 1), (rows + bm - 1) / bm + experts - 1); // each expert's last tile may be partial
    e.dispatchGroups(mtl.Size.of(q.n / 64, tiles, 1), tg);
}

/// The rows a tile of `gatherTo` (`glu` false) or `gatherGlu` takes for `rows` over `experts`: what a caller that
/// counts the tiles itself (`counted`) divides each expert's rows by.
pub fn tileRows(rows: u32, experts: u32, glu: bool) u32 {
    return tileRowsFor(rows, experts, glu, false);
}

/// `tileRows` with 8-simdgroup BM=128 tiles enabled when `allow_128` is true (folded FP4 experts).
pub fn tileRowsFor(rows: u32, experts: u32, glu: bool, allow_128: bool) u32 {
    const mean = rows / experts;
    if (allow_128 and mean >= @as(u32, if (glu) glu_rows_128 else to_rows_128)) return 128;
    return if (mean < @as(u32, if (glu) glu_rows_64 else to_rows_64)) 32 else 64;
}

/// The mean rows an expert from which the gathers take 64-row (or 128-row) tiles, for the GLU pair and plain gathers.
pub var glu_rows_64: u32 = 200;
pub var to_rows_64: u32 = 64;
pub var glu_rows_128: u32 = std.math.maxInt(u32);
pub var to_rows_128: u32 = std.math.maxInt(u32);

/// act = SwiGLU(x W_gate^T, x W_up^T) clipped at `limit` for expert-sorted pairs (`offsets`), pair i on x's row order[i] / topk.
pub fn gatherGlu(e: mtl.ComputeEncoder, p: Pipes, x: anytype, sums: anytype, gate: anytype, up: anytype, offsets: anytype, order: anytype, act: anytype, rows: u32, experts_packed: u32, topk: u32, limit: f32) void {
    gatherGluCounted(e, p, x, sums, gate, up, offsets, order, act, rows, experts_packed, topk, limit, null);
}

/// `gatherGlu` with its threadgroup counts from `counted` (as `gatherToCounted`).
pub fn gatherGluCounted(e: mtl.ComputeEncoder, p: Pipes, x: anytype, sums: anytype, gate: anytype, up: anytype, offsets: anytype, order: anytype, act: anytype, rows: u32, experts_packed: u32, topk: u32, limit: f32, counted: anytype) void {
    const experts = experts_packed & 0xffff;
    gatherGluCountedBm(e, p, x, sums, gate, up, offsets, order, act, rows, experts_packed, topk, limit, counted, tileRows(rows, experts, true));
}

pub fn gatherGluCountedBm(e: mtl.ComputeEncoder, p: Pipes, x: anytype, sums: anytype, gate: anytype, up: anytype, offsets: anytype, order: anytype, act: anytype, rows: u32, experts_packed: u32, topk: u32, limit: f32, counted: anytype, bm: u32) void {
    std.debug.assert(gate.n % 32 == 0 and gate.k % 64 == 0 and gate.n == up.n and gate.k == up.k);
    const pk = experts_packed;
    const few = pk >> 16;
    const experts = pk & 0xffff;
    const pipe_idx: usize = if (bm == 128) 11 else if (bm == 64) 7 else 6;
    const tg = if (bm == 128) mtl.Size.of(32, 4, 2) else mtl.Size.of(32, 2, 2);
    e.setPipeline(p[pipe_idx]);
    bind(e, 0, x);
    bind(e, 1, gate.w);
    bind(e, 2, gate.s);
    bind(e, 3, gate.b);
    bind(e, 4, sums);
    e.setValue(Args{ .rows = @intCast(rows), .n = @intCast(gate.n), .k = @intCast(gate.k), .experts = @intCast(pk) }, 5);
    bind(e, 6, act);
    bind(e, 7, offsets);
    bind(e, 8, order);
    bind(e, 9, up.w);
    bind(e, 10, up.s);
    bind(e, 11, up.b);
    e.setValue([2]f32{ @floatFromInt(topk), limit }, 12);
    if (@TypeOf(counted) != @TypeOf(null)) {
        e.dispatchIndirect(counted.buf, counted.off, tg);
        return;
    }
    const tiles = @min(rows / (few + 1), (rows + bm - 1) / bm + experts - 1); // each expert's last tile may be partial
    e.dispatchGroups(mtl.Size.of(gate.n / 32, tiles, 1), tg);
}

/// `gatherGlu` in a `.weighted` format: each sorted pair's activations times its route weight (`weights`, fp32 [rows]).
pub fn gatherGluWeighted(e: mtl.ComputeEncoder, p: Pipes, x: anytype, sums: anytype, gate: anytype, up: anytype, offsets: anytype, order: anytype, weights: anytype, act: anytype, rows: u32, experts: u32, topk: u32, limit: f32) void {
    gatherGluWeightedCounted(e, p, x, sums, gate, up, offsets, order, weights, act, rows, experts, topk, limit, null);
}

/// `gatherGluWeighted` with its threadgroup counts from `counted` (as `gatherToCounted`).
pub fn gatherGluWeightedCounted(e: mtl.ComputeEncoder, p: Pipes, x: anytype, sums: anytype, gate: anytype, up: anytype, offsets: anytype, order: anytype, weights: anytype, act: anytype, rows: u32, experts: u32, topk: u32, limit: f32, counted: anytype) void {
    bind(e, 13, weights);
    gatherGluCounted(e, p, x, sums, gate, up, offsets, order, act, rows, experts, topk, limit, counted);
}

pub fn gatherGluWeightedCountedBm(e: mtl.ComputeEncoder, p: Pipes, x: anytype, sums: anytype, gate: anytype, up: anytype, offsets: anytype, order: anytype, weights: anytype, act: anytype, rows: u32, experts: u32, topk: u32, limit: f32, counted: anytype, bm: u32) void {
    bind(e, 13, weights);
    gatherGluCountedBm(e, p, x, sums, gate, up, offsets, order, act, rows, experts, topk, limit, counted, bm);
}

/// The code at bit `at` of a little-endian bit stream (MLX's packing at every width).
fn code(bytes: []const u8, at: usize, bits: usize) u32 {
    var v: u32 = 0;
    for (0..3) |i| if (at / 8 + i < bytes.len) {
        v |= @as(u32, bytes[at / 8 + i]) << @intCast(8 * i);
    };
    return (v >> @intCast(at % 8)) & ((@as(u32, 1) << @intCast(bits)) - 1);
}

fn bf16(v: f32) u16 { // round to nearest even
    const u: u32 = @bitCast(v);
    return @intCast((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

fn f32of(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

test "dense and gathered, each format, against exact sums on the host" {
    if (comptime !@hasDecl(mtl.Device, "init")) return error.SkipZigTest; // a recording Metal stand-in has no device
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const queue = try device.queue();
    defer queue.deinit();
    const a = std.testing.allocator;
    const E = 3;
    const N = 128;
    const K = 256;
    const counts = [E]u32{ 37, 0, 70 }; // an empty expert and partial tiles; densely, 107 rows (a partial tile)
    const R = counts[0] + counts[1] + counts[2];
    var prng = std.Random.DefaultPrng.init(7);
    const rnd = prng.random();
    for ([_][2]usize{
        .{ 4, 64 },
        .{ 4, 32 },
        .{ 8, 64 },
        .{ 8, 32 },
        .{ 2, 64 },
        .{ 2, 32 },
        .{ 3, 64 },
        .{ 5, 64 },
        .{ 6, 64 },
        .{ 5, 32 },
        .{ 6, 32 },
        .{ 2, 128 },
        .{ 4, 128 },
        .{ 8, 128 },
    }) |fmt| {
        const bits = fmt[0];
        const group = fmt[1];
        const w_bytes = E * N * K * bits / 8;
        const s_n = E * N * K / group;
        const opts = mtl.ResourceOptions.shared;
        const bufs = [_]mtl.Buffer{ try device.buffer(R * K * 2, opts), try device.buffer(w_bytes, opts), try device.buffer(s_n * 2, opts), try device.buffer(s_n * 2, opts), try device.buffer(E * 4, opts), try device.buffer(5 * R * N * 4, opts), try device.buffer(R * (K / group) * 4, opts), try device.buffer(R * 4, opts) };
        const dst = bufs[7].slice(i32, R); // the scatter's destinations: rows reversed
        for (dst, 0..) |*d, i| d.* = @intCast(R - 1 - i);
        defer for (bufs) |b| b.deinit();
        const x = bufs[0].slice(u16, R * K);
        for (x) |*v| v.* = bf16(rnd.float(f32) * 2 - 1);
        const wb = bufs[1].slice(u8, w_bytes);
        rnd.bytes(wb);
        const sc = bufs[2].slice(u16, s_n);
        const bi = bufs[3].slice(u16, s_n);
        for (sc, bi) |*s, *b| {
            s.* = bf16((rnd.float(f32) + 0.5) / 64);
            b.* = bf16(-(rnd.float(f32) + 0.5) * 0.15);
        }
        const offs = bufs[4].slice(i32, E);
        var first: i32 = 0;
        for (offs, counts) |*o, c| {
            o.* = first;
            first += @intCast(c);
        }
        var pipes: [2]Pipes = undefined;
        for (0..2) |o| {
            const src = try source(device, a, .{ .bits = @intCast(bits), .group = @intCast(group), .out_f32 = o == 1 });
            defer a.free(src);
            const lib = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
            defer lib.deinit();
            for (names, 0..) |n, i| pipes[o][i] = try mtl.Pipeline.init(device, lib, n, false);
        }
        defer for (pipes) |pp| for (pp) |p| p.deinit();
        const xr = .{ .buf = bufs[0], .off = @as(usize, 0) };
        const sums = .{ .buf = bufs[6], .off = @as(usize, 0) };
        const q = .{ .w = .{ .buf = bufs[1], .off = @as(usize, 0) }, .s = .{ .buf = bufs[2], .off = @as(usize, 0) }, .b = .{ .buf = bufs[3], .off = @as(usize, 0) }, .n = @as(u32, N), .k = @as(u32, K) };
        const out = [5]struct { buf: mtl.Buffer, off: usize }{ .{ .buf = bufs[5], .off = 0 }, .{ .buf = bufs[5], .off = R * N * 4 }, .{ .buf = bufs[5], .off = 2 * R * N * 4 }, .{ .buf = bufs[5], .off = 3 * R * N * 4 }, .{ .buf = bufs[5], .off = 4 * R * N * 4 } };
        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        rowSums(enc, pipes[0], @intCast(group), xr, sums, R, K);
        gather(enc, pipes[0], xr, sums, q, .{ .buf = bufs[4], .off = @as(usize, 0) }, out[0], R, E); // bf16
        gather(enc, pipes[1], xr, sums, q, .{ .buf = bufs[4], .off = @as(usize, 0) }, out[1], R, E); // fp32
        dense(enc, pipes[0], xr, sums, q, out[2], R); // expert 0's weights for every row, bf16
        dense(enc, pipes[1], xr, sums, q, out[3], R); // fp32
        gatherTo(enc, pipes[1], xr, sums, q, .{ .buf = bufs[4], .off = @as(usize, 0) }, out[4], .{ .buf = bufs[7], .off = @as(usize, 0) }, R, E); // fp32, rows reversed
        enc.end();
        cb.commit();
        cb.wait();
        try std.testing.expect(cb.failure() == null);
        const all = bufs[5].contents();
        const g16: [*]const u16 = @ptrCast(@alignCast(all));
        const g32: [*]const f32 = @ptrCast(@alignCast(all + R * N * 4));
        const d16: [*]const u16 = @ptrCast(@alignCast(all + 2 * R * N * 4));
        const d32: [*]const f32 = @ptrCast(@alignCast(all + 3 * R * N * 4));
        const s32: [*]const f32 = @ptrCast(@alignCast(all + 4 * R * N * 4));
        for (0..R) |i| for (0..N) |n| try std.testing.expectEqual(g32[i * N + n], s32[@as(usize, @intCast(dst[i])) * N + n]);
        var r: usize = 0;
        for (counts, 0..) |c, ex| for (0..c) |_| {
            for ([2]usize{ ex, 0 }, 0..) |use, pass| for (0..N) |n| {
                const row = use * N + n;
                var sum: f64 = 0;
                var mag: f64 = 0;
                for (0..K / group) |g| {
                    var dot: f64 = 0;
                    var dmag: f64 = 0; // the sizes the fp32 sums carry: codes (4-bit ones plus 128) times x
                    var xs: f64 = 0;
                    var xmag: f64 = 0;
                    const off: f64 = if (bits == 4) 128 else 0;
                    for (0..group) |j| {
                        const k = g * group + j;
                        const qv: u32 = code(wb, (row * K + k) * bits, bits);
                        const xv: f64 = f32of(x[r * K + k]);
                        dot += @as(f64, @floatFromInt(qv)) * xv;
                        dmag += (@as(f64, @floatFromInt(qv)) + off) * @abs(xv);
                        xs += xv;
                        xmag += @abs(xv);
                    }
                    const sg = row * (K / group) + g;
                    const s: f64 = f32of(sc[sg]);
                    const b: f64 = f32of(bi[sg]);
                    sum += s * dot + b * xs;
                    mag += s * dmag + @abs(b - off * s) * xmag;
                }
                const got = if (pass == 0) g32[r * N + n] else d32[r * N + n];
                const got16 = if (pass == 0) g16[r * N + n] else d16[r * N + n];
                try std.testing.expect(@abs(got - sum) <= 4e-6 * mag + 1e-30); // fp32 order only
                try std.testing.expectEqual(bf16(got), got16);
            };
            r += 1;
        };
    }
}

test "a batch of dense products with pitches: each batch's rows of x, the weights and y" {
    if (comptime !@hasDecl(mtl.Device, "init")) return error.SkipZigTest; // a recording Metal stand-in has no device
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const queue = try device.queue();
    defer queue.deinit();
    const a = std.testing.allocator;
    const B = 3; // batches, interleaved in x and y like heads in a row: x [R, B, K], y [R, B, N]
    const N = 64;
    const K = 128;
    const R = 70;
    var prng = std.Random.DefaultPrng.init(5);
    const rnd = prng.random();
    const opts = mtl.ResourceOptions.shared;
    const bufs = [_]mtl.Buffer{ try device.buffer(R * B * K * 2, opts), try device.buffer(B * N * K / 2, opts), try device.buffer(B * N * K / 64 * 2, opts), try device.buffer(B * N * K / 64 * 2, opts), try device.buffer(R * B * N * 2, opts), try device.buffer(R * B * (K / 64) * 4, opts) };
    defer for (bufs) |b| b.deinit();
    const x = bufs[0].slice(u16, R * B * K);
    for (x) |*v| v.* = bf16(rnd.float(f32) * 2 - 1);
    const wb = bufs[1].slice(u8, B * N * K / 2);
    rnd.bytes(wb);
    const sc = bufs[2].slice(u16, B * N * K / 64);
    const bi = bufs[3].slice(u16, B * N * K / 64);
    for (sc, bi) |*s, *b| {
        s.* = bf16((rnd.float(f32) + 0.5) / 64);
        b.* = bf16(-(rnd.float(f32) + 0.5) * 0.15);
    }
    const src = try source(device, a, .{});
    defer a.free(src);
    const lib = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
    defer lib.deinit();
    var pipes: Pipes = undefined;
    for (names, 0..) |n, i| pipes[i] = try mtl.Pipeline.init(device, lib, n, false);
    defer for (pipes) |p| p.deinit();
    const xr = .{ .buf = bufs[0], .off = @as(usize, 0) };
    const sums = .{ .buf = bufs[5], .off = @as(usize, 0) };
    const q = .{ .w = .{ .buf = bufs[1], .off = @as(usize, 0) }, .s = .{ .buf = bufs[2], .off = @as(usize, 0) }, .b = .{ .buf = bufs[3], .off = @as(usize, 0) }, .n = @as(u32, N), .k = @as(u32, K) };
    const cb = queue.commandBuffer();
    const enc = cb.compute(.serial);
    rowSums(enc, pipes, 64, xr, sums, R * B, K); // x as [R * B, K]: batch b's row r is row r * B + b
    denseBatch(enc, pipes, xr, sums, q, .{ .buf = bufs[4], .off = @as(usize, 0) }, R, B, .{ .x_row = B * K, .y_row = B * N, .sums_row = B, .x_batch = K, .y_batch = N, .sums_batch = 1, .w_batch = N });
    enc.end();
    cb.commit();
    cb.wait();
    try std.testing.expect(cb.failure() == null);
    const y = bufs[4].slice(u16, R * B * N);
    for (0..R) |r| for (0..B) |b| for (0..N) |n| {
        const row = b * N + n;
        var sum: f64 = 0;
        var mag: f64 = 0;
        for (0..K / 64) |g| {
            var dot: f64 = 0;
            var xs: f64 = 0;
            var xmag: f64 = 0;
            const xrow = (r * B + b) * K;
            for (0..64) |j| {
                const k = g * 64 + j;
                const qv: u32 = (wb[(row * K + k) / 2] >> @intCast(4 * (k % 2))) & 15;
                const xv: f64 = f32of(x[xrow + k]);
                dot += @as(f64, @floatFromInt(qv)) * xv;
                xs += xv;
                xmag += @abs(xv);
            }
            const sg = row * (K / 64) + g;
            const s: f64 = f32of(sc[sg]);
            sum += s * dot + @as(f64, f32of(bi[sg])) * xs;
            mag += s * 143 * xmag + @abs(f32of(bi[sg]) - 128 * s) * xmag; // the sizes the fp32 sums carry (codes plus 128)
        }
        const got: f64 = f32of(y[(r * B + b) * N + n]);
        try std.testing.expect(@abs(got - sum) <= @abs(sum) / 128.0 + 4e-6 * mag); // one bf16 rounding of the fp32 sum
    };
}
