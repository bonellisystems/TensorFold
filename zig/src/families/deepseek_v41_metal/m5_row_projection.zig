//! The lane projection's path for chips without tensor units: row-layout 2- to 8-bit weights, one read a window.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");

/// 4-bit groups of 64 with fp32 sums take simdgroup-matrix tiles instead (8 rows a weight read).
pub const simd = @import("m5_simd_qmm.zig");
/// Groups of 64 at any width with fp32 sums: the same tiles, rows at a stride.
pub const simd_bits = @import("m5_simd_qmm_bits.zig");

/// Rows a weight read (the kernel's MB); a window takes batches of this, then one row at a time.
pub const batch = 2;

/// Output columns a simdgroup and simdgroups a threadgroup (the kernel's RPS and SG).
pub const columns = 4;
pub const groups = 2;

/// The code widths the kernels unpack.
pub const bit_widths = [_]u8{ 2, 3, 4, 5, 6, 8 };

/// A group's sum of inputs for the bias term: fp32 in order (the tensor path's xsum), or rounded to bf16 at each add (Nemotron's expert kernels).
pub const Sum = enum { f32, bf16 };

/// A matrix [n, k] as the checkpoint stores it: words [n][k*bits/32], scales and biases [n][k/group] bf16, at byte offsets.
pub const Weights = struct {
    w: mtl.Buffer,
    w_off: usize = 0,
    scales: mtl.Buffer,
    s_off: usize = 0,
    biases: mtl.Buffer,
    b_off: usize = 0,
    n: usize,
    k: usize,
    group: usize = 64,
    bits: u8 = 4,
    sum: Sum = .f32,
    /// The codes are fp4 e2m1 values (DeepSeek's release: two a byte, an e8m0 scale a 32 columns, no bias), not
    /// affine steps: `bits` 4, `group` 32; the stack's `codes` are the scale bytes and its `table` `fp4Table`'s.
    fp4: bool = false,
    /// 8-bit codes in the symmetric form (`symScan` found it so): each row's scale the same over each 256 columns
    /// and each bias minus 128 scales, so a weight is its scale times q - 128. The row kernels read it as any 8-bit
    /// matrix; the tensor units' tiles run its int32 sums on over those columns (affine_mm's `sym`).
    sym: bool = false,

    pub fn validate(x: Weights) !void {
        if (x.fp4 and (x.bits != 4 or x.group != 32)) return error.UnsupportedRowBits;
        if (x.n == 0 or x.n % (columns * groups) != 0 or x.k == 0 or x.k % 16 != 0 or x.group < 16 or x.group % 16 != 0 or x.k % x.group != 0 or 512 % x.group != 0 or x.k * x.bits % 32 != 0) return error.UnsupportedRowShape;
        if (std.mem.indexOfScalar(u8, &bit_widths, x.bits) == null) return error.UnsupportedRowBits;
    }

    /// The pipeline index: by code width, then the sum mode.
    fn variant(x: Weights) usize {
        return std.mem.indexOfScalar(u8, &bit_widths, x.bits).? * 2 + @backingInt(x.sum);
    }
};

/// `experts` matrices of one shape back to back in W, S and B; slot i reads expert ids[i] on x row i / repeat.
/// Whether `rows` rows of `x` from its first (8-bit codes, groups of 64) are in the symmetric form: a row's scale the
/// same over each 256 columns, each bias minus 128 scales (exact in bf16: the scale's bits with the sign set and the
/// exponent seven up).
pub fn symScan(x: Weights, rows: usize) bool {
    if (x.fp4 or x.bits != 8 or x.group != 64 or x.k % 256 != 0) return false;
    const per_row = x.k / 64;
    const sc: [*]align(1) const u16 = @ptrCast(x.scales.contents() + x.s_off);
    const bi: [*]align(1) const u16 = @ptrCast(x.biases.contents() + x.b_off);
    for (0..rows * per_row) |i| {
        const s = sc[i];
        if (s != sc[i & ~@as(usize, 3)]) return false; // groups of 64 run in fours from each row's start (k a multiple of 256)
        if (s & 0x8000 != 0 or s == 0 or bi[i] != (s | 0x8000) + (7 << 7)) return false;
    }
    return true;
}

pub const Experts = struct {
    one: Weights, // the first matrix; the rest follow at its stride
    experts: usize,
    repeat: usize = 1, // slots that share one x row (a token's top-k)
    /// Every group's (scale, bias) pair as a byte naming it in `table` (256 pairs of bf16), when `encodePairs` built
    /// them: the indexed kernel then reads a byte a group where the checkpoint's layout has four.
    codes: ?mtl.Buffer = null,
    codes_off: usize = 0,
    table: ?mtl.Buffer = null,
    /// An fp4 stack's `foldBases`: a byte a weight row (its least scale byte), then a byte an expert.
    fold: ?mtl.Buffer = null,

    pub fn validate(x: Experts) !void {
        try x.one.validate();
        if (x.experts == 0 or x.experts > std.math.maxInt(u32) or x.repeat == 0 or x.repeat > 16) return error.UnsupportedExpertShape;
    }
};

const variants = bit_widths.len * 2;

pub const Pipelines = struct {
    plain: [variants]mtl.Pipeline,
    relu2: [variants]mtl.Pipeline,
    indexed: [variants]mtl.Pipeline,
    indexed_relu2: [variants]mtl.Pipeline,
    strided: [variants]mtl.Pipeline,
    /// Units of 1, 2 and 3-4 slots that share an expert (the listed kernels).
    listed: [3][variants]mtl.Pipeline,
    /// Units of 2 slots with fewer values live (tf_row_projection_pairs: 2- and 3-bit codes), else null.
    pairs: [variants]?mtl.Pipeline,
    /// The indexed kernel over coded scales and biases (`Experts.codes`: 2- and 3-bit codes), else null.
    coded: [variants]?mtl.Pipeline,
    /// The listed kernels and the pairs kernel over coded scales and biases, else null.
    listed_coded: [3][variants]?mtl.Pipeline,
    pairs_coded: [variants]?mtl.Pipeline,
    /// The coded kernels over fp4 codes (`Weights.fp4`), by sum mode: indexed, the listed classes, pairs.
    fp4_indexed: [2]mtl.Pipeline,
    fp4_listed: [3][2]mtl.Pipeline,
    fp4_pairs: [2]mtl.Pipeline,
    /// Batched multi-row grouped block-diagonal projection (wo_a): q4_f32 and q8_f32, up to 8 rows per weight read.
    woa_q4: mtl.Pipeline,
    woa_q8: mtl.Pipeline,

    pub fn load(device: mtl.Device) !Pipelines {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const lib = try mtl.Library.fromSource(device, sources.m5_row_projection, mtl.CompileOptions.mlx());
        defer lib.deinit();
        var p: Pipelines = undefined;
        @setEvalBranchQuota(400000);
        inline for (bit_widths, 0..) |bits, b| inline for (.{ "f32", "bf16" }, 0..) |sum, m| {
            const i = b * 2 + m;
            p.plain[i] = try mtl.Pipeline.init(device, lib, std.fmt.comptimePrint("tf_row_projection_q{d}_{s}", .{ bits, sum }), false);
            p.relu2[i] = try mtl.Pipeline.init(device, lib, std.fmt.comptimePrint("tf_row_projection_relu2_q{d}_{s}", .{ bits, sum }), false);
            p.indexed[i] = try mtl.Pipeline.init(device, lib, std.fmt.comptimePrint("tf_row_projection_indexed_q{d}_{s}", .{ bits, sum }), false);
            p.indexed_relu2[i] = try mtl.Pipeline.init(device, lib, std.fmt.comptimePrint("tf_row_projection_indexed_relu2_q{d}_{s}", .{ bits, sum }), false);
            p.strided[i] = try mtl.Pipeline.init(device, lib, std.fmt.comptimePrint("tf_row_projection_strided_q{d}_{s}", .{ bits, sum }), false);
            inline for (.{ 1, 2, 4 }, 0..) |mb, cls| p.listed[cls][i] = try mtl.Pipeline.init(device, lib, std.fmt.comptimePrint("tf_row_projection_listed{d}_q{d}_{s}", .{ mb, bits, sum }), false);
            p.pairs[i] = if (bits == 2 or bits == 3) try mtl.Pipeline.init(device, lib, std.fmt.comptimePrint("tf_row_projection_pairs_q{d}_{s}", .{ bits, sum }), false) else null;
            p.coded[i] = if (bits == 2 or bits == 3) try mtl.Pipeline.init(device, lib, std.fmt.comptimePrint("tf_row_projection_indexed_coded_q{d}_{s}", .{ bits, sum }), false) else null;
            inline for (.{ 1, 2, 4 }, 0..) |mb, cls| p.listed_coded[cls][i] = if (bits == 2 or bits == 3) try mtl.Pipeline.init(device, lib, std.fmt.comptimePrint("tf_row_projection_listed_coded{d}_q{d}_{s}", .{ mb, bits, sum }), false) else null;
            p.pairs_coded[i] = if (bits == 2 or bits == 3) try mtl.Pipeline.init(device, lib, std.fmt.comptimePrint("tf_row_projection_pairs_coded_q{d}_{s}", .{ bits, sum }), false) else null;
        };
        inline for (.{ "f32", "bf16" }, 0..) |sum, m| {
            p.fp4_indexed[m] = try mtl.Pipeline.init(device, lib, "tf_row_projection_indexed_fp4_" ++ sum, false);
            p.fp4_pairs[m] = try mtl.Pipeline.init(device, lib, "tf_row_projection_pairs_fp4_" ++ sum, false);
            inline for (.{ 1, 2, 4 }, 0..) |mb, cls| p.fp4_listed[cls][m] = try mtl.Pipeline.init(device, lib, std.fmt.comptimePrint("tf_row_projection_listed{d}_fp4_{s}", .{ mb, sum }), false);
        }
        p.woa_q4 = try mtl.Pipeline.init(device, lib, "tf_row_projection_woa_q4_f32", false);
        p.woa_q8 = try mtl.Pipeline.init(device, lib, "tf_row_projection_woa_q8_f32", false);
        return p;
    }

    pub fn deinit(p: *Pipelines) void {
        for (p.plain) |x| x.deinit();
        for (p.relu2) |x| x.deinit();
        for (p.indexed) |x| x.deinit();
        for (p.indexed_relu2) |x| x.deinit();
        for (p.strided) |x| x.deinit();
        for (p.listed) |set| for (set) |x| x.deinit();
        for (p.pairs) |x| if (x) |y| y.deinit();
        for (p.coded) |x| if (x) |y| y.deinit();
        for (p.listed_coded) |set| for (set) |x| if (x) |y| y.deinit();
        for (p.pairs_coded) |x| if (x) |y| y.deinit();
        for (p.fp4_indexed) |x| x.deinit();
        for (p.fp4_pairs) |x| x.deinit();
        for (p.fp4_listed) |set| for (set) |x| x.deinit();
        p.woa_q4.deinit();
        p.woa_q8.deinit();
    }
};

/// One dispatch: its pipeline, dims (K, N, group, rows or slots, experts, repeat) and the grid; buffers x, W, S, B, dims, out at 0-5, ids at 6.
pub const Call = struct { pipeline: mtl.Pipeline, dims: [6]i32, groups: usize, slots: usize = 1, threads: usize = 32 * groups, coded: bool = false };

/// y[rows, n] = x[rows, k] W^T (relu squared with `relu2`), x and y bf16 rows.
pub fn call(p: *const Pipelines, w: Weights, rows: usize, relu2: bool) !Call {
    try w.validate();
    if (rows == 0) return error.NoRows;
    const i = w.variant();
    return .{ .pipeline = if (relu2) p.relu2[i] else p.plain[i], .dims = .{ @intCast(w.k), @intCast(w.n), @intCast(w.group), @intCast(rows), 1, 1 }, .groups = w.n / (columns * groups) };
}

/// `call` with output row m at y + m * `stride` values: a fused stack member writes its columns of the rows.
pub fn callStrided(p: *const Pipelines, w: Weights, rows: usize, stride: usize) !Call {
    try w.validate();
    if (rows == 0) return error.NoRows;
    if (stride < w.n or stride > std.math.maxInt(i32)) return error.UnsupportedRowStride;
    return .{ .pipeline = p.strided[w.variant()], .dims = .{ @intCast(w.k), @intCast(w.n), @intCast(w.group), @intCast(rows), @intCast(stride), 1 }, .groups = w.n / (columns * groups) };
}

/// y[slots, n] = x[slot / repeat] W[ids[slot]]^T; the grid's y is the slot.
pub fn callIndexed(p: *const Pipelines, x: Experts, slots: usize, relu2: bool) !Call {
    try x.validate();
    if (slots == 0 or slots % x.repeat != 0 or slots > std.math.maxInt(u16)) return error.NoRows;
    const i = x.one.variant();
    if (x.one.fp4) {
        if (relu2 or x.codes == null or x.table == null) return error.UnsupportedRowBits;
        return .{ .pipeline = p.fp4_indexed[@backingInt(x.one.sum)], .dims = .{ @intCast(x.one.k), @intCast(x.one.n), @intCast(x.one.group), @intCast(slots), @intCast(x.experts), @intCast(x.repeat) }, .groups = x.one.n / (columns * groups), .slots = slots, .coded = true };
    }
    const by_code = coded and !relu2 and x.codes != null and x.table != null and p.coded[i] != null;
    return .{ .pipeline = if (by_code) p.coded[i].? else if (relu2) p.indexed_relu2[i] else p.indexed[i], .dims = .{ @intCast(x.one.k), @intCast(x.one.n), @intCast(x.one.group), @intCast(slots), @intCast(x.experts), @intCast(x.repeat) }, .groups = x.one.n / (columns * groups), .slots = slots, .coded = by_code };
}

/// Stacks with `codes` take the coded indexed kernel (a check turns it off: the checkpoint's scales and biases).
pub var coded = true;

/// The table an fp4 stack's scale bytes name: byte b's pair is (2^(b - 127), 0), the e8m0 value and no bias, as bf16.
pub fn fp4Table(device: mtl.Device) !mtl.Buffer {
    const table = try device.buffer(256 * 4, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
    for (table.slice(u32, 256), 0..) |*pair, b| pair.* = @as(u32, @intCast(b)) << 7; // bf16 of 2^(b - 127): the f32's high half
    return table;
}

/// The octaves an fp4 row's scales may span for its codes to fold into an int8 (a value in halves takes five bits).
pub const fold_span = 3;

/// An fp4 stack's rows each as the least of their scale bytes (`x.fold` [experts * n]), then a byte an expert: 1
/// when one of its rows' scales span more than `fold_span` octaves (`all_wide`, a check: every expert).
/// core/affine_mm's folded form binds it as the biases. `threads` scan side by side. The count of such experts.
pub fn foldBases(gpa: std.mem.Allocator, device: mtl.Device, x: *Experts, threads: usize, all_wide: bool) !usize {
    std.debug.assert(x.one.fp4 and x.codes != null);
    const rows = x.experts * x.one.n;
    const sc: [*]const u8 = @ptrCast(x.codes.?.contents() + x.codes_off);
    const buf = try device.buffer(std.mem.alignForward(usize, rows + x.experts, 16), mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
    errdefer buf.deinit();
    const out = buf.slice(u8, rows + x.experts);
    const n = @max(1, @min(threads, 64));
    const pool = try gpa.alloc(std.Thread, n);
    defer gpa.free(pool);
    const each = (x.experts + n - 1) / n;
    for (pool, 0..) |*t, i| t.* = try std.Thread.spawn(.{}, foldScan, .{ sc, out, rows, x.one.n, x.one.k / x.one.group, @min(x.experts, i * each), @min(x.experts, (i + 1) * each) });
    for (pool) |t| t.join();
    var wide: usize = 0;
    for (out[rows..]) |*w| {
        if (all_wide) w.* = 1;
        wide += w.*;
    }
    x.fold = buf;
    return wide;
}

fn foldScan(sc: [*]const u8, out: []u8, rows: usize, n: usize, per_row: usize, from: usize, to: usize) void {
    for (from..to) |e| {
        var wide = false;
        for (e * n..(e + 1) * n) |r| {
            var lo: u8 = 255;
            var hi: u8 = 0;
            for (sc[r * per_row ..][0..per_row]) |b| {
                lo = @min(lo, b);
                hi = @max(hi, b);
            }
            out[r] = lo;
            wide = wide or hi - lo > fold_span;
        }
        out[rows + e] = @intFromBool(wide);
    }
}

/// A stack's distinct (scale, bias) pairs, at most 256 (DeepSeek's 2- and 3-bit experts hold a few dozen), and every
/// group's pair as a byte: `x.codes` [experts, n, k / group] and `x.table` [256][2] bf16, the values the checkpoint
/// holds. More pairs: `x` is left as it was. `threads` scan and write side by side.
pub fn encodePairs(gpa: std.mem.Allocator, device: mtl.Device, x: *Experts, threads: usize) !void {
    const count = x.experts * x.one.n * (x.one.k / x.one.group);
    const sc: [*]align(1) const u16 = @ptrCast(x.one.scales.contents() + x.one.s_off);
    const bi: [*]align(1) const u16 = @ptrCast(x.one.biases.contents() + x.one.b_off);
    const n = @max(1, @min(threads, 64));
    const sets = try gpa.alloc(PairSet, n);
    defer gpa.free(sets);
    const pool = try gpa.alloc(std.Thread, n);
    defer gpa.free(pool);
    const each = (count + n - 1) / n;
    for (sets, pool, 0..) |*set, *t, i| {
        set.* = .{};
        t.* = try std.Thread.spawn(.{}, PairSet.scan, .{ set, sc, bi, @min(count, i * each), @min(count, (i + 1) * each) });
    }
    for (pool) |t| t.join();
    var all: PairSet = .{};
    for (sets) |*set| {
        if (set.n > 256) return;
        for (set.used, set.pair) |u, p| if (u) all.add(p);
    }
    if (all.n > 256) return;
    var pairs: [256]u32 = undefined;
    var np: usize = 0;
    for (all.used, all.pair) |u, p| if (u) {
        pairs[np] = p;
        np += 1;
    };
    std.mem.sort(u32, pairs[0..np], {}, std.sort.asc(u32));
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const table = try device.buffer(256 * 4, opts);
    errdefer table.deinit();
    const codes = try device.buffer(std.mem.alignForward(usize, count, 16), opts);
    errdefer codes.deinit();
    @memset(table.slice(u32, 256), 0);
    @memcpy(table.slice(u32, 256)[0..np], pairs[0..np]);
    var map: PairSet = .{};
    for (pairs[0..np], 0..) |p, i| map.code[map.slot(p)] = @intCast(i);
    const out = codes.slice(u8, count);
    for (pool, 0..) |*t, i| t.* = try std.Thread.spawn(.{}, PairSet.write, .{ &map, sc, bi, out, @min(count, i * each), @min(count, (i + 1) * each) });
    for (pool) |t| t.join();
    x.codes = codes;
    x.table = table;
}

/// An open-addressed set of (scale, bias) pairs (scale in the low half), sized for far more than the 256 a stack may hold.
const PairSet = struct {
    used: [4096]bool = @splat(false),
    pair: [4096]u32 = undefined,
    code: [4096]u8 = undefined,
    n: usize = 0,

    /// The pair's place: its own if present, else the empty one it would take (which this marks and counts).
    fn slot(s: *PairSet, p: u32) usize {
        var i: usize = (p *% 0x9E3779B1) >> 20;
        while (s.used[i] and s.pair[i] != p) i = (i + 1) & 4095;
        if (!s.used[i]) {
            s.used[i] = true;
            s.pair[i] = p;
            s.n += 1;
        }
        return i;
    }

    fn add(s: *PairSet, p: u32) void {
        if (s.n <= 256) _ = s.slot(p);
    }

    /// The place of a pair the set holds (read only: the writers share the set).
    fn find(s: *const PairSet, p: u32) usize {
        var i: usize = (p *% 0x9E3779B1) >> 20;
        while (s.pair[i] != p or !s.used[i]) i = (i + 1) & 4095;
        return i;
    }

    fn scan(s: *PairSet, sc: [*]align(1) const u16, bi: [*]align(1) const u16, from: usize, to: usize) void {
        var last: u32 = ~@as(u32, 0);
        for (from..to) |i| {
            const p = @as(u32, sc[i]) | @as(u32, bi[i]) << 16;
            if (p == last) continue;
            last = p;
            s.add(p);
            if (s.n > 256) return;
        }
    }

    fn write(s: *const PairSet, sc: [*]align(1) const u16, bi: [*]align(1) const u16, out: []u8, from: usize, to: usize) void {
        var last: u32 = ~@as(u32, 0);
        var last_code: u8 = 0;
        for (from..to) |i| {
            const p = @as(u32, sc[i]) | @as(u32, bi[i]) << 16;
            if (p != last) {
                last = p;
                last_code = s.code[s.find(p)];
            }
            out[i] = last_code;
        }
    }
};

/// The units buffer a grouping kernel writes (deepseek's ds_group_units), in u32 words: six indirect dispatch triples
/// (classes 1, 2, 3-4 slots for a matrix of `n` outputs, then for one of `n2`), then each class's list.
pub const units_header = 32;
pub fn unitsWords(slots: usize) usize {
    return units_header + listOffset(3, slots);
}
/// Class `cls`'s list's first word after the header (3: the end): at most slots, slots / 2 and slots / 3 units.
pub fn listOffset(cls: usize, slots: usize) usize {
    const a = 2 * slots;
    const b = 3 * (slots / 2 + 1);
    const cc = 6 * (slots / 3 + 1);
    return switch (cls) {
        0 => 0,
        1 => a,
        2 => a + b,
        else => a + b + cc,
    };
}

/// `callIndexed` for the listed kernels' class `cls` (0, 1, 2: units of 1, 2, 3-4 slots); the dispatch is indirect.
pub fn callListed(p: *const Pipelines, x: Experts, slots: usize, cls: usize) !Call {
    var c = try callIndexed(p, x, slots, false);
    const i = x.one.variant();
    if (x.one.fp4) {
        const m = @backingInt(x.one.sum);
        c.pipeline = if (cls == 1 and lean_pairs) p.fp4_pairs[m] else p.fp4_listed[cls][m];
        return c;
    }
    c.coded = c.coded and p.listed_coded[cls][i] != null;
    c.pipeline = if (c.coded) p.listed_coded[cls][i].? else p.listed[cls][i];
    if (cls == 1 and lean_pairs) if (if (c.coded) p.pairs_coded[i] else p.pairs[i]) |pair| {
        c.pipeline = pair;
    };
    return c;
}

/// Units of two slots take tf_row_projection_pairs where it exists (a check turns it off: the listed kernel's MB 2).
pub var lean_pairs = true;

test {
    _ = simd;
    _ = simd_bits;
}

test "an indexed call takes whole top-k groups of slots" {
    const one = Weights{ .w = undefined, .scales = undefined, .biases = undefined, .n = 64, .k = 128 };
    const x = Experts{ .one = one, .experts = 4, .repeat = 2 };
    try x.validate();
    try std.testing.expectError(error.UnsupportedExpertShape, (Experts{ .one = one, .experts = 0 }).validate());
    try std.testing.expectError(error.UnsupportedExpertShape, (Experts{ .one = one, .experts = 2, .repeat = 17 }).validate());
}

test "shapes the row kernels serve" {
    try (Weights{ .w = undefined, .scales = undefined, .biases = undefined, .n = 10304, .k = 2688 }).validate();
    try (Weights{ .w = undefined, .scales = undefined, .biases = undefined, .n = 2688, .k = 3712 }).validate();
    try std.testing.expectError(error.UnsupportedRowShape, (Weights{ .w = undefined, .scales = undefined, .biases = undefined, .n = 2690, .k = 2688 }).validate());
    try std.testing.expectError(error.UnsupportedRowShape, (Weights{ .w = undefined, .scales = undefined, .biases = undefined, .n = 2688, .k = 2688, .group = 48 }).validate());
    try (Weights{ .w = undefined, .scales = undefined, .biases = undefined, .n = 256, .k = 2688, .bits = 8 }).validate();
    try (Weights{ .w = undefined, .scales = undefined, .biases = undefined, .n = 256, .k = 2688, .bits = 2 }).validate();
    try (Weights{ .w = undefined, .scales = undefined, .biases = undefined, .n = 256, .k = 2688, .bits = 6 }).validate();
    try (Weights{ .w = undefined, .scales = undefined, .biases = undefined, .n = 256, .k = 2688, .bits = 3 }).validate();
    try (Weights{ .w = undefined, .scales = undefined, .biases = undefined, .n = 256, .k = 2688, .bits = 5 }).validate();
    try std.testing.expectError(error.UnsupportedRowBits, (Weights{ .w = undefined, .scales = undefined, .biases = undefined, .n = 256, .k = 2688, .bits = 7 }).validate());
}

test "3- and 5-bit rows take whole words of codes" {
    for ([_]u8{ 3, 5 }) |bits| for ([_]usize{ 32, 64, 128 }) |group| {
        try (Weights{ .w = undefined, .scales = undefined, .biases = undefined, .n = 256, .k = 2688, .group = group, .bits = bits }).validate();
        try (Weights{ .w = undefined, .scales = undefined, .biases = undefined, .n = 5120, .k = 17408, .group = group, .bits = bits }).validate();
    };
    // 48 codes of 3 or 5 bits end inside a word: the checkpoint cannot hold that row
    try std.testing.expectError(error.UnsupportedRowShape, (Weights{ .w = undefined, .scales = undefined, .biases = undefined, .n = 256, .k = 48, .group = 16, .bits = 3 }).validate());
    try std.testing.expectError(error.UnsupportedRowShape, (Weights{ .w = undefined, .scales = undefined, .biases = undefined, .n = 256, .k = 48, .group = 16, .bits = 5 }).validate());
    try (Weights{ .w = undefined, .scales = undefined, .biases = undefined, .n = 256, .k = 48, .group = 16, .bits = 6 }).validate();
}

test "every width has its own pipeline slot" {
    var seen: [variants]bool = @splat(false);
    for (bit_widths) |bits| for ([_]Sum{ .f32, .bf16 }) |sum| {
        const i = (Weights{ .w = undefined, .scales = undefined, .biases = undefined, .n = 8, .k = 64, .bits = bits, .sum = sum }).variant();
        try std.testing.expect(!seen[i]);
        seen[i] = true;
    };
}

test "a strided call writes rows at least a matrix wide" {
    const p: Pipelines = undefined;
    const w = Weights{ .w = undefined, .scales = undefined, .biases = undefined, .n = 64, .k = 128, .bits = 5 };
    try std.testing.expectError(error.UnsupportedRowStride, callStrided(&p, w, 2, 63));
    try std.testing.expectError(error.NoRows, callStrided(&p, w, 0, 64));
    const c = try callStrided(&p, w, 2, 192);
    try std.testing.expectEqual([6]i32{ 128, 64, 64, 2, 192, 1 }, c.dims);
}
