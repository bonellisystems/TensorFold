//! The family's pipelines (kernels/metal/deepseek/v41*.metal) and the core row projections.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const row = @import("m5_row_projection.zig");
const am = @import("m5_affine_mm.zig");
const frags = @import("../../core/frags.zig");
const cfg = @import("config.zig");

pub const names = [_][:0]const u8{
    "ds_embed",             "ds_hc_expand",    "ds_hc_boundary",   "ds_hc_collapse",      "ds_rms",
    "ds_gemv_bf_bf",        "ds_gemv_bf_f32",  "ds_rope",          "ds_fp8_qdq",          "ds_fp4_qdq",
    "ds_put_rows",          "ds_put_rows_f32", "ds_pool2",         "ds_index_scores_1x8", "ds_index_scores_2x16",
    "ds_index_scores_kept", "ds_kept_keys",    "ds_block_max",     "ds_topk",             "ds_topk_bf",
    "ds_route",             "ds_swiglu",       "ds_engram",        "ds_scale",            "ds_hc_mix_part",
    "ds_sort_count",        "ds_sort_scan",    "ds_attend_rows",   "ds_stream_mean",      "ds_markov",
    "ds_markov_pick",       "ds_linear_bias",  "ds_bias",          "ds_add",              "ds_vit_rope",
    "ds_vit_attend",        "ds_vit_glu",      "ds_unfold",        "ds_put_image",        "ds_attend_split",
    "ds_attend_merge",      "ds_kv_finish",    "ds_hc_expand_mix", "ds_sort_place",       "ds_hc_expand_mix_rows",
    "ds_gemv_cols_bf_f32",   "ds_group_units",  "ds_touch",        "ds_sum_segs",
    "ds_route_rank",        "ds_route_shared", "ds_gemv_row_bf_f32", "ds_hc_step",          "ds_hc_split",
    "ds_argmax",            "ds_take_rows",    "ds_copy_rows",     "ds_iota",
    "ds_markov_batch",      "ds_markov_pick_batch", "ds_route_prune", "ds_zero_skipped",
    "ds_attend_split_batch", "ds_attend_merge_batch", "ds_rope_fp8",
    "ds_fill_picks",        "ds_kv_finish_batch",   "ds_put_rows_batch", "ds_put_rows_f32_batch",
    "ds_pool2_batch",       "ds_index_scores_batch", "ds_hc_mix_part_tiled", "ds_copy_ring",
    "ds_pool2_chunk",
    "ds_dfly_mtp_prep",     "ds_dfly_mtp_add",      "ds_dfly_kv_finish",    "ds_dfly_attend_split",
    "ds_dfly_attend_merge", "ds_dfly_hc_extract_slots", "ds_dfly_hc_embed_norm", "ds_dfly_hc_kv_finish",
    "ds_dfly_hc_qin_norm",  "ds_dfly_hc_swiglu",    "ds_dfly_hc_block_attn", "ds_dfly_hc_final_add",
    "ds_dfly_pick",         "ds_dfly_save_picks",
    "ds_loop_entry_stats",  "ds_loop_entry_a",      "ds_loop_entry_out",     "ds_loop_cd",
    "ds_lora_a",            "ds_lora_b_add",
};

/// A prompt chunk's routed experts in int8 (x a 32 columns and the codes as int8, int32 sums); set before loading.
pub var int8_experts = true;
/// The int8 experts' columns a scale of x: 32, the control's (its texts depend on it: at 64 none of the gate's 16
/// stayed the same, though the logits are as near the row kernels' as at 32). A wide engine, whose rounds are
/// another rounding already, takes 64: a scale step a weight group, 12% less a tile (TF_DS_QG=32 or 64 sets it).
pub var int8_cols: u8 = 32;

/// The folded fp4 experts' columns a scale of x (64, 128 or 256; 0: the form with a step a group; TF_DS_FOLD).
pub var fold_cols: u16 = 256;

/// A prompt chunk's (and a wide round's) 8-bit dense projections on the int8 tiles: x as int8 with a scale a 64
/// columns, the codes as int8 (q - 128), int32 sums a group. On for a pack with the release's fp4 experts (no control
/// engine reads one, so its prompt path's rounding is this engine's to choose); TF_DS_DENSE8=0 or 1; set before loading.
pub var int8_dense = false;
/// Opt-in INT8 tensor-unit dense projections for 4-bit dense packs (TF_DS_DENSE4=1; e2e3-p4-h8 / efp4-p4-h8).
pub var int8_dense4 = false;

/// The bf16 parts a probability of the prompt attention goes in (v41_attend_nax.metal's AT_PARTS): 3, exact products
/// (the control's sums); 1 for a pack with the release's fp4 experts (16% less of that kernel, the logits as near the
/// row kernels'); TF_DS_ATTEND_PARTS=1, 2 or 3; set before loading.
pub var attend_parts: u8 = 3;
/// Opt-in fast exp2 + inv_den prompt attention (TF_DS_ATTEND_FAST=1; defines AT_FAST_EXP=1 in ds_attend_nax).
pub var attend_fast: bool = false;

pub const Kernels = struct {
    pipelines: [names.len]mtl.Pipeline,
    rows: row.Pipelines,
    /// core/affine_mm by code width (group 64) for prompt chunks on the tensor units; null without them.
    nax: [9]?am.Pipes = @splat(null),
    /// `nax`'s dense widths with fp32 outputs: a wide round's projections in depth stretches (affine_mm.denseSplit).
    nax_f32: [9]?am.Pipes = @splat(null),
    /// The routed experts' widths in core/affine_mm's int8 form (int8_experts); null when off.
    nax_i8: [9]?am.Pipes = @splat(null),
    /// The routed experts' form (`nax_i8`, else `nax`) over coded scales and biases (row_projection.encodePairs).
    nax_coded: [9]?am.Pipes = @splat(null),
    /// The routed experts' form over the release's fp4 codes (config's {"mode": "fp4"} stacks); null without them.
    nax_fp4: ?am.Pipes = null,
    /// `nax_fp4` with each row's scales folded into its codes (core/affine_mm's `fold`); null without them or when off.
    nax_fp4f: ?am.Pipes = null,
    /// The 8-bit dense projections' int8 form (`int8_dense`), bf16 outputs and fp32 ones (depth stretches); null when off.
    nax_d8: ?am.Pipes = null,
    nax_d8_f32: ?am.Pipes = null,
    /// The same for a matrix in the symmetric form (row_projection's `sym`): the sums run on over 256 columns.
    nax_s8: ?am.Pipes = null,
    nax_s8_f32: ?am.Pipes = null,
    /// Opt-in INT8 tensor-unit pipelines for 4-bit dense projections (TF_DS_DENSE4=1).
    nax_d4: ?am.Pipes = null,
    nax_d4_f32: ?am.Pipes = null,
    /// A prompt chunk's attention on the tensor units (v41_attend_nax.metal); null without them.
    attend_nax: ?mtl.Pipeline = null,
    attend_nax_f1: ?mtl.Pipeline = null,
    attend_nax_f2: ?mtl.Pipeline = null,
    attend_nax_f3: ?mtl.Pipeline = null,
    attend_nax_batch: ?mtl.Pipeline = null,
    attend_nax_batch_f2: ?mtl.Pipeline = null,
    attend_nax_batch_f3: ?mtl.Pipeline = null,
    dfly_attend_nax_batch: ?mtl.Pipeline = null,
    dfly_attend_nax_batch_raw: ?mtl.Pipeline = null,
    /// Metal 4 NAX BF16 GEMM (router & compressor projections, K % 64 == 0).
    nax_bf_f32_32: ?mtl.Pipeline = null,
    nax_bf_f32_64: ?mtl.Pipeline = null,
    nax_bf_bf_32: ?mtl.Pipeline = null,
    nax_bf_bf_64: ?mtl.Pipeline = null,
    /// A check's kernels: the tensor units' multiply-accumulates alone, bf16 and int8 (TF_DS_LAT).
    nax_peak: [3]?mtl.Pipeline = .{ null, null, null },
    /// A prompt chunk's index scores on the tensor units (v41_index_nax.metal); null without them.
    index_nax: ?mtl.Pipeline = null,
    /// core/simd_qmm_bits: a window's dense projections on 8-row simdgroup-matrix tiles, a scalar twin at 1-2 rows.
    tiles: ?row.simd_bits.Pipelines = null,

    pub fn get(self: *const Kernels, comptime key: []const u8) mtl.Pipeline {
        const i = comptime for (names, 0..) |n, i| {
            if (std.mem.eql(u8, n, key)) break i;
        } else @compileError("no deepseek_v41 kernel " ++ key);
        return self.pipelines[i];
    }

    /// The tensor-unit pipelines for `w`, when this GPU has them and the checkpoint uses the width.
    pub fn naxPipes(self: *const Kernels, w: cfg.Width) ?am.Pipes {
        if (w.group != 64) return null;
        return self.nax[w.bits];
    }

    pub fn deinit(self: *Kernels) void {
        for (self.pipelines) |p| p.deinit();
        for (self.nax) |set| if (set) |pipes| for (pipes) |p| p.deinit();
        for (self.nax_i8) |set| if (set) |pipes| for (pipes) |p| p.deinit();
        for (self.nax_coded) |set| if (set) |pipes| for (pipes) |p| p.deinit();
        for (self.nax_f32) |set| if (set) |pipes| for (pipes) |p| p.deinit();
        if (self.nax_fp4) |pipes| for (pipes) |p| p.deinit();
        if (self.nax_fp4f) |pipes| for (pipes) |p| p.deinit();
        if (self.nax_d8) |pipes| for (pipes) |p| p.deinit();
        if (self.nax_d8_f32) |pipes| for (pipes) |p| p.deinit();
        if (self.nax_s8) |pipes| for (pipes) |p| p.deinit();
        if (self.nax_s8_f32) |pipes| for (pipes) |p| p.deinit();
        if (self.nax_d4) |pipes| for (pipes) |p| p.deinit();
        if (self.nax_d4_f32) |pipes| for (pipes) |p| p.deinit();
        if (self.attend_nax) |p| p.deinit();
        if (self.attend_nax_f1) |p| p.deinit();
        if (self.attend_nax_f2) |p| p.deinit();
        if (self.attend_nax_f3) |p| p.deinit();
        if (self.attend_nax_batch) |p| p.deinit();
        if (self.attend_nax_batch_f2) |p| p.deinit();
        if (self.attend_nax_batch_f3) |p| p.deinit();
        if (self.dfly_attend_nax_batch) |p| p.deinit();
        if (self.dfly_attend_nax_batch_raw) |p| p.deinit();
        if (self.nax_bf_f32_32) |p| p.deinit();
        if (self.nax_bf_f32_64) |p| p.deinit();
        if (self.nax_bf_bf_32) |p| p.deinit();
        if (self.nax_bf_bf_64) |p| p.deinit();
        for (self.nax_peak) |q| if (q) |p| p.deinit();
        if (self.index_nax) |p| p.deinit();
        if (self.tiles) |*t| t.deinit();
        self.rows.deinit();
    }
};

/// Whether `w` is a shape the tiles take: g64 codes of a width they unpack, fp32 sums, 8 outputs a tile, 64 inputs a chunk.
pub fn tiled(w: row.Weights) bool {
    if (w.group != 64 or w.sum != .f32 or w.n % 8 != 0 or w.k % 64 != 0) return false;
    return std.mem.indexOfScalar(u8, &row.simd_bits.bit_widths, w.bits) != null;
}

/// The scalar twin against the tiles on each of `mats` (a layer's dense shapes): a difference keeps the row kernels.
pub fn checkTwins(self: *Kernels, device: mtl.Device, mats: []const row.Weights) !void {
    const t: *row.simd_bits.Pipelines = if (self.tiles) |*p| p else return;
    for (mats) |w| {
        if (!tiled(w)) continue;
        const m = row.simd_bits.Matrix{ .w = w.w, .w_off = w.w_off, .scales = w.scales, .s_off = w.s_off, .biases = w.biases, .b_off = w.b_off };
        if (try row.simd_bits.twinExact(t, device, w.bits, m, w.n, w.k)) {
            // Pre-warm RT=2 (9..15 rows) tile pipeline at load so live bursts/drains never compile shaders.
            _ = row.simd_bits.call(t, w.bits, w.n, w.k, 10, w.n, false) catch {};
            continue;
        }
        std.log.warn("deepseek_v41: the scalar twin differs from the tiles at [{d}, {d}] of {d} bits; windows keep the row kernels", .{ w.n, w.k, w.bits });
        t.deinit();
        self.tiles = null;
        return;
    }
}

pub fn load(device: mtl.Device, config: *const cfg.Config, block_dense: [2]cfg.Width) !Kernels {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const lib = try mtl.Library.fromSource(device, sources.deepseek_v41, mtl.CompileOptions.mlx());
    defer lib.deinit();
    var out: Kernels = undefined;
    var made: usize = 0;
    errdefer for (out.pipelines[0..made]) |p| p.deinit();
    for (names, 0..) |name, i| {
        out.pipelines[i] = try mtl.Pipeline.init(device, lib, name, false);
        made += 1;
    }
    out.rows = try row.Pipelines.load(device);
    errdefer out.rows.deinit();
    out.tiles = try row.simd_bits.Pipelines.load(device);
    errdefer if (out.tiles) |*t| t.deinit();
    out.nax = @splat(null);
    out.nax_i8 = @splat(null);
    out.nax_coded = @splat(null);
    out.nax_f32 = @splat(null);
    out.nax_fp4 = null;
    out.nax_fp4f = null;
    out.nax_d8 = null;
    out.nax_d8_f32 = null;
    out.nax_s8 = null;
    out.nax_s8_f32 = null;
    out.nax_d4 = null;
    out.nax_d4_f32 = null;
    out.attend_nax = null;
    out.attend_nax_f1 = null;
    out.attend_nax_f2 = null;
    out.attend_nax_f3 = null;
    out.attend_nax_batch = null;
    out.attend_nax_batch_f2 = null;
    out.attend_nax_batch_f3 = null;
    out.dfly_attend_nax_batch = null;
    out.dfly_attend_nax_batch_raw = null;
    out.nax_bf_f32_32 = null;
    out.nax_bf_f32_64 = null;
    out.nax_bf_bf_32 = null;
    out.nax_bf_bf_64 = null;
    out.index_nax = null;
    if (device.tensorUnits()) {
        const a = std.heap.c_allocator;
        // TF_DS_ATTEND_DEFS: comma-separated NAME=VALUE defines ahead of the kernel's text (a check of its variants)
        var defs: std.ArrayList(u8) = .empty;
        defer defs.deinit(a);
        if (std.c.getenv("TF_DS_ATTEND_DEFS")) |v| {
            var it = std.mem.tokenizeScalar(u8, std.mem.span(v), ',');
            while (it.next()) |d| {
                const eq = std.mem.indexOfScalar(u8, d, '=') orelse d.len;
                try defs.appendSlice(a, "#define ");
                try defs.appendSlice(a, d[0..eq]);
                try defs.append(a, ' ');
                try defs.appendSlice(a, if (eq < d.len) d[eq + 1 ..] else "1");
                try defs.append(a, '\n');
            }
        }
        if (attend_parts != 3) {
            var line: [32]u8 = undefined;
            try defs.appendSlice(a, try std.fmt.bufPrint(&line, "#define AT_PARTS {d}\n", .{attend_parts}));
        }
        if (attend_fast) try defs.appendSlice(a, "#define AT_FAST_EXP 1\n");
        try defs.appendSlice(a, sources.deepseek_v41_attend_nax);
        const src = try frags.source(device, a, defs.items);
        defer a.free(src);
        const nax_lib = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
        defer nax_lib.deinit();
        out.attend_nax = try mtl.Pipeline.init(device, nax_lib, "ds_attend_nax", false);
        out.attend_nax_f1 = mtl.Pipeline.init(device, nax_lib, "ds_attend_nax_f1", false) catch null;
        out.attend_nax_f2 = mtl.Pipeline.init(device, nax_lib, "ds_attend_nax_f2", false) catch null;
        out.attend_nax_f3 = mtl.Pipeline.init(device, nax_lib, "ds_attend_nax_f3", false) catch null;
        out.attend_nax_batch = mtl.Pipeline.init(device, nax_lib, "ds_attend_nax_batch", false) catch null;
        out.attend_nax_batch_f2 = mtl.Pipeline.init(device, nax_lib, "ds_attend_nax_batch_f2", false) catch null;
        out.attend_nax_batch_f3 = mtl.Pipeline.init(device, nax_lib, "ds_attend_nax_batch_f3", false) catch null;
        out.dfly_attend_nax_batch = mtl.Pipeline.init(device, nax_lib, "ds_dfly_attend_nax_batch", false) catch null;
        out.dfly_attend_nax_batch_raw = mtl.Pipeline.init(device, nax_lib, "ds_dfly_attend_nax_batch_raw", false) catch null;
        out.nax_bf_f32_32 = mtl.Pipeline.init(device, nax_lib, "ds_nax_bf_f32_32", false) catch null;
        out.nax_bf_f32_64 = mtl.Pipeline.init(device, nax_lib, "ds_nax_bf_f32_64", false) catch null;
        out.nax_bf_bf_32 = mtl.Pipeline.init(device, nax_lib, "ds_nax_bf_bf_32", false) catch null;
        out.nax_bf_bf_64 = mtl.Pipeline.init(device, nax_lib, "ds_nax_bf_bf_64", false) catch null;
        out.nax_peak = .{ mtl.Pipeline.init(device, nax_lib, "ds_nax_peak_bf", false) catch null, mtl.Pipeline.init(device, nax_lib, "ds_nax_peak_i8", false) catch null, mtl.Pipeline.init(device, nax_lib, "ds_nax_peak_mx", false) catch null };
    }
    errdefer if (out.attend_nax) |p| p.deinit();
    errdefer if (out.attend_nax_f1) |p| p.deinit();
    errdefer if (out.attend_nax_f2) |p| p.deinit();
    errdefer if (out.attend_nax_f3) |p| p.deinit();
    errdefer if (out.attend_nax_batch) |p| p.deinit();
    errdefer if (out.attend_nax_batch_f2) |p| p.deinit();
    errdefer if (out.attend_nax_batch_f3) |p| p.deinit();
    errdefer if (out.dfly_attend_nax_batch) |p| p.deinit();
    errdefer if (out.dfly_attend_nax_batch_raw) |p| p.deinit();
    errdefer if (out.nax_bf_f32_32) |p| p.deinit();
    errdefer if (out.nax_bf_f32_64) |p| p.deinit();
    errdefer if (out.nax_bf_bf_32) |p| p.deinit();
    errdefer if (out.nax_bf_bf_64) |p| p.deinit();
    if (device.tensorUnits()) {
        const a = std.heap.c_allocator;
        const src = try frags.source(device, a, sources.deepseek_v41_index_nax);
        defer a.free(src);
        const nax_lib = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
        defer nax_lib.deinit();
        out.index_nax = try mtl.Pipeline.init(device, nax_lib, "ds_index_scores_nax", false);
    }
    errdefer if (out.index_nax) |p| p.deinit();
    if (device.tensorUnits()) {
        errdefer for (out.nax) |set| if (set) |pipes| for (pipes) |p| p.deinit();
        var widths: [cfg.layers + cfg.stages + 3]cfg.Width = undefined;
        widths[0] = config.dense;
        widths[1] = block_dense[0]; // the blocks' projections, when their own entries differ from the global width
        widths[2] = block_dense[1]; // and a second width among them (a pack with some of them at 4 bits, some at 8)
        @memcpy(widths[3..][0..cfg.layers], &config.experts);
        @memcpy(widths[3 + cfg.layers ..], &config.draft_experts);
        for (widths) |w| {
            if (w.group != 64 or out.nax[w.bits] != null) continue;
            out.nax[w.bits] = try naxLoad(device, w.bits, false);
        }
        errdefer for (out.nax_f32) |set| if (set) |pipes| for (pipes) |p| p.deinit();
        for (widths[0..3]) |w| { // the dense widths (the blocks' projections, the shared experts)
            if (w.group != 64 or out.nax_f32[w.bits] != null) continue;
            out.nax_f32[w.bits] = try naxLoadAs(device, .{ .bits = w.bits, .group = 64, .glu = .weighted, .out_f32 = true });
        }
        errdefer for (out.nax_i8) |set| if (set) |pipes| for (pipes) |p| p.deinit();
        if (int8_experts) for (config.experts) |w| {
            if (w.group != 64 or out.nax_i8[w.bits] != null) continue;
            out.nax_i8[w.bits] = try naxLoad(device, w.bits, true);
        };
        errdefer for (out.nax_coded) |set| if (set) |pipes| for (pipes) |p| p.deinit();
        for (config.experts) |w| {
            if (w.group != 64 or (w.bits != 2 and w.bits != 3) or out.nax_coded[w.bits] != null) continue;
            out.nax_coded[w.bits] = try naxLoadAs(device, .{ .bits = w.bits, .group = 64, .glu = .weighted, .int8 = int8_experts, .int8_cols = int8_cols, .coded = true, .offs_end = true });
        }
        for (widths[3..]) |w| if (w.fp4 and out.nax_fp4 == null) {
            out.nax_fp4 = try naxLoadAs(device, .{ .bits = 4, .group = 32, .glu = .weighted, .int8 = true, .coded = true, .fp4 = true, .offs_end = true });
            if (fold_cols != 0) out.nax_fp4f = try naxLoadAs(device, .{ .bits = 4, .group = 32, .glu = .weighted, .int8 = true, .coded = true, .fp4 = true, .fold = fold_cols, .offs_end = true });
        };
        if (int8_dense) for (widths[0..3]) |w| if (w.bits == 8 and w.group == 64 and out.nax_d8 == null) {
            out.nax_d8 = try naxLoadAs(device, .{ .bits = 8, .group = 64, .glu = .weighted, .int8 = true, .int8_cols = 64 });
            out.nax_d8_f32 = try naxLoadAs(device, .{ .bits = 8, .group = 64, .glu = .weighted, .int8 = true, .int8_cols = 64, .out_f32 = true });
            out.nax_s8 = try naxLoadAs(device, .{ .bits = 8, .group = 64, .glu = .weighted, .int8 = true, .int8_cols = 64, .sym = true });
            out.nax_s8_f32 = try naxLoadAs(device, .{ .bits = 8, .group = 64, .glu = .weighted, .int8 = true, .int8_cols = 64, .sym = true, .out_f32 = true });
        };
        if (int8_dense4) for (widths[0..3]) |w| if (w.bits == 4 and w.group == 64 and out.nax_d4 == null) {
            out.nax_d4 = try naxLoadAs(device, .{ .bits = 4, .group = 64, .glu = .weighted, .int8 = true, .int8_cols = 64 });
            out.nax_d4_f32 = try naxLoadAs(device, .{ .bits = 4, .group = 64, .glu = .weighted, .int8 = true, .int8_cols = 64, .out_f32 = true });
        };
    }
    return out;
}

/// core/affine_mm at `bits`, group 64, its gather GLU in DeepSeek's route-weighted form (the experts' gate and up).
fn naxLoad(device: mtl.Device, bits: u8, int8: bool) !am.Pipes {
    return naxLoadAs(device, .{ .bits = bits, .group = 64, .glu = .weighted, .int8 = int8, .int8_cols = int8_cols, .offs_end = true });
}

fn naxLoadAs(device: mtl.Device, format: am.Format) !am.Pipes {
    const a = std.heap.c_allocator;
    const body = try am.source(device, a, format);
    defer a.free(body);
    // TF_DS_NAX_DEFS: comma-separated NAME=VALUE defines ahead of the int8 forms' text (a check of the tiles' variants)
    var defs: std.ArrayList(u8) = .empty;
    defer defs.deinit(a);
    if (format.int8) if (std.c.getenv("TF_DS_NAX_DEFS")) |v| {
        var it = std.mem.tokenizeScalar(u8, std.mem.span(v), ',');
        while (it.next()) |d| {
            const eq = std.mem.indexOfScalar(u8, d, '=') orelse d.len;
            try defs.appendSlice(a, "#define ");
            try defs.appendSlice(a, d[0..eq]);
            try defs.append(a, ' ');
            try defs.appendSlice(a, if (eq < d.len) d[eq + 1 ..] else "1");
            try defs.append(a, '\n');
        }
    };
    try defs.appendSlice(a, body);
    const src = defs.items;
    const lib = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
    defer lib.deinit();
    var pipes: am.Pipes = undefined;
    var made: usize = 0;
    errdefer for (pipes[0..made]) |p| p.deinit();
    for (am.names, 0..) |name, j| {
        pipes[j] = try mtl.Pipeline.init(device, lib, name, false);
        made += 1;
    }
    return pipes;
}
