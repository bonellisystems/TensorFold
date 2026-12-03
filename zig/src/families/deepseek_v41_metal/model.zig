//! A native DeepSeek-V4.1-Flash model: config, checkpoint views, engram tables, RoPE tables and pipelines.
const std = @import("std");
const mtl = @import("metal");
const cfg = @import("config.zig");
const ckpt = @import("../../core/checkpoint_metal.zig");
const shards = @import("../../core/checkpoint.zig");
const weights = @import("weights.zig");
const row = @import("m5_row_projection.zig");
const kernels = @import("kernels.zig");
const engram = @import("engram.zig");
const vision = @import("vision.zig");
const loop = @import("loop.zig");

pub const Model = struct {
    gpa: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    config: cfg.Config,
    checkpoint: ckpt.Checkpoint,
    dfly2_ckpt: ?ckpt.Checkpoint = null,
    loop_adapter: ?loop.LoopAdapter = null,
    weights: weights.Weights,
    kernels: kernels.Kernels,
    engram: engram.Engram,
    /// The image tower and aligner, when the checkpoint has them.
    vision: ?vision.Weights,
    /// RoPE frequencies (f32 [32]): plain for window-only layers and drafts, YaRN for compressed-key layers.
    freq_plain: mtl.Buffer,
    freq_compressed: mtl.Buffer,
    /// The checkpoint's buffers held resident on the queue (none before macOS 15).
    resident: ?mtl.ResidencySet = null,
    /// Orders a forward's command buffers when it goes to the GPU in parts (the buffers are untracked: without it a
    /// part could start before the one before it ends); null: the forward stays one command buffer.
    order: ?mtl.Event = null,
    order_at: u64 = 0,

    pub fn load(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, drafts: bool) !*Model {
        const config = try cfg.Config.read(gpa, io, dir);
        const m = try gpa.create(Model);
        errdefer gpa.destroy(m);
        m.gpa = gpa;
        m.config = config;
        m.device = try mtl.Device.init();
        errdefer m.device.deinit();
        m.queue = try m.device.queue();
        errdefer m.queue.deinit();
        m.checkpoint = ckpt.Checkpoint.init(gpa);
        errdefer m.checkpoint.deinit();
        m.dfly2_ckpt = null;
        errdefer if (m.dfly2_ckpt) |*dc| dc.deinit();
        m.loop_adapter = null;
        errdefer if (m.loop_adapter) |*la| la.deinit();
        const files = try shards.shardFiles(gpa, io, dir);
        defer shards.freeShardFiles(gpa, files);
        const dfly_dir: ?[]const u8 = if (drafts) (if (std.c.getenv("TF_DS_DFLY2")) |v| blk: {
            const s = std.mem.span(v);
            break :blk if (s.len > 0) s else null;
        } else null) else null;
        const loop_dir: ?[]const u8 = if (std.c.getenv("TF_DS_LOOP_ADAPTER")) |v| blk: {
            const s = std.mem.span(v);
            break :blk if (s.len > 0) s else null;
        } else null;
        const dfly_files: ?[][:0]u8 = if (dfly_dir) |dd| try shards.shardFiles(gpa, io, dd) else null;
        defer if (dfly_files) |df| shards.freeShardFiles(gpa, df);
        // held resident as read: ~190 GiB of untouched buffers invite the compressor, then jetsam kills the load
        m.resident = m.device.residencySet(files.len + (if (dfly_files) |df| df.len else 0) + (if (loop_dir != null) @as(usize, 36) else 0)) catch null;
        errdefer if (m.resident) |set| set.deinit();
        for (files) |path| {
            try m.checkpoint.addFile(m.device, path, "");
            if (m.resident) |set| {
                set.add(m.checkpoint.shards.items[m.checkpoint.shards.items.len - 1].buffer);
                set.commit();
                set.requestResidency();
            }
        }
        if (dfly_files) |df| {
            var dc = ckpt.Checkpoint.init(gpa);
            errdefer dc.deinit();
            for (df) |path| {
                try dc.addFile(m.device, path, "");
                if (m.resident) |set| {
                    set.add(dc.shards.items[dc.shards.items.len - 1].buffer);
                    set.commit();
                    set.requestResidency();
                }
            }
            m.dfly2_ckpt = dc;
        }
        // the DSpark head when asked for and no DFly2 override is active, else native DFly2-B6 sidecar
        m.order = m.device.event() catch null;
        m.order_at = 0;
        m.weights = try weights.load(&m.checkpoint, &m.config, drafts and dfly_dir == null and m.checkpoint.has("mtp.0.attn.wq_a.weight"));
        if (m.dfly2_ckpt) |*dc| {
            m.weights.dfly2 = try weights.loadDFly2(dc);
            std.log.info("deepseek_v41: loaded native DFly2-B6 drafter from {s}", .{dfly_dir.?});
        }
        if (loop_dir) |ld| {
            m.loop_adapter = try loop.LoopAdapter.load(gpa, io, m.device, ld, m.resident);
        }
        m.vision = try vision.load(&m.checkpoint, m.config.dense);
        const wq_b = m.weights.layers[0].attn.wq_b;
        // TF_DS_BF16: a prompt chunk's routed experts read their inputs as bf16, not rounded to int8 (before the load:
        // the kernels are built for one or the other)
        if (std.c.getenv("TF_DS_BF16") != null) kernels.int8_experts = false;
        if (std.c.getenv("TF_DS_WIDE") != null) kernels.int8_cols = 64;
        if (std.c.getenv("TF_DS_QG")) |v| kernels.int8_cols = if (std.mem.eql(u8, std.mem.span(v), "64")) 64 else 32;
        // TF_DS_FOLD=0|64|128|256: the fp4 experts' folded tiles off, or the columns a scale of x in them
        if (std.c.getenv("TF_DS_FOLD")) |v| kernels.fold_cols = switch (std.fmt.parseInt(u16, std.mem.span(v), 10) catch 256) {
            0 => 0,
            64 => 64,
            128 => 128,
            else => 256,
        };
        // a pack with the release's fp4 experts has no control whose prompt path it must match: its 8-bit dense
        // projections go on the int8 tiles and its prompt attention takes one probability part
        const free = for (m.config.experts) |w| {
            if (w.fp4) break true;
        } else false;
        kernels.int8_dense = free;
        kernels.attend_parts = if (free) 1 else 3;
        if (std.c.getenv("TF_DS_DENSE8")) |v| kernels.int8_dense = !std.mem.eql(u8, std.mem.span(v), "0");
        if (std.c.getenv("TF_DS_DENSE4")) |v| kernels.int8_dense4 = !std.mem.eql(u8, std.mem.span(v), "0");
        if (std.c.getenv("TF_DS_ATTEND_PARTS")) |v| kernels.attend_parts = std.math.clamp(std.fmt.parseInt(u8, std.mem.span(v), 10) catch 3, 1, 3);
        if (std.c.getenv("TF_DS_ATTEND_FAST")) |v| kernels.attend_fast = !std.mem.eql(u8, std.mem.span(v), "0");
        // the blocks' dense widths: the first layer's wq_b's, and another when a pack holds its projections at two
        const first: cfg.Width = .{ .bits = @intCast(wq_b.bits), .group = @intCast(wq_b.group) };
        var block_dense = [2]cfg.Width{ first, first };
        for (m.weights.layers) |l| {
            const wo_a = switch (l.attn.wo_a) {
                .affine => |x| x.one,
                .bf16 => wq_b,
            };
            for ([_]@TypeOf(wq_b){ l.attn.wq_a, l.attn.wq_b, l.attn.wkv, wo_a, l.attn.wo_b, l.moe.shared.w1, l.moe.shared.w2, l.moe.shared.w3 }) |w| {
                if (w.bits != first.bits or w.group != first.group) block_dense[1] = .{ .bits = @intCast(w.bits), .group = @intCast(w.group) };
            }
        }
        if (m.weights.dfly2) |df| {
            const dw = df.layers[0].attn.wq_b;
            if (dw.bits != first.bits or dw.group != first.group) block_dense[1] = .{ .bits = @intCast(dw.bits), .group = @intCast(dw.group) };
        }
        m.kernels = try kernels.load(m.device, &m.config, block_dense);
        errdefer m.kernels.deinit();
        const l0 = &m.weights.layers[0];
        try kernels.checkTwins(&m.kernels, m.device, &.{ l0.attn.wq_a, l0.attn.wq_b, l0.attn.wkv, l0.attn.wo_b, l0.moe.shared.w1, l0.moe.shared.w2, l0.moe.shared.w3, m.weights.head });
        // the 8-bit dense projections in the symmetric form (dense_pack.py --sym): the int8 tiles run their sums on
        if (m.kernels.nax_s8 != null) {
            const t0 = seconds();
            const marked = weights.markSym(&m.weights);
            if (marked[0] > 0) std.log.info("deepseek_v41: {d} of {d} 8-bit dense projections are in the symmetric form (found in {d:.1} s)", .{ marked[0], marked[1], seconds() - t0 });
        }
        // fp4 experts (the release's bytes): their scale bytes are the codes already; the table they name
        {
            var stacks: usize = 0;
            for (&m.weights.layers) |*l| for ([_]*row.Experts{ &l.moe.w1, &l.moe.w3, &l.moe.w2 }) |x| if (x.one.fp4) {
                x.table = try row.fp4Table(m.device);
                stacks += 1;
            };
            if (m.weights.stages) |*stages| for (stages) |*st| for ([_]*row.Experts{ &st.block.moe.w1, &st.block.moe.w3, &st.block.moe.w2 }) |x| if (x.one.fp4) {
                x.table = try row.fp4Table(m.device);
                stacks += 1;
            };
            if (m.weights.dfly2) |*df| for (&df.layers) |*dl| for ([_]*row.Experts{ &dl.moe.w1, &dl.moe.w3, &dl.moe.w2 }) |x| if (x.one.fp4) {
                x.table = try row.fp4Table(m.device);
                stacks += 1;
            };
            if (stacks > 0) std.log.info("deepseek_v41: {d} expert stacks hold the release's fp4 codes", .{stacks});
        }
        // their rows' least scales, for the folded tiles (TF_DS_FOLD_WIDE, a check: every expert takes the wide steps)
        if (m.kernels.nax_fp4f != null) {
            const t0 = seconds();
            const cpus = std.Thread.getCpuCount() catch 8;
            const all_wide = std.c.getenv("TF_DS_FOLD_WIDE") != null;
            var wide: usize = 0;
            var all: usize = 0;
            for (&m.weights.layers) |*l| for ([_]*row.Experts{ &l.moe.w1, &l.moe.w3, &l.moe.w2 }) |x| if (x.one.fp4) {
                wide += try row.foldBases(gpa, m.device, x, cpus, all_wide);
                all += x.experts;
            };
            if (m.weights.stages) |*stages| for (stages) |*st| for ([_]*row.Experts{ &st.block.moe.w1, &st.block.moe.w3, &st.block.moe.w2 }) |x| if (x.one.fp4) {
                wide += try row.foldBases(gpa, m.device, x, cpus, all_wide);
                all += x.experts;
            };
            if (m.weights.dfly2) |*df| for (&df.layers) |*dl| for ([_]*row.Experts{ &dl.moe.w1, &dl.moe.w3, &dl.moe.w2 }) |x| if (x.one.fp4) {
                wide += try row.foldBases(gpa, m.device, x, cpus, all_wide);
                all += x.experts;
            };
            std.log.info("deepseek_v41: the fp4 rows' least scales in {d:.1} s; {d} of {d} expert matrices hold a row over {d} octaves (their tiles scale each group)", .{ seconds() - t0, wide, all, row.fold_span });
        }
        // the routed experts' scales and biases as a byte a group (TF_DS_NO_CODED: as the checkpoint holds them)
        if (std.c.getenv("TF_DS_NO_CODED") == null) {
            const t0 = seconds();
            const cpus = std.Thread.getCpuCount() catch 8;
            var made: usize = 0;
            var bytes: usize = 0;
            var moes: [cfg.layers + cfg.stages]*weights.Moe = undefined;
            var nm: usize = 0;
            for (&m.weights.layers) |*l| {
                moes[nm] = &l.moe;
                nm += 1;
            }
            if (m.weights.stages) |*stages| for (stages) |*st| { // the DSpark stages' experts too
                moes[nm] = &st.block.moe;
                nm += 1;
            };
            for (moes[0..nm]) |mo| for ([_]*row.Experts{ &mo.w1, &mo.w3, &mo.w2 }) |x| {
                if (x.one.bits != 2 and x.one.bits != 3) continue;
                row.encodePairs(gpa, m.device, x, cpus) catch continue;
                if (x.codes) |cd| {
                    made += 1;
                    bytes += cd.length();
                }
            };
            std.log.info("deepseek_v41: {d} expert stacks' scales and biases coded a byte a group ({d:.1} GiB) in {d:.1} s", .{ made, @as(f64, @floatFromInt(bytes)) / (1 << 30), seconds() - t0 });
        }
        m.engram = try engram.Engram.open(gpa, io, dir, &m.config);
        errdefer m.engram.deinit();
        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        m.freq_plain = try m.device.buffer(32 * 4, opts);
        errdefer m.freq_plain.deinit();
        m.freq_compressed = try m.device.buffer(32 * 4, opts);
        frequencies(m.config.rope, false, m.freq_plain.slice(f32, 32));
        frequencies(m.config.rope, true, m.freq_compressed.slice(f32, 32));
        if (m.resident) |set| m.queue.addResidencySet(set);
        return m;
    }

    /// The frequency table a layer's queries and keys rotate by (layers 40.. are the draft stages, window-only).
    pub fn freq(m: *const Model, layer: usize) mtl.Buffer {
        return if (layer < cfg.layers and cfg.ratios[layer] != 0) m.freq_compressed else m.freq_plain;
    }

    pub fn deinit(m: *Model) void {
        for (&m.weights.layers) |*l| for ([_]*row.Experts{ &l.moe.w1, &l.moe.w3, &l.moe.w2 }) |x| {
            if (x.codes) |b| if (!x.one.fp4) b.deinit(); // fp4: the checkpoint's own bytes
            if (x.table) |b| b.deinit();
            if (x.fold) |b| b.deinit();
        };
        if (m.weights.stages) |*stages| for (stages) |*st| for ([_]*row.Experts{ &st.block.moe.w1, &st.block.moe.w3, &st.block.moe.w2 }) |x| {
            if (x.codes) |b| if (!x.one.fp4) b.deinit(); // fp4: the checkpoint's own bytes
            if (x.table) |b| b.deinit();
            if (x.fold) |b| b.deinit();
        };
        if (m.weights.dfly2) |*df| for (&df.layers) |*dl| for ([_]*row.Experts{ &dl.moe.w1, &dl.moe.w3, &dl.moe.w2 }) |x| {
            if (x.codes) |b| if (!x.one.fp4) b.deinit();
            if (x.table) |b| b.deinit();
            if (x.fold) |b| b.deinit();
        };
        if (m.resident) |set| {
            m.queue.removeResidencySet(set);
            set.deinit();
        }
        m.freq_plain.deinit();
        m.freq_compressed.deinit();
        m.engram.deinit();
        m.kernels.deinit();
        if (m.loop_adapter) |*la| la.deinit();
        if (m.dfly2_ckpt) |*dc| dc.deinit();
        m.checkpoint.deinit();
        m.queue.deinit();
        m.device.deinit();
        m.gpa.destroy(m);
    }
};

fn seconds() f64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(f64, @floatFromInt(ts.sec)) + @as(f64, @floatFromInt(ts.nsec)) / 1e9;
}

/// precompute_freqs_cis's 64-dim frequencies 1 / theta^(2i/64), with YaRN's ramp when `compressed`.
pub fn frequencies(r: cfg.Rope, compressed: bool, out: []f32) void {
    const dim: f64 = cfg.rope_dim;
    const base: f64 = if (compressed) r.compress_theta else r.theta;
    for (out, 0..) |*f, i| {
        const e: f64 = @as(f64, @floatFromInt(2 * i)) / dim;
        f.* = @floatCast(1.0 / std.math.pow(f64, base, e));
    }
    if (!compressed) return;
    const orig: f64 = @floatFromInt(r.original);
    const corrected = struct {
        fn at(rotations: f64, d: f64, o: f64, b: f64) f64 {
            return d * @log(o / (rotations * 2 * std.math.pi)) / (2 * @log(b));
        }
    }.at;
    const low = @max(@floor(corrected(r.beta_fast, dim, orig, base)), 0);
    const high = @min(@ceil(corrected(r.beta_slow, dim, orig, base)), dim - 1);
    for (out, 0..) |*f, i| {
        const ramp = std.math.clamp((@as(f64, @floatFromInt(i)) - low) / @max(high - low, 1e-3), 0, 1);
        const smooth = 1 - ramp;
        const v: f64 = f.*;
        f.* = @floatCast(v / r.factor * (1 - smooth) + v * smooth);
    }
}
