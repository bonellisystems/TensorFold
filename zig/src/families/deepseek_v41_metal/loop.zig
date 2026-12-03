//! Native Metal recurrent-depth loop adapter for DeepSeek-V4.1-Flash (sushi-dsv41-loop-v1 / R5-A).
//! Loads entry.safetensors, core/adapter.safetensors (L24..L35), and coda/adapter.safetensors (L36..L39)
//! directly in exact F32, runs WorkspaceEntry, LoopCD-Hidden, and 8-site stem LoRA.
const std = @import("std");
const mtl = @import("metal");
const ck = @import("../../core/checkpoint_metal.zig");
const c = @import("config.zig");
const wts = @import("weights.zig");
const Enc = @import("forward.zig").Enc;
const Buffer = mtl.Buffer;

pub const core_start: usize = 24;
pub const core_end: usize = 36; // exclusive -> 12 layers (24..35)
pub const core_layers: usize = core_end - core_start;
pub const coda_start: usize = 36;
pub const coda_layers: usize = c.layers - coda_start; // 4 layers (36..39)
pub const max_extra_passes: usize = 2; // supports depth up to 3 (pass 0, 1, 2)
pub const entry_rank: usize = 128;
pub const lora_rank: usize = 16;

pub const Entry = struct {
    gs: wts.Tensor, // f32 [4, 5120]
    gm: wts.Tensor, // f32 [4, 5120]
    a: wts.Tensor, // f32 [10240, 128]
    b: wts.Tensor, // f32 [128, 5120]
    is_zero: bool,
};

pub const Site = struct {
    a: wts.Tensor, // f32 [in, 16] or stacked [8, 4096, 16]
    b: wts.Tensor, // f32 [16, out] or stacked [8, 16, 1024]
};

pub const LayerLoRA = struct {
    wq_a: Site,
    wkv: Site,
    wq_b: Site,
    wo_a: Site, // stacked 8 groups
    wo_b: Site,
    w1: Site,
    w3: Site,
    w2: Site,
};

const LoraArgs = extern struct {
    k: i32,
    n: i32,
    groups: i32,
    rows: i32,
    k_splits: i32,
    scale: f32,
};

pub fn loraMidSlotBytes(max_rows: usize) usize {
    return @max(max_rows * c.o_groups * lora_rank, 65536) * 4;
}

fn loraKSplits(rows: usize, groups: usize) usize {
    if (groups == 1) {
        if (rows <= 8) return 32;
        if (rows <= 32) return 16;
        if (rows <= 128) return 8;
        if (rows <= 256) return 4;
        return 1;
    }
    if (rows <= 32) return 8;
    if (rows <= 128) return 2;
    return 1;
}

pub const LoopAdapter = struct {
    ckpt: ck.Checkpoint,
    woa_bufs: [32]Buffer, // 16 layers x {a, b} contiguous stacked buffers
    woa_count: usize = 0,
    depth: usize, // 1 = stock base, 2 = 1 loop pass, 3 = 2 loop passes
    trained_passes: usize, // typically 3 (entries p1, p2)
    omega: f32, // LoopCD-Hidden contrast (0.0 = off)
    lora_scale: f32,
    zeroed: bool,
    entries: [max_extra_passes]Entry,
    core: [core_layers]LayerLoRA,
    coda: [coda_layers]LayerLoRA,

    pub fn load(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, dir: []const u8, resident: ?mtl.ResidencySet) !LoopAdapter {
        // Parse loop.json
        const meta_path = try std.fs.path.join(gpa, &.{ dir, "loop.json" });
        defer gpa.free(meta_path);
        const meta_bytes = try std.Io.Dir.cwd().readFileAlloc(io, meta_path, gpa, .limited(1 << 20));
        defer gpa.free(meta_bytes);
        const parsed = try std.json.parseFromSlice(std.json.Value, gpa, meta_bytes, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.BadLoopConfig;
        const root = parsed.value.object;
        const fmt = root.get("format") orelse return error.BadLoopConfig;
        if (fmt != .string or !std.mem.eql(u8, fmt.string, "sushi-dsv41-loop-v1")) return error.UnsupportedLoopFormat;
        const passes_v = root.get("passes") orelse return error.BadLoopConfig;
        if (passes_v != .integer or passes_v.integer < 2 or passes_v.integer > 3) return error.UnsupportedLoopConfig;
        const trained_passes: usize = @intCast(passes_v.integer);
        const scale_v = root.get("lora_scale") orelse return error.BadLoopConfig;
        const lora_scale: f32 = switch (scale_v) {
            .float => |f| @floatCast(f),
            .integer => |i| @floatFromInt(i),
            else => return error.BadLoopConfig,
        };

        var depth: usize = 2;
        if (std.c.getenv("TF_DS_LOOP_DEPTH")) |v| {
            depth = std.math.clamp(std.fmt.parseInt(usize, std.mem.span(v), 10) catch 2, 1, max_extra_passes + 1);
        }
        var omega: f32 = 0.0;
        if (std.c.getenv("TF_DS_LOOP_CD_OMEGA")) |v| {
            omega = std.fmt.parseFloat(f32, std.mem.span(v)) catch 0.0;
        }
        const zeroed = if (std.c.getenv("TF_DS_LOOP_ZERO")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else false;

        var cp = ck.Checkpoint.init(gpa);
        errdefer cp.deinit();

        const p_entry = try std.fs.path.joinZ(gpa, &.{ dir, "entry.safetensors" });
        defer gpa.free(p_entry);
        const p_core = try std.fs.path.joinZ(gpa, &.{ dir, "core", "adapter.safetensors" });
        defer gpa.free(p_core);
        const p_coda = try std.fs.path.joinZ(gpa, &.{ dir, "coda", "adapter.safetensors" });
        defer gpa.free(p_coda);

        try cp.addFile(device, p_entry, "");
        try cp.addFile(device, p_core, "core.");
        try cp.addFile(device, p_coda, "coda.");

        if (resident) |set| {
            for (cp.shards.items) |sh| {
                set.add(sh.buffer);
            }
            set.commit();
            set.requestResidency();
        }

        var out: LoopAdapter = .{
            .ckpt = cp,
            .woa_bufs = undefined,
            .woa_count = 0,
            .depth = depth,
            .trained_passes = trained_passes,
            .omega = omega,
            .lora_scale = lora_scale,
            .zeroed = zeroed,
            .entries = undefined,
            .core = undefined,
            .coda = undefined,
        };
        errdefer for (out.woa_bufs[0..out.woa_count]) |b| b.deinit();

        for (0..max_extra_passes) |p_idx| {
            const slot = @min(p_idx + 1, trained_passes - 1);
            var b1: [32]u8 = undefined;
            var b2: [32]u8 = undefined;
            var b3: [32]u8 = undefined;
            var b4: [32]u8 = undefined;
            const gs = try expectF32(&out.ckpt, try std.fmt.bufPrint(&b1, "entry.p{d}.gs", .{slot}), &.{ c.hc, c.hidden });
            const gm = try expectF32(&out.ckpt, try std.fmt.bufPrint(&b2, "entry.p{d}.gm", .{slot}), &.{ c.hc, c.hidden });
            const a = try expectF32(&out.ckpt, try std.fmt.bufPrint(&b3, "entry.p{d}.a", .{slot}), &.{ 2 * c.hidden, entry_rank });
            const b = try expectF32(&out.ckpt, try std.fmt.bufPrint(&b4, "entry.p{d}.b", .{slot}), &.{ entry_rank, c.hidden });
            if (zeroed) {
                @memset((gs.buffer.contents() + gs.offset)[0 .. c.hc * c.hidden * 4], 0);
                @memset((gm.buffer.contents() + gm.offset)[0 .. c.hc * c.hidden * 4], 0);
            }
            const is_z = zeroed or (isAllZeroF32(gs, c.hc * c.hidden) and isAllZeroF32(gm, c.hc * c.hidden));
            out.entries[p_idx] = .{ .gs = gs, .gm = gm, .a = a, .b = b, .is_zero = is_z };
        }

        for (0..core_layers) |i| {
            out.core[i] = try loadLayer(&out, device, "core.", core_start + i, zeroed, resident);
        }
        for (0..coda_layers) |i| {
            out.coda[i] = try loadLayer(&out, device, "coda.", coda_start + i, zeroed, resident);
        }

        std.log.info("deepseek_v41: loaded native R5-A loop adapter from {s} (depth={d}, omega={d:.2}, scale={d:.1}, zeroed={})", .{ dir, depth, omega, lora_scale, zeroed });
        return out;
    }

    pub fn deinit(self: *LoopAdapter) void {
        for (self.woa_bufs[0..self.woa_count]) |b| b.deinit();
        self.ckpt.deinit();
    }

    pub fn active(self: *const LoopAdapter) bool {
        return self.depth > 1;
    }

    pub fn entryForPass(self: *const LoopAdapter, pass: usize) *const Entry {
        // pass >= 1 -> entry index min(pass - 1, trained_passes - 2)
        const idx = @min(pass - 1, self.trained_passes - 2);
        return &self.entries[idx];
    }
};

fn isAllZeroF32(t: wts.Tensor, count: usize) bool {
    const bytes = (t.buffer.contents() + t.offset)[0 .. count * 4];
    for (bytes) |b| if (b != 0) return false;
    return true;
}

fn expectF32(cp: *const ck.Checkpoint, name: []const u8, shape: []const usize) !wts.Tensor {
    const t = try cp.get(name);
    if (t.dtype != .f32 or t.rank != shape.len) {
        std.log.err("deepseek_v41 loop: unexpected tensor {s}", .{name});
        return error.UnexpectedLoopTensor;
    }
    for (shape, 0..) |want, i| if (t.shape[i] != want) {
        std.log.err("deepseek_v41 loop: shape mismatch on {s}", .{name});
        return error.UnexpectedLoopTensor;
    };
    return t;
}

fn loadSite(cp: *const ck.Checkpoint, pfx: []const u8, layer_id: usize, sub: []const u8, in_dim: usize, out_dim: usize, zeroed: bool) !Site {
    var ka: [128]u8 = undefined;
    var kb: [128]u8 = undefined;
    const a = try expectF32(cp, try std.fmt.bufPrint(&ka, "{s}blocks.{d}.{s}.lora_a", .{ pfx, layer_id, sub }), &.{ in_dim, lora_rank });
    const b = try expectF32(cp, try std.fmt.bufPrint(&kb, "{s}blocks.{d}.{s}.lora_b", .{ pfx, layer_id, sub }), &.{ lora_rank, out_dim });
    if (zeroed) {
        @memset((b.buffer.contents() + b.offset)[0 .. lora_rank * out_dim * 4], 0);
    }
    return .{ .a = a, .b = b };
}

fn loadLayer(out: *LoopAdapter, device: mtl.Device, pfx: []const u8, layer_id: usize, zeroed: bool, resident: ?mtl.ResidencySet) !LayerLoRA {
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const a_bytes = c.o_groups * c.group_in * lora_rank * 4;
    const b_bytes = c.o_groups * lora_rank * c.o_rank * 4;
    const woa_a_buf = try device.buffer(a_bytes, opts);
    errdefer woa_a_buf.deinit();
    const woa_b_buf = try device.buffer(b_bytes, opts);
    errdefer woa_b_buf.deinit();

    const group_a_bytes = c.group_in * lora_rank * 4;
    const group_b_bytes = lora_rank * c.o_rank * 4;
    for (0..c.o_groups) |g| {
        var ka: [128]u8 = undefined;
        var kb: [128]u8 = undefined;
        const ga = try expectF32(&out.ckpt, try std.fmt.bufPrint(&ka, "{s}blocks.{d}.attn.linears.wo_a.g{d}.lora_a", .{ pfx, layer_id, g }), &.{ c.group_in, lora_rank });
        const gb = try expectF32(&out.ckpt, try std.fmt.bufPrint(&kb, "{s}blocks.{d}.attn.linears.wo_a.g{d}.lora_b", .{ pfx, layer_id, g }), &.{ lora_rank, c.o_rank });
        @memcpy((woa_a_buf.contents() + g * group_a_bytes)[0..group_a_bytes], (ga.buffer.contents() + ga.offset)[0..group_a_bytes]);
        if (zeroed) {
            @memset((woa_b_buf.contents() + g * group_b_bytes)[0..group_b_bytes], 0);
        } else {
            @memcpy((woa_b_buf.contents() + g * group_b_bytes)[0..group_b_bytes], (gb.buffer.contents() + gb.offset)[0..group_b_bytes]);
        }
    }
    if (resident) |set| {
        set.add(woa_a_buf);
        set.add(woa_b_buf);
        set.commit();
        set.requestResidency();
    }
    out.woa_bufs[out.woa_count] = woa_a_buf;
    out.woa_bufs[out.woa_count + 1] = woa_b_buf;
    out.woa_count += 2;

    const woa_site: Site = .{
        .a = .{ .buffer = woa_a_buf, .offset = 0, .bytes = a_bytes, .dtype = .f32, .rank = 3, .shape = .{ c.o_groups, c.group_in, lora_rank, 1, 1 } },
        .b = .{ .buffer = woa_b_buf, .offset = 0, .bytes = b_bytes, .dtype = .f32, .rank = 3, .shape = .{ c.o_groups, lora_rank, c.o_rank, 1, 1 } },
    };

    return .{
        .wq_a = try loadSite(&out.ckpt, pfx, layer_id, "attn.linears.wq_a", c.hidden, c.q_rank, zeroed),
        .wkv = try loadSite(&out.ckpt, pfx, layer_id, "attn.linears.wkv", c.hidden, c.head_dim, zeroed),
        .wq_b = try loadSite(&out.ckpt, pfx, layer_id, "attn.linears.wq_b", c.q_rank, c.heads * c.head_dim, zeroed),
        .wo_a = woa_site,
        .wo_b = try loadSite(&out.ckpt, pfx, layer_id, "attn.linears.wo_b", c.o_groups * c.o_rank, c.hidden, zeroed),
        .w1 = try loadSite(&out.ckpt, pfx, layer_id, "ffn.shared_experts.w1", c.hidden, c.moe_inter, zeroed),
        .w3 = try loadSite(&out.ckpt, pfx, layer_id, "ffn.shared_experts.w3", c.hidden, c.moe_inter, zeroed),
        .w2 = try loadSite(&out.ckpt, pfx, layer_id, "ffn.shared_experts.w2", c.moe_inter, c.hidden, zeroed),
    };
}

/// Apply WorkspaceEntry in-place on `s.x` using saved `s.loop_anchor_x`.
pub fn applyEntry(x: Enc, entry: *const Entry) void {
    const s = x.s;
    const rows = x.rows;
    if (entry.is_zero) {
        // Bitwise short-circuit matching math_ops.entry_apply when gs == 0 and gm == 0
        x.pipe("ds_copy_rows");
        x.buf(s.loop_anchor_x.?, 0, 0);
        x.buf(s.x, 0, 1);
        x.args(@as(i32, c.hc * c.hidden), 2);
        x.threads(.{ c.hc * c.hidden, rows, 1 }, .{ 256, 1, 1 });
        return;
    }
    x.pipe("ds_loop_entry_stats");
    x.buf(s.x, 0, 0);
    x.buf(s.loop_anchor_x.?, 0, 1);
    x.buf(s.loop_stats.?, 0, 2);
    x.groups(.{ c.hc, rows, 1 }, .{ 256, 1, 1 });

    const total_idx: i32 = @intCast(rows * c.hc);
    const idx_tiles: usize = (rows * c.hc + 7) / 8;

    x.pipe("ds_loop_entry_a");
    x.buf(s.x, 0, 0);
    x.buf(s.loop_anchor_x.?, 0, 1);
    x.buf(s.loop_stats.?, 0, 2);
    x.tensor(entry.a, 3);
    x.buf(s.loop_entry_mid.?, 0, 4);
    x.args(total_idx, 5);
    x.groups(.{ entry_rank / 16, idx_tiles, 1 }, .{ 256, 1, 1 });

    x.pipe("ds_loop_entry_out");
    x.buf(s.x, 0, 0);
    x.buf(s.loop_anchor_x.?, 0, 1);
    x.buf(s.loop_stats.?, 0, 2);
    x.buf(s.loop_entry_mid.?, 0, 3);
    x.tensor(entry.b, 4);
    x.tensor(entry.gs, 5);
    x.tensor(entry.gm, 6);
    x.buf(s.x, 0, 7);
    x.args(total_idx, 8);
    x.groups(.{ (c.hidden + 63) / 64, idx_tiles, 1 }, .{ 64, 1, 1 });
}

/// Apply LoopCD-Hidden in-place on `s.x` against `s.loop_prev_x`.
pub fn applyLoopCd(x: Enc, omega: f32) void {
    const s = x.s;
    x.pipe("ds_loop_cd");
    x.buf(s.x, 0, 0);
    x.buf(s.loop_prev_x.?, 0, 1);
    x.args(omega, 2);
    x.groups(.{ c.hc, x.rows, 1 }, .{ 256, 1, 1 });
}

/// Stage A of stem LoRA: split-K 8-row-batched `X_f32 @ A -> loop_lora_mid[slot]`.
/// Independent of the base linear's output, so callers can overlap it via `x.with()`!
pub fn loraA(x: Enc, site: Site, in_buf: Buffer, slot: usize, rows: usize, k: usize, n: usize, groups: usize) void {
    const s = x.s;
    const ks = loraKSplits(rows, groups);
    const slot_off = slot * loraMidSlotBytes(s.rows);
    const args = LoraArgs{ .k = @intCast(k), .n = @intCast(n), .groups = @intCast(groups), .rows = @intCast(rows), .k_splits = @intCast(ks), .scale = 0.0 };
    x.pipe("ds_lora_a");
    x.buf(in_buf, 0, 0);
    x.tensor(site.a, 1);
    x.buf(s.loop_lora_mid.?, slot_off, 2);
    x.args(args, 3);
    x.groups(.{ ks, groups, (rows + 7) / 8 }, .{ 256, 1, 1 });
}

/// Stage B of stem LoRA: inline split-K reduce + 8-row-batched `MID @ B` added in bf16 to `out_buf`.
pub fn loraBAdd(x: Enc, site: Site, slot: usize, out_buf: Buffer, rows: usize, k: usize, n: usize, groups: usize, scale: f32) void {
    const s = x.s;
    const ks = loraKSplits(rows, groups);
    const slot_off = slot * loraMidSlotBytes(s.rows);
    const args = LoraArgs{ .k = @intCast(k), .n = @intCast(n), .groups = @intCast(groups), .rows = @intCast(rows), .k_splits = @intCast(ks), .scale = scale };
    x.pipe("ds_lora_b_add");
    x.buf(s.loop_lora_mid.?, slot_off, 0);
    x.tensor(site.b, 1);
    x.buf(out_buf, 0, 2);
    x.args(args, 3);
    x.groups(.{ (n + 63) / 64, groups, (rows + 7) / 8 }, .{ 64, 1, 1 });
}

/// Convenience sequential helper (calls loraA then loraBAdd on slot 0).
pub fn addLora(x: Enc, site: Site, in_buf: Buffer, out_buf: Buffer, rows: usize, k: usize, n: usize, groups: usize, scale: f32) void {
    loraA(x, site, in_buf, 0, rows, k, n, groups);
    loraBAdd(x, site, 0, out_buf, rows, k, n, groups, scale);
}
