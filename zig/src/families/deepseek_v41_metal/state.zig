//! A stream's caches (by position or group: dropping draft rows moves `len`) and a forward's scratch.
const std = @import("std");
const mtl = @import("metal");
const c = @import("config.zig");
const loop_mod = @import("loop.zig");
const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;

/// Window ring rows a layer: the 128-key window behind the longest call's rows.
pub const ring = 4096;
/// Rows a single-stream forward takes at most (a prompt chunk).
pub const max_rows = ring - c.window;
/// Total rows a multi-prompt burst (`manyPrompts`) takes in one pass across streams.
pub const max_batch_rows = 8192;
/// Temporary window ring in Scratch (`prefill_win`) for large single-stream `runEncoder` prefill chunks.
pub const prefill_ring = max_batch_rows + 2 * c.window; // 8448 (8.25 MiB)
/// Single-stream `runEncoder` chunk cap (8192 = 8 * 1024; exact 128.0 mean rows/expert = 100% BM=128 tile fill!).
pub const max_enc_rows = max_batch_rows;
/// Compressed picks a row: the indexer's top-k.
pub const picks = c.index_topk;
/// Rows that take the split attention (decode, windows, drafts), and its 16-key chunks a row.
pub const split_rows = 16;
/// Rows whose split attention partials the scratch holds side by side (several streams' windows, encoded together).
pub const split_cap = 512;
pub const split_chunks = (c.window + picks + c.dfly_block + 15) / 16;
/// Routed slots a threadgroup of the prompt chunk's expert sort takes (v41_moe.metal's SORT_BLOCK).
pub const sort_block = 256;
/// Scores a prompt call's indexer holds at once (bf16), in bytes: rows are taken in slices of this many keys' worth.
pub const score_budget = 768 << 20;
/// A wide round's projections in depth stretches: the stretches' fp32 sums, two projections' side by side (bytes).
pub const parts_bytes = 256 << 20;

/// The first decoder layer: the last KV source. Layers from here on hold only their window keys (the compressed keys
/// they read are this layer's, made from its inputs), so a prompt pass needs them over a tail of its rows alone.
pub const dec_first = c.kv_sources[c.kv_sources.len - 1];
comptime {
    for (c.engram_layers) |l| std.debug.assert(l < dec_first);
    std.debug.assert(c.candidate_source >= dec_first);
    std.debug.assert(tailRows(dec_first) <= max_rows);
}

/// The rows before a prompt pass's end that layer `layer` (a decoder layer) takes for the last row's logits and every
/// later layer's last 128 window keys to be whole: a row's window reaches 127 rows back in its layer's inputs, so
/// each layer needs 127 rows more than the one above it, the last layer the window itself.
pub fn tailRows(layer: usize) usize {
    return (c.window - 1) * (c.layers - layer) + 1;
}

/// A prompt pass's inputs to layer `dec_first` by position (rings, as the windows): the four streams (bf16
/// [ring, 4, 5120]) and the collapse carried into the layer (f32 [ring, 4]). `runTail` takes its rows from here.
pub const Carry = struct {
    memory: Storage,
    x: mtl.Buffer,
    pre: mtl.Buffer,

    pub fn init(gpa: std.mem.Allocator, device: mtl.Device) !Carry {
        var out: Carry = .{ .memory = .{ .gpa = gpa, .device = device }, .x = undefined, .pre = undefined };
        errdefer out.memory.deinit();
        out.x = try out.memory.alloc(ring * c.hc * c.hidden * 2);
        out.pre = try out.memory.alloc(ring * c.hc * 4);
        return out;
    }

    pub fn deinit(self: *Carry) void {
        self.memory.deinit();
    }
};

pub const Storage = struct {
    gpa: std.mem.Allocator,
    device: mtl.Device,
    buffers: std.ArrayList(mtl.Buffer) = .empty,

    pub fn alloc(self: *Storage, bytes: usize) !mtl.Buffer {
        const b = try self.device.buffer(@max(bytes, 16), opts);
        errdefer b.deinit();
        try self.buffers.append(self.gpa, b);
        return b;
    }

    pub fn deinit(self: *Storage) void {
        for (self.buffers.items) |b| b.deinit();
        self.buffers.deinit(self.gpa);
    }
};

/// A KV source's compressed latents (bf16 [groups, 512], RoPE'd and fp4-rounded) and index keys (bf16 [groups, 128]).
pub const Source = struct { latents: mtl.Buffer, keys: mtl.Buffer, groups: usize };

pub const Cache = struct {
    gpa: std.mem.Allocator,
    memory: Storage,
    capacity: usize,
    len: usize = 0,
    /// Each layer's window keys (bf16 [ring, 512] by position).
    windows: [c.layers]mtl.Buffer,
    sources: [c.kv_sources.len]Source,
    /// The ratio-2 sources' projections (f32 [ring, 512] by position), pooled once a pair completes.
    proj_kv: [c.kv_sources.len]?mtl.Buffer,
    proj_score: [c.kv_sources.len]?mtl.Buffer,
    /// Compressed token ids by position, for the engram hashes.
    engram_ids: std.ArrayList(i32) = .empty,
    /// Raw token history by position (for TF_DS_RELAX anti-repetition guard).
    emitted: std.ArrayList(u32) = .empty,
    /// True once DSML token 128825 enters this turn's output (forces exact MoE + exact argmax inside tool blocks).
    in_dsml: bool = false,
    logits: mtl.Buffer,
    /// With the DSpark head: each stage's window keys of the target's positions (bf16 [ring, 512] by position).
    stage_rings: ?[c.stages]mtl.Buffer = null,
    /// With the DFly2-B6 head: last accepted token's target sparse picks at layers [28, 32, 36] (i32 [512] each)
    /// and its final-normed target hidden state (bf16 [5120]). Zero KV rings!
    dfly_picks: ?[c.stages]mtl.Buffer = null,
    dfly_hidden: ?mtl.Buffer = null,
    /// With R5-A recurrent loop adapter (depth > 1): isolated per-pass 128-tok SWA rings for core layers 24..35.
    loop_extra_passes: usize = 0,
    loop_windows: [loop_mod.max_extra_passes]?[loop_mod.core_layers]mtl.Buffer = @splat(null),
    /// Where the last call started, its rows and its first scratch row (a window's keep takes back to a prefix).
    last_start: usize = 0,
    last_rows: usize = 0,
    last_r0: usize = 0,
    /// The drafts held for the next window (the head's greedy chain).
    held: [c.draft_rows]u32 = @splat(0),
    held_n: usize = 0,
    /// The head's probability for each held draft (its softmax at the pick), and the last window's.
    held_p: [c.draft_rows]f32 = @splat(0),
    /// The held drafts the last pass really drafted (a five-row pass leaves the rest of a longer hold without a chance).
    drafted: usize = 0,
    win_p: [c.draft_rows]f32 = @splat(0),
    win_n: usize = 0,

    pub fn init(gpa: std.mem.Allocator, device: mtl.Device, capacity: usize) !Cache {
        return initWith(gpa, device, capacity, false);
    }

    /// `drafts`: the DSpark head's rings.
    pub fn initWith(gpa: std.mem.Allocator, device: mtl.Device, capacity: usize, drafts: bool) !Cache {
        return initDraftMode(gpa, device, capacity, drafts, false);
    }

    /// `dfly2`: zero stage rings, tiny 16 KiB DFly2 picks+hidden capture buffers instead.
    pub fn initDraftMode(gpa: std.mem.Allocator, device: mtl.Device, capacity: usize, drafts: bool, dfly2: bool) !Cache {
        return initFull(gpa, device, capacity, drafts, dfly2, 1);
    }

    pub fn initFull(gpa: std.mem.Allocator, device: mtl.Device, capacity: usize, drafts: bool, dfly2: bool, loop_depth: usize) !Cache {
        var out: Cache = .{ .gpa = gpa, .memory = .{ .gpa = gpa, .device = device }, .capacity = capacity, .windows = undefined, .sources = undefined, .proj_kv = @splat(null), .proj_score = @splat(null), .logits = undefined };
        errdefer out.memory.deinit();
        out.logits = try out.memory.alloc(c.vocab * 2);
        for (&out.windows) |*w| w.* = try out.memory.alloc(ring * c.head_dim * 2);
        const extra = if (loop_depth > 1) @min(loop_depth - 1, loop_mod.max_extra_passes) else 0;
        out.loop_extra_passes = extra;
        for (0..extra) |p| {
            var lw: [loop_mod.core_layers]mtl.Buffer = undefined;
            for (&lw) |*w| w.* = try out.memory.alloc(ring * c.head_dim * 2);
            out.loop_windows[p] = lw;
        }
        for (&out.sources, c.kv_sources, 0..) |*s, layer, i| {
            const groups = capacity / c.ratios[layer] + 1;
            s.* = .{ .latents = try out.memory.alloc(groups * c.head_dim * 2), .keys = try out.memory.alloc(groups * c.index_dim * 2), .groups = groups };
            if (c.ratios[layer] > 1) {
                out.proj_kv[i] = try out.memory.alloc(ring * c.head_dim * 4);
                out.proj_score[i] = try out.memory.alloc(ring * c.head_dim * 4);
            }
        }
        try out.engram_ids.ensureTotalCapacity(gpa, capacity);
        try out.emitted.ensureTotalCapacity(gpa, capacity);
        if (dfly2) {
            var dp: [c.stages]mtl.Buffer = undefined;
            for (&dp) |*p| {
                p.* = try out.memory.alloc(picks * 4);
                @memset(p.slice(i32, picks), -1);
            }
            out.dfly_picks = dp;
            out.dfly_hidden = try out.memory.alloc(c.hidden * 2);
            @memset(out.dfly_hidden.?.slice(u16, c.hidden), 0);
        } else if (drafts) {
            var rings: [c.stages]mtl.Buffer = undefined;
            for (&rings) |*r| r.* = try out.memory.alloc(ring * c.head_dim * 2);
            out.stage_rings = rings;
        }
        return out;
    }

    pub fn windowFor(self: *const Cache, layer: usize, loop_pass: usize) mtl.Buffer {
        if (loop_pass > 0 and layer >= loop_mod.core_start and layer < loop_mod.core_end) {
            return self.loop_windows[loop_pass - 1].?[layer - loop_mod.core_start];
        }
        return self.windows[layer];
    }

    pub fn deinit(self: *Cache) void {
        self.emitted.deinit(self.gpa);
        self.engram_ids.deinit(self.gpa);
        self.memory.deinit();
    }
};

/// A prompt chunk whose engram rows were gathered ahead: its cache and rows, its tokens' hash, the set holding them.
pub const Prepared = struct { cache: *Cache, base: usize, n: usize, hash: u64, set: u8 };

pub const Scratch = struct {
    memory: Storage,
    rows: usize,
    /// Logit rows held by `logits` (`<= rows`: `.all` decode windows & `.lasts` bursts need far fewer than `max_batch_rows`).
    logit_rows: usize,
    /// The bytes of `scores`: score_budget, or 0 in the draft head's scratch (it runs no indexer).
    score_bytes: usize,
    ids: mtl.Buffer,
    pos: mtl.Buffer,
    x: mtl.Buffer, // the streams, bf16 [rows, 4, 5120]
    x2: mtl.Buffer, // the other streams buffer: a fused expand writes it, then the two swap
    normed: mtl.Buffer,
    branch: mtl.Buffer,
    pre: [2]mtl.Buffer, // f32 [rows, 4]: the carried collapse, and this boundary's
    post: mtl.Buffer,
    comb: mtl.Buffer,
    hc_part: mtl.Buffer, // f32 [rows, 20 slices, 25]: a boundary's partial mix sums
    qr: mtl.Buffer,
    q: mtl.Buffer,
    kv: mtl.Buffer,
    prefill_win: mtl.Buffer, // bf16 [prefill_ring, 512] (8 MiB): temp window ring for >max_rows runEncoder chunks
    o: mtl.Buffer,
    oa: mtl.Buffer,
    cproj: mtl.Buffer, // f32 [rows, 512]
    cscore: mtl.Buffer,
    latent: mtl.Buffer, // bf16 [rows, 512]
    iq: mtl.Buffer,
    iw: mtl.Buffer,
    ik: mtl.Buffer,
    scores: mtl.Buffer, // bf16, a slice of rows by the keys they score
    /// Split attention's chunk partials for up to `split_rows` rows: outputs f32 [rows, 64, chunks, 512], (max, sum).
    attn_po: mtl.Buffer,
    attn_ml: mtl.Buffer,
    blocks: mtl.Buffer, // f32: the slice's block maxima, a row's 8-key blocks together
    keep: mtl.Buffer, // i32 [rows, 2048]: the candidate blocks, in order
    picks: mtl.Buffer, // i32 [rows, 512]
    router: mtl.Buffer,
    route_pick: mtl.Buffer,
    /// The shared expert's own gate, up and activation rows (bf16 [rows, 2304]) when it runs beside the routed ones.
    sh_gate: mtl.Buffer,
    sh_up: mtl.Buffer,
    sh_act: mtl.Buffer,
    /// u32 [rows * 8]: slot i's wo_a group (i % 8), the decode path's expert ids for the stacked wo_a.
    wo_ids: mtl.Buffer,
    route_weight: mtl.Buffer,
    route_rank: mtl.Buffer, // a re-routed round: each row's first 16 experts by rank, and their scores
    route_score: mtl.Buffer,
    /// u32: a window's routed slots grouped by expert (v41_moe.metal's ds_group_units; core/row_projection's units).
    units: mtl.Buffer,
    gate: mtl.Buffer,
    up: mtl.Buffer,
    act: mtl.Buffer,
    experts: mtl.Buffer,
    shared: mtl.Buffer,
    /// A chunk's slots sorted by expert: offsets, order, weights, each block's counts, the tensor units' group sums.
    offs: mtl.Buffer,
    order: mtl.Buffer,
    wsort: mtl.Buffer,
    counts: mtl.Buffer,
    sums: mtl.Buffer,
    /// The int8 experts' x (tokens by hidden or slots by moe_inter) and its fp32 scales a 32 columns; empty when off.
    xq: mtl.Buffer,
    xa: mtl.Buffer,
    /// The int8 dense projections' x (two projections' side by side: [2][rows, 8 x 4096] at most) and its fp32
    /// scales a 64 columns; empty when off (kernels.int8_dense).
    dq: mtl.Buffer,
    da: mtl.Buffer,
    /// bf16 [rows, 24 x 256] a layer, filled on the host: two sets, so a chunk's gather overlaps the chunk before.
    engram_rows: [2][c.engram_layers.len]mtl.Buffer,
    /// The set this call's rows read.
    engram_set: u8,
    /// A chunk gathered ahead into the other set (forward.runChunk), or null.
    prepared: ?Prepared,
    /// Groups this call completes, a buffer a source (host-written as it encodes): positions, cache rows, stream ids.
    gpos: [c.kv_sources.len]mtl.Buffer,
    gidx: [c.kv_sources.len]mtl.Buffer,
    gseg: [c.kv_sources.len]mtl.Buffer,
    /// Stream index (u8) for each scratch row, filled once per multi-stream forward or draft round.
    row_seg: mtl.Buffer,
    /// Per-layer batched attention segment descriptors ([c.layers][max_segs]AttnBatchSeg, 32 B each).
    attn_segs: mtl.Buffer,
    engram_kv: mtl.Buffer,
    logits: mtl.Buffer,
    /// DSpark: target layers' stream means and conditioning rows; a draft call's ids, own-key picks, argmax parts.
    mh: mtl.Buffer,
    /// Each row's image flag (i32: an image span's row) and code (forward.Vis).
    img: mtl.Buffer,
    img_code: mtl.Buffer,
    mainx: mtl.Buffer,
    draft_ids: mtl.Buffer,
    draft_picks: mtl.Buffer,
    draft_picks5: mtl.Buffer, // the same for a pass of the block's five rows
    markov_part: mtl.Buffer,
    markov_sum: mtl.Buffer,
    draft_probs: mtl.Buffer,
    /// Depth stretches' sums (forward.Enc.linear in a wide round), fp32.
    parts: mtl.Buffer,
    /// The expert gathers' threadgroup counts (ds_sort_scan writes them: two indirect dispatches' arguments).
    tile_counts: mtl.Buffer,
    argmax: mtl.Buffer, // each row's greatest logit's index after a forward with every row's head (~0: the host reads the row)
    /// Target scratch capture of layers [28, 32, 36] sparse picks across decode windows (i32 [logit_rows, 512]).
    dfly_picks_win: [c.stages]mtl.Buffer,
    /// Draft scratch working buffers for DFly2-B6 (allocated when score_bytes == 0; empty on target scratch).
    dfly_mtp_in: mtl.Buffer,
    dfly_htarget: mtl.Buffer,
    dfly_valid: mtl.Buffer,
    dfly_h_out: mtl.Buffer,
    dfly_h_norm: mtl.Buffer,
    dfly_h_slots: mtl.Buffer,
    dfly_e_norm: mtl.Buffer,
    dfly_gate_h: mtl.Buffer,
    dfly_gate_e: mtl.Buffer,
    dfly_up_h: mtl.Buffer,
    dfly_up_e: mtl.Buffer,
    dfly_down: mtl.Buffer,
    dfly_qin_h: mtl.Buffer,
    dfly_qin_e: mtl.Buffer,
    dfly_kvin_h: mtl.Buffer,
    dfly_kvin_e: mtl.Buffer,
    dfly_bkeys: mtl.Buffer,
    dfly_bgate_h: mtl.Buffer,
    dfly_bgate_e: mtl.Buffer,
    dfly_prev_ids: mtl.Buffer,
    dfly_slot_pos: mtl.Buffer,
    dfly_segs: mtl.Buffer,
    /// Recurrent loop adapter scratch buffers (allocated only when loop_active is true).
    loop_anchor_x: ?mtl.Buffer = null,
    loop_anchor_pre: ?mtl.Buffer = null,
    loop_prev_x: ?mtl.Buffer = null,
    loop_stats: ?mtl.Buffer = null,
    loop_entry_mid: ?mtl.Buffer = null,
    loop_lora_mid: ?mtl.Buffer = null,

    pub fn init(gpa: std.mem.Allocator, device: mtl.Device, rows: usize) !Scratch {
        return initScored(gpa, device, rows, score_budget, false);
    }

    pub fn initLoop(gpa: std.mem.Allocator, device: mtl.Device, rows: usize, loop_active: bool) !Scratch {
        return initScored(gpa, device, rows, score_budget, loop_active);
    }

    /// The draft head's scratch: its stage attention reads fixed picks, so no index scores.
    pub fn initDraft(gpa: std.mem.Allocator, device: mtl.Device, rows: usize) !Scratch {
        return initScored(gpa, device, rows, 0, false);
    }

    fn initScored(gpa: std.mem.Allocator, device: mtl.Device, rows: usize, score_bytes: usize, loop_active: bool) !Scratch {
        var out: Scratch = undefined;
        out.memory = .{ .gpa = gpa, .device = device };
        errdefer out.memory.deinit();
        out.rows = rows;
        out.logit_rows = @min(rows, max_rows);
        out.score_bytes = score_bytes;
        const m = &out.memory;
        const slots = rows * c.topk;
        out.ids = try m.alloc(rows * 4);
        out.pos = try m.alloc(rows * 4);
        out.x = try m.alloc(rows * c.hc * c.hidden * 2);
        out.x2 = try m.alloc(rows * c.hc * c.hidden * 2);
        out.normed = try m.alloc(rows * c.hidden * 2);
        out.branch = try m.alloc(rows * c.hidden * 2);
        for (&out.pre) |*p| p.* = try m.alloc(rows * c.hc * 4);
        out.post = try m.alloc(rows * c.hc * 4);
        out.comb = try m.alloc(rows * c.hc * c.hc * 4);
        out.hc_part = try m.alloc(rows * (c.hc * c.hidden / 1024) * (c.hc_mix + 1) * 4);
        out.qr = try m.alloc(rows * c.q_rank * 2);
        out.q = try m.alloc(rows * c.heads * c.head_dim * 2);
        out.kv = try m.alloc(rows * c.head_dim * 2);
        out.prefill_win = try m.alloc(if (rows > max_rows) prefill_ring * c.head_dim * 2 else 0);
        out.o = try m.alloc(rows * c.heads * c.head_dim * 2);
        out.oa = try m.alloc(rows * c.o_groups * c.o_rank * 2);
        out.cproj = try m.alloc(rows * c.head_dim * 4);
        out.cscore = try m.alloc(rows * c.head_dim * 4);
        out.latent = try m.alloc(rows * c.head_dim * 2);
        out.iq = try m.alloc(rows * c.index_heads * c.index_dim * 2);
        out.iw = try m.alloc(rows * c.index_heads * 2);
        out.ik = try m.alloc(rows * c.index_dim * 2);
        out.scores = try m.alloc(score_bytes);
        out.attn_po = try m.alloc(@min(rows, split_cap) * @as(usize, c.heads) * split_chunks * c.head_dim * 4);
        out.attn_ml = try m.alloc(@min(rows, split_cap) * @as(usize, c.heads) * split_chunks * 8);
        out.blocks = try m.alloc(if (score_bytes == 0) 0 else score_bytes / 4 + rows * 4); // rows by keys / 8 + 1
        out.keep = try m.alloc(rows * c.candidate_blocks * 4);
        out.picks = try m.alloc(rows * picks * 4);
        out.router = try m.alloc(rows * c.experts * 4);
        out.route_pick = try m.alloc(slots * 4);
        out.sh_gate = try m.alloc(rows * c.moe_inter * 2);
        out.sh_up = try m.alloc(rows * c.moe_inter * 2);
        out.sh_act = try m.alloc(rows * c.moe_inter * 2);
        out.wo_ids = try m.alloc(rows * c.o_groups * 4);
        for (out.wo_ids.slice(u32, rows * c.o_groups), 0..) |*v, i| v.* = @intCast(i % c.o_groups);
        out.route_weight = try m.alloc(slots * 4);
        out.route_rank = try m.alloc(rows * 24 * 4);
        out.route_score = try m.alloc(rows * 24 * 4);
        out.units = try m.alloc(@import("m5_row_projection.zig").unitsWords(slots) * 4);
        out.gate = try m.alloc(slots * c.moe_inter * 2);
        out.up = try m.alloc(slots * c.moe_inter * 2);
        out.act = try m.alloc(slots * c.moe_inter * 2);
        out.experts = try m.alloc(slots * c.hidden * 2);
        out.shared = try m.alloc(rows * c.hidden * 2);
        out.offs = try m.alloc((c.experts + 1) * 4);
        out.order = try m.alloc(slots * 4);
        out.wsort = try m.alloc(slots * 4);
        out.counts = try m.alloc((slots + sort_block - 1) / sort_block * c.experts * 4);
        out.sums = try m.alloc(@max(rows * (c.heads * c.head_dim) / 64, slots * c.hidden / 64) * 4);
        const quantized: usize = if (@import("kernels.zig").int8_experts) @max(rows * c.hidden, slots * c.moe_inter) else 0;
        out.xq = try m.alloc(quantized);
        out.xa = try m.alloc(quantized / 32 * 4);
        const dense_q: usize = if (@import("kernels.zig").int8_dense or @import("kernels.zig").int8_dense4) 2 * rows * c.o_groups * c.group_in else 0;
        out.dq = try m.alloc(dense_q);
        out.da = try m.alloc(dense_q / 64 * 4);
        for (&out.engram_rows) |*set| for (set) |*b| {
            b.* = try m.alloc(rows * c.engram_cols * c.engram_dim * 2);
        };
        out.engram_set = 0;
        out.prepared = null;
        for (&out.gpos, &out.gidx, &out.gseg) |*p, *g, *gs| {
            p.* = try m.alloc(rows * 4);
            g.* = try m.alloc(rows * 4);
            gs.* = try m.alloc(rows);
        }
        out.row_seg = try m.alloc(rows);
        out.attn_segs = try m.alloc((c.layers + loop_mod.max_extra_passes * loop_mod.core_layers) * @import("forward.zig").max_segs * 32);
        out.engram_kv = try m.alloc(rows * (c.hc + 1) * c.hidden * 2);
        out.logits = try m.alloc(out.logit_rows * c.vocab * 2);
        out.mh = try m.alloc(rows * c.draft_targets.len * c.hidden * 2);
        out.img = try m.alloc(rows * 4);
        out.img_code = try m.alloc(rows * 4);
        out.mainx = try m.alloc(rows * c.hidden * 2);
        // a draft round's streams, five rows each: their ids, own-key picks and argmax parts side by side
        const dstreams = @max(1, rows / c.draft_rows);
        out.draft_ids = try m.alloc(dstreams * (c.draft_rows + 1) * 4);
        out.draft_picks = try m.alloc(@max(rows, c.draft_rows) * c.draft_rows * 4);
        for (out.draft_picks.slice(i32, @max(rows, c.draft_rows) * c.draft_rows), 0..) |*v, i| v.* = @intCast(i % c.draft_rows);
        out.draft_picks5 = try m.alloc(@max(rows, c.draft_block) * c.draft_block * 4);
        for (out.draft_picks5.slice(i32, @max(rows, c.draft_block) * c.draft_block), 0..) |*v, i| v.* = @intCast(i % c.draft_block);
        out.markov_part = try m.alloc(dstreams * ((c.vocab + 255) / 256) * 8);
        out.markov_sum = try m.alloc(dstreams * ((c.vocab + 255) / 256) * 4);
        out.draft_probs = try m.alloc(dstreams * 8 * 4);
        out.parts = try m.alloc(parts_bytes);
        out.tile_counts = try m.alloc(64);
        out.argmax = try m.alloc(rows * 4);
        const cap_rows: usize = if (score_bytes > 0) out.logit_rows else 0;
        for (&out.dfly_picks_win) |*b| b.* = try m.alloc(cap_rows * picks * 4);
        const df_s: usize = if (score_bytes == 0) dstreams else 0;
        out.dfly_mtp_in = try m.alloc(df_s * 2 * c.hidden * 2);
        out.dfly_htarget = try m.alloc(df_s * c.hidden * 2);
        out.dfly_valid = try m.alloc(df_s * 4);
        out.dfly_h_out = try m.alloc(df_s * c.dfly_block * c.hidden * 2);
        out.dfly_h_norm = try m.alloc(df_s * c.dfly_block * c.hidden * 2);
        out.dfly_h_slots = try m.alloc(df_s * c.dfly_drafts * c.hidden * 2);
        out.dfly_e_norm = try m.alloc(df_s * c.hidden * 2);
        out.dfly_gate_h = try m.alloc(df_s * c.dfly_drafts * c.hidden * 2);
        out.dfly_gate_e = try m.alloc(df_s * c.hidden * 2);
        out.dfly_up_h = try m.alloc(df_s * c.dfly_drafts * c.hidden * 2);
        out.dfly_up_e = try m.alloc(df_s * c.hidden * 2);
        out.dfly_down = try m.alloc(df_s * c.hidden * 2);
        out.dfly_qin_h = try m.alloc(df_s * c.dfly_drafts * c.q_rank * 2);
        out.dfly_qin_e = try m.alloc(df_s * c.q_rank * 2);
        out.dfly_kvin_h = try m.alloc(df_s * c.dfly_block * c.head_dim * 2);
        out.dfly_kvin_e = try m.alloc(df_s * c.head_dim * 2);
        out.dfly_bkeys = try m.alloc(df_s * c.dfly_block * c.head_dim * 2);
        out.dfly_bgate_h = try m.alloc(df_s * c.dfly_drafts * c.heads * 4);
        out.dfly_bgate_e = try m.alloc(df_s * c.heads * 4);
        out.dfly_prev_ids = try m.alloc(df_s * 4);
        out.dfly_slot_pos = try m.alloc(df_s * c.dfly_block * 4);
        out.dfly_segs = try m.alloc(if (df_s > 0) (c.stages + 1) * @import("forward.zig").max_segs * 32 else 0);
        if (loop_active) {
            out.loop_anchor_x = try m.alloc(rows * c.hc * c.hidden * 2);
            out.loop_anchor_pre = try m.alloc(rows * c.hc * 4);
            out.loop_prev_x = try m.alloc(rows * c.hc * c.hidden * 2);
            out.loop_stats = try m.alloc(rows * c.hc * 16);
            out.loop_entry_mid = try m.alloc(rows * c.hc * loop_mod.entry_rank * 4);
            // 2 slots for concurrent paired LoRA (wq_a+wkv, w1+w3), sized for split-K partials.
            out.loop_lora_mid = try m.alloc(2 * loop_mod.loraMidSlotBytes(rows));
        } else {
            out.loop_anchor_x = null;
            out.loop_anchor_pre = null;
            out.loop_prev_x = null;
            out.loop_stats = null;
            out.loop_entry_mid = null;
            out.loop_lora_mid = null;
        }
        return out;
    }

    pub fn deinit(self: *Scratch) void {
        self.memory.deinit();
    }
};
