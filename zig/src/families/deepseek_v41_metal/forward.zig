//! One stream's rows through the backbone in one command buffer, with the caches DeepSeek's decode keeps.
const std = @import("std");
const mtl = @import("metal");
const Model = @import("model.zig").Model;
const st = @import("state.zig");
const wts = @import("weights.zig");
const c = @import("config.zig");
const row = @import("m5_row_projection.zig");
const am = @import("m5_affine_mm.zig");
const idx = @import("index.zig");
const ffn = @import("moe.zig");
const dspark = @import("draft.zig");
const dfly2 = @import("dfly2.zig");
const layer = @import("layer.zig");
const loop = @import("loop.zig");
const kern = @import("kernels.zig");
const ahead = @import("ahead.zig");
const Buffer = mtl.Buffer;

/// `lasts`: each stream's last row (several prompts in one pass), stream i's logits at scratch row i.
pub const Head = enum { last, all, none, lasts };

pub const DraftSeg = dspark.DraftSeg;

/// One draft round: native DFly2-B6 when loaded (`TF_DS_DFLY2`), else DSpark.
pub fn draft(m: *Model, ds: *st.Scratch, cache: *st.Cache, token: u32, at: usize, out: *[c.draft_rows]u32, n: usize) !void {
    if (m.weights.dfly2 != null) return dfly2.draftMany(m, ds, &.{.{ .cache = cache, .token = token, .at = at, .out = out }});
    return dspark.draft(m, ds, cache, token, at, out, n);
}

pub fn draftMany(m: *Model, ds: *st.Scratch, reqs: []const DraftSeg, n: usize) !void {
    if (m.weights.dfly2 != null) return dfly2.draftMany(m, ds, reqs);
    return dspark.draftMany(m, ds, reqs, n);
}

/// Per-layer outputs a check reads back (the streams after each block), or null.
pub const Dump = struct { layers: []Buffer };

/// A prompt's image spans: each position's code (-1 text, an aligner row, -2/-3/-4 start/end/break), their rows.
pub const Vis = struct {
    codes: []const i32,
    rows: Buffer,

    pub fn code(v: ?*const Vis, pos: usize) i32 {
        const x = v orelse return -1;
        return if (pos < x.codes.len) x.codes[pos] else -1;
    }
};

const HcArgs = extern struct { eps: f32, hc_eps: f32, iters: i32 };
const RowsArgs = extern struct { n: i32, x_stride: i32, y_stride: i32, eps: f32 };
pub const GemvArgs = extern struct { rows: i32, n: i32, k: i32, group_n: i32, x_stride: i32, y_stride: i32 };
const RopeArgs = extern struct { heads: i32, stride: i32, offset: i32, inverse: i32 };
const CopyArgs = extern struct { width: i32, ring: i32 };
const RingCopyArgs = extern struct { start_pos: i32, count: i32, src_ring: i32, dst_ring: i32 };
const AttnArgs = extern struct { first_pos: i32, ring: i32, window: i32, picks: i32, scale: f32, window_end: i32 = -1, fuse_out: i32 = 0 };
const AttnBatchSeg = extern struct { ring: u64, comp: u64, first_pos: i32, r0: i32, picks_off: i32, win_end: i32 = -1 };
pub const BfGemmArgs = extern struct { rows: i32, n: i32, k: i32, x_stride: i32, y_stride: i32 };
/// Streams a forward takes at most (backend.max_streams).
pub const max_segs = 128;
/// Rows from which a call's projections take the tensor units (core/affine_mm), on GPUs that have them.
pub const nax_rows = 16;
/// A buffer and byte offset as core/affine_mm binds them.
pub const Ref = struct { buf: Buffer, off: usize = 0 };

pub const Matrix = struct { w: Ref, s: Ref, b: Ref, n: u32, k: u32 };

/// A stack's first matrix for core/affine_mm; `by_code`: its scales and biases as the coded kernels bind them
/// (the bytes, then the table of pairs).
pub fn matrixOf(x: row.Experts, by_code: bool) Matrix {
    var m = matrix(x.one);
    if (by_code) {
        m.s = .{ .buf = x.codes.?, .off = x.codes_off };
        m.b = .{ .buf = x.table.? };
    }
    return m;
}

/// `matrixOf` for the tiles a stack takes: `folded`, its rows' least scales as the biases (core/affine_mm's fold).
pub fn matrixFor(x: row.Experts, by_code: bool, folded: bool) Matrix {
    var m = matrixOf(x, by_code);
    if (folded) m.b = .{ .buf = x.fold.? };
    return m;
}

pub fn matrix(w: row.Weights) Matrix {
    return .{ .w = .{ .buf = w.w, .off = w.w_off }, .s = .{ .buf = w.scales, .off = w.s_off }, .b = .{ .buf = w.biases, .off = w.b_off }, .n = @intCast(w.n), .k = @intCast(w.k) };
}

/// GPU seconds by section when set: each section then runs in its own waited command buffer (a profile only).
pub var profile: ?*[sections.len]f64 = null;
/// Seconds a call spends encoding (to its commit), on the GPU, and in all, summed over calls when set.
pub var timing: ?*[3]f64 = null;
/// Last `runSegs` breakdown in ms (host engram, GPU command buffer, ahead.prepare) for TF_DS_PASSES diagnostics.
pub var last_pass_ms: [3]f64 = .{ 0, 0, 0 };
/// TF_DS_CAPTURE (with TF_DS_LOGITS): what each block's dense projections read over the file's tokens, a file a
/// layer, a call's rows of each in turn (bf16): the attention's normed input [hidden], wq_b's [q_rank], wo_a's
/// [heads * head_dim], wo_b's [o_groups * o_rank], the MoE's normed input [hidden], the shared expert's w2's
/// [moe_inter], then the rows' routed experts (u32 [topk]). What a quantizer weighs a weight's error by
/// (gptq_pack.py). The sections run in their own waited command buffers, as a profile's do (`profile` is set too).
pub const Capture = struct {
    files: [c.layers]*std.c.FILE,
    layer: usize = 0,
    failed: bool = false,

    fn put(cap: *Capture, b: Buffer, bytes: usize) void {
        if (std.c.fwrite(b.contents(), 1, bytes, cap.files[cap.layer]) != bytes) cap.failed = true;
    }

    fn take(cap: *Capture, s: *st.Scratch, rows: usize, section: usize) void {
        switch (section) {
            1 => {
                cap.put(s.normed, rows * c.hidden * 2);
                cap.put(s.qr, rows * c.q_rank * 2);
            },
            4 => {
                cap.put(s.o, rows * c.heads * c.head_dim * 2);
                cap.put(s.oa, rows * c.o_groups * c.o_rank * 2);
            },
            5 => {
                cap.put(s.normed, rows * c.hidden * 2);
                cap.put(s.sh_act, rows * c.moe_inter * 2);
                cap.put(s.route_pick, rows * c.topk * 4);
            },
            else => {},
        }
    }
};
pub var capture: ?*Capture = null;
/// A check's ablation (DS_SKIP): dispatches of the pipeline of this name are left out, to time what each costs.
pub var skip: ?[]const u8 = null;
var skipping = false;
/// A check (TF_DS_ABLATE): dispatches of the pipeline of this name run twice, the second behind its own barrier, to
/// time what each costs in place (skipping one changes the rows after it, and with them the experts picked).
pub var dup: ?[]const u8 = null;
var dupping = false;

/// Whether DS_SKIP names `key`: a comma-separated list, or "!a,b" for everything but those.
fn skips(key: []const u8) bool {
    const k = skip orelse return false;
    const but = k.len > 0 and k[0] == '!';
    var it = std.mem.splitScalar(u8, if (but) k[1..] else k, ',');
    while (it.next()) |name| if (std.mem.eql(u8, name, key)) return !but;
    return but;
}
/// Heads a split-attention threadgroup takes (v41_attend.metal's HG).
const split_heads = 16;
/// The next dispatch runs alongside the one before it (`Enc.with`): no barrier between them.
var joined = false;
/// A sublayer's branch waits to be expanded: the next mixing boundary does it; other stream readers flush it.
pub var pending_expand = false;
/// The pending branch is the MoE's, still to be combined from its routed (this many a row) and shared rows.
pub var pending_topk: i32 = 0;
pub const sections = [_][]const u8{ "boundaries", "attn proj", "compress+index", "attend", "attn out", "route", "experts", "shared", "engram", "head", "host engram (CPU)", "engram ahead (CPU)" };
/// A lone stream's prompt chunk scores its index keys on the tensor units (a check turns them off: DS_INDEX_ROWS).
pub var index_nax = true;
/// With `profile`: routed slots and the distinct (row-group, expert) reads they need, summed over layers and calls
/// (slots, distinct experts a layer, slots a row beyond its stream's first that repeat an expert of that stream's call,
/// then the experts with 1, 2, 3, 4, 5 to 8 and more slots).
pub var route_stats: ?*[9]u64 = null;
/// A window's routed slots grouped by expert, so slots that share one read its weights once (TF_DS_GROUP turns it on: measured slower, the row kernels being compute-bound).
pub var group_experts = false;
/// A wide round's experts of at most this many slots run on the row kernels beside the tiles (0: all on the tiles; at most 4).
pub var hybrid: u32 = 2;
/// A wide engine's windows under `nax_rows`: experts of more than this many of the window's slots go to the tiles (0: none).
pub var lone_few: u32 = 0; // measured: a lone stream's rounds 38.1 ms against 33.9 with 1 (the tiles and the row kernels do not overlap enough)
pub var group_single: i32 = 0; // 1: every slot alone (a check); 2: pairs and singles only
/// The same for a wide round's experts on the row kernels (`hybrid`).
pub var hybrid_single: i32 = 0;
/// Rows under which a wide shared round's shared expert stays on the row kernels, beside the routed experts.
pub var side_rows: usize = 1024;
/// A check (TF_DS_DUMMY): this many extra trivial dispatches, each behind its own barrier, a layer: what a stage costs.
pub var dummy_stages: usize = 0;
/// Barriers and dispatches a forward encodes, counted when `profile` or `timing` is set.
pub var counts: [2]usize = .{ 0, 0 };
/// Shared forwards of `nax_rows` rows or more take the tensor units, as a lone prompt chunk does (TF_DS_WIDE): their
/// logits then differ from the row kernels' (the prompt path's arithmetic), so a stream no longer matches itself alone.
pub var wide = false;
/// The rows from which a shared forward goes wide (timed: 4 streams' 16 rows 67 ms wide against 78, 8 streams' 32 rows 91 against 140).
pub var wide_rows: usize = 16;
/// The streams from which a shared forward goes wide.
pub var wide_streams: usize = 2;
/// The timed wide costs are scaled by this for the depth rule (TF_DS_WIDE_REAL). A wide round's time follows its
/// distinct experts, not its rows, so deeper drafts cost less than the timing's made-up tokens say: measured on code
/// prompts at 16 streams, 0.5 to 0.9 gave 296 to 310 tok/s against 270 to 275 at 1.4 and over.
pub var wide_real: f64 = 0.7;
/// A wide engine's prompt chunks take a wide round's kernels too: projections in depth stretches where they pay,
/// experts of one or two slots on the row kernels (TF_DS_NO_WIDE_PROMPTS: the control's prompt path, so that one
/// stream's text stays the control's).
pub var wide_prompts = true;
/// The expert gathers dispatch exactly their tiles, counted by the sort (TF_DS_NO_COUNTED: the most there could be).
pub var counted_tiles = true;
/// A wide round's tensor-unit projections go in depth stretches (TF_DS_NO_SPLIT: whole, a tile's 80 to 128 steps in a row).
pub var split_depth = true;
/// What a tile's 64-deep step costs in a row (us, measured: wo_b's 128 steps 195 us), and the bytes a us the GPU
/// reads or writes (1,070 GB/s cold DRAM, measured on M5 Ultra): what `Enc.stretches` balances (TF_DS_SPLIT_STEP_US).
pub var step_us: f64 = 1.6;
const memory_bytes_us: f64 = 1070e3;
/// Lossy, off unless TF_DS_REROUTE=keep,among,rows (pico-dgx-ds4's DSGB10_OEA): in a round of two streams or more and
/// at least `reroute_rows` rows, a row keeps its first `reroute_keep` experts and its other picks prefer experts some
/// row of the round keeps, among its first `reroute_among` by rank: fewer distinct experts a layer, another output.
pub var reroute_keep: u32 = 0;
pub var reroute_among: u32 = 12;
pub var reroute_rows: usize = 9;
/// Lossy opt-in (TF_DS_MOE_PRUNE=tau,mink,sing_tau,sing_mink,row0): singleton-aware solo MoE tail pruning.
pub var prune_on = false;
pub var prune_tau: f32 = 0.0;
pub var prune_mink: u32 = 6;
pub var prune_sing_tau: f32 = 0.0;
pub var prune_sing_mink: u32 = 6;
pub var prune_row0: u32 = 0;
/// Lossy opt-in (TF_DS_MOE_PRUNE_WIDE=tau,mink,sing_tau,sing_mink[,core_only]): wide shared-round MoE tail pruning.
pub var prune_wide_on = false;
pub var prune_wide_tau: f32 = 0.0;
pub var prune_wide_mink: u32 = 6;
pub var prune_wide_sing_tau: f32 = 0.0;
pub var prune_wide_sing_mink: u32 = 6;
pub var prune_wide_core_only: u32 = 0;
/// Default on (TF_DS_DSML_EXACT=0 to disable): force exact kTopK=6 MoE + exact argmax inside DSML tool-call blocks.
pub var dsml_exact = true;
/// Minimum rows to switch dense INT8 projections (non-head) from BM=64 to BM=128 (`TF_DS_DENSE128_MIN`).
pub var dense128_min: usize = 384;
/// Minimum rows to use NAX attention in single-stream wide mode (`TF_DS_ATTEND_NAX_MIN`, default 6).
pub var attend_nax_min: usize = 6;
/// Opt-in (TF_DS_HEAD8=1): allow INT8 tensor-unit dense128 on the 8-bit LM head in wide target forwards.
pub var head_int8 = false;
/// A forward goes to the GPU in parts, the first after layer 0: the GPU runs while the host gathers the engram rows
/// and encodes the later layers (16 streams: 1.9 ms of lookups and 1.4 ms of encoding a forward; TF_DS_ONE_COMMIT).
pub var commit_early = true;
/// Layers a part holds after the first.
const part_layers = 8;

fn gatherSegsSlice(m: *Model, s: *st.Scratch, segs: []const Seg, bad: *bool) void {
    const width = c.engram_cols * c.engram_dim;
    var dsts: [c.engram_layers.len][]u16 = undefined;
    for (segs) |g| {
        const n = g.tokens.len;
        for (&dsts, s.engram_rows[s.engram_set]) |*d, b| d.* = b.slice(u16, (g.r0 + n) * width)[g.r0 * width ..];
        m.engram.gatherRows(g.cache.engram_ids.items, g.cache.len, n, dsts) catch {
            bad.* = true;
            return;
        };
    }
}

/// Each stream's engram rows for its tokens, from the host's tables into the scratch rows layers 1 and 14 read; the
/// seconds it took. Parallelized across segments when serving multi-stream rounds so 64x tiny gathers don't serialize.
fn gatherEngram(m: *Model, s: *st.Scratch, segs: []const Seg, dsts: *[c.engram_layers.len][]u16) !f64 {
    var h0: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &h0);
    if (segs.len >= 4) {
        const n_threads: usize = @min(16, segs.len / 2);
        var threads: [16]std.Thread = undefined;
        var errs: [16]bool = @splat(false);
        const each = (segs.len + n_threads - 1) / n_threads;
        var spawned: usize = 0;
        for (0..n_threads) |ti| {
            const lo = ti * each;
            const hi = @min(segs.len, lo + each);
            if (lo >= hi) break;
            threads[spawned] = std.Thread.spawn(.{}, gatherSegsSlice, .{ m, s, segs[lo..hi], &errs[spawned] }) catch {
                gatherSegsSlice(m, s, segs[lo..hi], &errs[spawned]);
                continue;
            };
            spawned += 1;
        }
        for (threads[0..spawned]) |th| th.join();
        for (errs[0..spawned]) |bad| if (bad) return error.EngramRowOutOfRange;
    } else {
        const width = c.engram_cols * c.engram_dim;
        for (segs) |g| {
            const n = g.tokens.len;
            for (dsts, s.engram_rows[s.engram_set]) |*d, b| d.* = b.slice(u16, (g.r0 + n) * width)[g.r0 * width ..];
            try m.engram.gatherRows(g.cache.engram_ids.items, g.cache.len, n, dsts.*);
        }
    }
    var h1: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &h1);
    return secs(h0, h1);
}

/// A window's greedy tokens picked on the GPU after the head (TF_DS_CPU_PICK: the host scans each row's logits).
pub var gpu_pick = true;
/// A boundary under `mix_rows` rows as one stage (ds_hc_step: expand, collapse, norm), its mixes' sums and split
/// beside the two stages that follow (`Enc.mixNow`, `Enc.splitNow`; TF_DS_NO_STEP: the two stages of the control).
pub var step_boundary = true;
/// A stepped boundary's mixes still to run: its weights and where its pre goes (null: none); `mix_due`: the sums are
/// not encoded yet (then the split).
var split_due: ?struct { hc: wts.Hc, pre_out: Buffer } = null;
var mix_due = false;
/// A new command buffer: nothing is owed from the one before.
pub fn clearMixes() void {
    split_due = null;
    mix_due = false;
}
/// Rows from which a boundary's expand and mix take four rows a threadgroup (the mix's weights read once for them:
/// a prompt chunk's form); under it a threadgroup a row and slice, the same sums (measured, a boundary: 16 rows 21.7 us
/// against 69.4, 64 rows 52.0 against 69.4, 192 rows 141 against 106; TF_DS_MIX_ROWS, 16: the control's rule).
pub var mix_rows: usize = 96;
/// Rows up to which the router's logits take a threadgroup a row (ds_gemv's sums, the rows side by side: 16 rows 25.5 us
/// against 83.6, 64 rows 70 against 81, 192 rows 180 against 112; TF_DS_ROUTER_ROWS, 0: never).
pub var router_rows: usize = 64;
/// The split attention dispatches only the 16-key chunks its rows can see (TF_DS_ALL_CHUNKS: all 40, as the control):
/// a chunk past a row's window and visible picks adds zeros to the merge's sums, so the outputs are the same bits.
pub var live_chunks = true;
/// Draft rows (five a stream) from which a wide engine's draft round takes the tensor units.
pub var wide_draft_rows: usize = 16;

/// A prompt pass's decoder layers (`st.dec_first` on) run once over a tail of rows, where the pass ends or keeps a state
/// (`runEncoder`, `runTail`), not over every row of every chunk: they hold only their window keys, so the result is
/// the same. TF_DS_FULL_DECODER: every layer over every row, as before.
pub var tail_decoder = true;
/// A span of at most this many rows gains nothing from a tail: no decoder layer would drop a row.
pub const tail_min = st.tailRows(c.layers - 1);

/// The chunk after this call's, its engram rows gathered on the host while this one runs on the GPU (`runChunk`).
pub const Next = struct { tokens: []const u32, vis: ?*const Vis = null };

pub const Enc = struct {
    ep: *mtl.ComputeEncoder,
    cbp: *mtl.CommandBuffer,
    m: *Model,
    s: *st.Scratch,
    rows: usize,
    base: usize, // the first row's position (a stream's view; meaningless across streams)
    r0: usize = 0, // a stream's view: its first scratch row, where its row-indexed buffers bind
    units: bool = false, // a lone stream's prompt chunk: the tensor units (shared forwards keep the row kernels)
    segs: []const Seg = &.{}, // the streams of the forward, in scratch row order
    prompts: bool = false, // several streams' prompts in one pass: every row as its stream's lone chunk takes it
    comp_off: usize = 0, // a draft stream's view: where its own keys start in the compressed keys `attend` reads
    split: bool = false, // a wide round: tensor-unit projections in depth stretches (their sums' order is then their own)
    few: bool = false, // a wide round or a wide engine's prompt chunk: experts of few slots on the row kernels (`hybrid`)
    keep0: usize = 0, // a prompt pass's tail: the rows dropped since the candidate source made `keep` (its rows stay put)
    picks0: usize = 0, // and since the last index source made `picks`
    draft_head8: bool = false, // draftMany: INT8 tensor-unit LM head (lossless for target verification)
    capture_last_only: bool = false, // DFly2 capture: save only each stream's last row of target picks (prompts/runTail)
    loop_pass: usize = 0, // R5-A recurrent core pass index (0 = base SWA ring, 1.. = isolated pass SWA rings)
    lora: ?*const loop.LayerLoRA = null, // active stem LoRA weights (core pass >= 1 or coda)
    lora_scale: f32 = 2.0,
    capture_dfly_picks: bool = true, // DFly2 capture: true on final core pass and coda

    /// The view of one stream's rows: its position, its scratch rows.
    pub fn of(self: Enc, g: Seg) Enc {
        var v = self;
        v.rows = g.tokens.len;
        v.base = g.cache.len;
        v.r0 = g.r0;
        return v;
    }

    /// `b` bound at this view's first row, `row_bytes` a row.
    pub fn at(self: Enc, b: Buffer, row_bytes: usize, slot: usize) void {
        self.ep.*.setBuffer(b, self.r0 * row_bytes, slot);
    }

    /// The tensor-unit pipelines for `w` when this call is a lone stream's prompt chunk.
    pub fn nax(self: Enc, w: row.Weights) ?am.Pipes {
        if (!self.units) return null;
        if (w.fp4) return self.m.kernels.nax_fp4;
        return self.m.kernels.naxPipes(.{ .bits = w.bits, .group = @intCast(w.group) });
    }

    /// The int8 tensor-unit pipelines for a dense `w` (8-bit or opt-in 4-bit codes, groups of 64; head only in draft or opt-in) when
    /// the kernels loaded them and `rows` of x fit a half of the scratch: x goes there as int8 with a scale a 64 columns.
    fn nax8(self: Enc, w: row.Weights, rows: usize, fp32: bool) ?am.Pipes {
        if (!self.units or w.fp4 or w.group != 64 or (w.n >= c.vocab and !self.draft_head8 and !head_int8)) return null;
        if (rows * w.k > self.s.dq.length() / 2) return null;
        if (w.bits == 8) {
            if (w.sym) return if (fp32) self.m.kernels.nax_s8_f32 else self.m.kernels.nax_s8;
            return if (fp32) self.m.kernels.nax_d8_f32 else self.m.kernels.nax_d8;
        }
        if (w.bits == 4) {
            return if (fp32) self.m.kernels.nax_d4_f32 else self.m.kernels.nax_d4;
        }
        return null;
    }

    /// Whether a dense projection should use the 8-simdgroup double-buffered BM=128 kernel (`dense128`/`denseBatch128`).
    fn useDense128(w: row.Weights, rows: usize, count: usize) bool {
        const min_r = if (w.n >= c.vocab) 128 else dense128_min;
        if (rows < min_r) return false;
        const ok = if (w.sym) w.k % 256 == 0 else (w.bits == 4 or w.bits == 8) and w.group == 64 and count * w.n >= 2048 and w.k % 64 == 0;
        if (!ok) return false;
        return rows >= 512 or count * (w.n / 64) * ((rows + 127) / 128) >= 128;
    }

    /// The columns a scale of x for `nax8`'s form of `w`: the weights' own group, or the symmetric form's 256.
    fn cols8(w: row.Weights) u32 {
        return if (w.sym) 256 else @intCast(w.group);
    }

    /// With `profile`, everything encoded since the last cut runs now and its GPU time counts for `section`.
    pub fn cut(self: Enc, section: usize) !void {
        const p = profile orelse return;
        self.ep.*.end();
        self.cbp.*.commit();
        self.cbp.*.wait();
        if (self.cbp.*.status() != .completed) return error.DeepseekGpuFailed;
        p[section] += self.cbp.*.gpuSeconds();
        if (capture) |cap| cap.take(self.s, self.rows, section);
        self.cbp.* = self.m.queue.commandBuffer();
        self.ep.* = self.cbp.*.compute(.concurrent);
    }

    /// A concurrent encoder: each dispatch waits on all before it, unless `with` was called just before it.
    pub fn fence(self: Enc) void {
        counts[1] += 1;
        if (joined) {
            joined = false;
            return;
        }
        counts[0] += 1;
        self.ep.*.barrier();
    }
    /// A left-out dispatch (DS_SKIP) still takes a `with` meant for it, so the next one keeps its barrier.
    fn skipped() bool {
        if (skipping) joined = false;
        return skipping;
    }
    pub fn with(self: Enc) void {
        _ = self;
        joined = true;
    }

    pub fn pipe(self: Enc, comptime key: []const u8) void {
        skipping = skips(key);
        dupping = if (dup) |d| std.mem.eql(u8, d, key) else false;
        self.ep.*.setPipeline(self.m.kernels.get(key));
    }
    /// DS_SKIP for a pipeline set by hand (the tensor-unit ones outside `names`).
    pub fn skipAs(self: Enc, key: []const u8) void {
        _ = self;
        skipping = skips(key);
        dupping = false;
    }
    pub fn buf(self: Enc, b: Buffer, off: usize, slot: usize) void {
        self.ep.*.setBuffer(b, off, slot);
    }
    pub fn tensor(self: Enc, t: wts.Tensor, slot: usize) void {
        self.ep.*.setBuffer(t.buffer, t.offset, slot);
    }
    pub fn args(self: Enc, v: anytype, slot: usize) void {
        self.ep.*.setBytes(std.mem.asBytes(&v), slot);
    }
    pub fn threads(self: Enc, grid: [3]usize, group: [3]usize) void {
        if (skipped()) return;
        self.fence();
        self.ep.*.dispatchThreads(mtl.Size.of(grid[0], grid[1], grid[2]), mtl.Size.of(group[0], group[1], group[2]));
        if (dupping) {
            self.ep.*.barrier();
            self.ep.*.dispatchThreads(mtl.Size.of(grid[0], grid[1], grid[2]), mtl.Size.of(group[0], group[1], group[2]));
        }
    }
    pub fn groups(self: Enc, grid: [3]usize, group: [3]usize) void {
        if (skipped()) return;
        self.fence();
        self.ep.*.dispatchGroups(mtl.Size.of(grid[0], grid[1], grid[2]), mtl.Size.of(group[0], group[1], group[2]));
        if (dupping) {
            self.ep.*.barrier();
            self.ep.*.dispatchGroups(mtl.Size.of(grid[0], grid[1], grid[2]), mtl.Size.of(group[0], group[1], group[2]));
        }
    }

    /// The stretches a projection's depth goes in and the float-output pipelines, when this call's go in stretches
    /// and pay: a tile's steps in a row cost `step_us` each, a stretch more its sums written and read back
    /// ([rows, `width`] fp32, `width` the outputs side by side: n, or a batch's), so the count balances the two.
    /// `count`: the projections that share the sums' half (each [rows, n]).
    fn stretches(self: Enc, w: row.Weights, rows: usize, count: usize, width: usize) ?struct { p: am.Pipes, segs: u32 } {
        if (!self.split or w.group != 64 or w.n % 64 != 0 or w.k % 64 != 0) return null;
        // Skip Split-K when the unsplit grid already saturates all 80 GPU cores (>= 2 TGs/core):
        // splitting only adds FP32 `parts` DRAM traffic, `ds_sum_segs` barriers, and bypasses `dense128`.
        if ((width / 64) * ((rows + 63) / 64) >= 160) return null;
        const p = self.m.kernels.nax_f32[w.bits] orelse return null;
        const steps = w.k / 64;
        const sums_us = @as(f64, @floatFromInt(rows * width * 8)) / memory_bytes_us;
        var best: usize = 1;
        var best_us = step_us * @as(f64, @floatFromInt(steps));
        for (2..steps + 1) |segs| {
            if (steps % segs != 0) continue;
            if (w.sym and (steps / segs) % 4 != 0) continue; // whole 256-column blocks a stretch
            const us = step_us * @as(f64, @floatFromInt(steps / segs)) + sums_us * @as(f64, @floatFromInt(segs));
            if (us < best_us) {
                best = segs;
                best_us = us;
            }
        }
        if (best < 2 or best_us > 0.8 * step_us * @as(f64, @floatFromInt(steps))) return null;
        if (count * best * rows * w.n * 4 > self.s.parts.length() / 2) return null;
        return .{ .p = p, .segs = @intCast(best) };
    }

    /// y [rows, n] (bf16, rows `pitch` apart) = the sum of `segs` stretches' sums at `parts`.
    fn sumSegs(self: Enc, parts: Ref, y: Buffer, y_off: usize, rows: usize, n: usize, pitch: usize, segs: u32) void {
        self.pipe("ds_sum_segs");
        self.buf(parts.buf, parts.off, 0);
        self.buf(y, y_off, 1);
        self.args([4]i32{ @intCast(n), @intCast(rows), @intCast(segs), @intCast(pitch) }, 2);
        self.threads(.{ n / 4, rows, 1 }, .{ 64, 1, 1 });
    }

    /// Two projections of the same rows side by side (a wide round's in three stages: the rows' sums once, the
    /// stretches, their sums).
    pub fn linearPair(self: Enc, wa: wts.Linear, wb: wts.Linear, x: Buffer, x_off: usize, ya: Buffer, yb: Buffer, rows: usize) void {
        if (rows >= nax_rows and wa.k == wb.k and wa.group == wb.group and wa.bits == wb.bits and wa.sym == wb.sym) if (self.nax(wa)) |p| {
            const xr = Ref{ .buf = x, .off = x_off };
            const half_sums = self.s.sums.length() / 2 & ~@as(usize, 15);
            const sums = Ref{ .buf = self.s.sums, .off = if (joined) half_sums else 0 };
            // int8: x rounded once for the pair
            const xq = Ref{ .buf = self.s.dq, .off = if (joined) self.s.dq.length() / 2 else 0 };
            const xa = Ref{ .buf = self.s.da, .off = if (joined) self.s.da.length() / 2 else 0 };
            if (self.stretches(wa, rows, 1, wa.n + wb.n)) |sa| if (self.stretches(wb, rows, 1, wa.n + wb.n)) |sb| {
                const p8 = if (self.nax8(wb, rows, true) != null) self.nax8(wa, rows, true) else null;
                const half = self.s.parts.length() / 2;
                const pa = Ref{ .buf = self.s.parts, .off = 0 };
                const pb = Ref{ .buf = self.s.parts, .off = half };
                self.fence();
                if (p8) |q8| am.quantRows(self.ep.*, q8, cols8(wa), xr, sums, xq, xa, @intCast(rows), @intCast(wa.k)) else am.rowSums(self.ep.*, p, @intCast(wa.group), xr, sums, @intCast(rows), @intCast(wa.k));
                self.fence();
                if (p8 != null) am.bindScales(self.ep.*, xa);
                am.denseSplit(self.ep.*, p8 orelse sa.p, if (p8 != null) xq else xr, sums, matrix(wa), pa, @intCast(rows), sa.segs, @intCast(wa.group), 0, 0);
                self.with();
                self.fence();
                am.denseSplit(self.ep.*, p8 orelse sb.p, if (p8 != null) xq else xr, sums, matrix(wb), pb, @intCast(rows), sb.segs, @intCast(wb.group), 0, 0);
                self.sumSegs(pa, ya, 0, rows, wa.n, wa.n, sa.segs);
                self.with();
                self.sumSegs(pb, yb, 0, rows, wb.n, wb.n, sb.segs);
                return;
            };
            if (self.nax8(wa, rows, false)) |q8| if (self.nax8(wb, rows, false) != null) {
                self.fence();
                am.quantRows(self.ep.*, q8, cols8(wa), xr, sums, xq, xa, @intCast(rows), @intCast(wa.k));
                self.fence();
                am.bindScales(self.ep.*, xa);
                if (useDense128(wa, rows, 2)) {
                    am.dense128(self.ep.*, q8, xq, sums, matrix(wa), Ref{ .buf = ya }, @intCast(rows));
                } else {
                    am.dense(self.ep.*, q8, xq, sums, matrix(wa), Ref{ .buf = ya }, @intCast(rows));
                }
                self.with();
                self.fence();
                if (useDense128(wb, rows, 2)) {
                    am.dense128(self.ep.*, q8, xq, sums, matrix(wb), Ref{ .buf = yb }, @intCast(rows));
                } else {
                    am.dense(self.ep.*, q8, xq, sums, matrix(wb), Ref{ .buf = yb }, @intCast(rows));
                }
                return;
            };
        };
        self.linear(wa, x, x_off, ya, 0, rows);
        self.with();
        self.linear(wb, x, x_off, yb, 0, rows);
    }

    /// y[rows, n] = x[rows, k] W^T: the tensor units for a prompt chunk's rows, else the row kernels.
    pub fn linear(self: Enc, w: wts.Linear, x: Buffer, x_off: usize, y: Buffer, y_off: usize, rows: usize) void {
        if (rows >= nax_rows) if (self.nax(w)) |p| {
            const xr = Ref{ .buf = x, .off = x_off };
            // int8: x rounded into the scratch (its second half beside the projection before it)
            const xq = Ref{ .buf = self.s.dq, .off = if (joined) self.s.dq.length() / 2 else 0 };
            const xa = Ref{ .buf = self.s.da, .off = if (joined) self.s.da.length() / 2 else 0 };
            if (self.stretches(w, rows, 1, w.n)) |st_| {
                // a wide round: the depth in stretches (a threadgroup each), then their sums
                const p8 = self.nax8(w, rows, true);
                const half_sums = self.s.sums.length() / 2 & ~@as(usize, 15);
                const sums = Ref{ .buf = self.s.sums, .off = if (joined) half_sums else 0 };
                const parts = Ref{ .buf = self.s.parts, .off = if (joined) self.s.parts.length() / 2 else 0 };
                self.fence();
                if (p8) |q8| am.quantRows(self.ep.*, q8, cols8(w), xr, sums, xq, xa, @intCast(rows), @intCast(w.k)) else am.rowSums(self.ep.*, p, @intCast(w.group), xr, sums, @intCast(rows), @intCast(w.k));
                self.fence();
                if (p8 != null) am.bindScales(self.ep.*, xa);
                am.denseSplit(self.ep.*, p8 orelse st_.p, if (p8 != null) xq else xr, sums, matrix(w), parts, @intCast(rows), st_.segs, @intCast(w.group), 0, 0);
                self.sumSegs(parts, y, y_off, rows, w.n, w.n, st_.segs);
                return;
            }
            // one beside the projection before it (`with`) keeps its group sums apart: the buffer's second half
            const half = self.s.sums.length() / 2 & ~@as(usize, 15);
            std.debug.assert(!joined or rows * (w.k / w.group) * 4 <= half);
            const sums = Ref{ .buf = self.s.sums, .off = if (joined) half else 0 };
            const p8 = self.nax8(w, rows, false);
            self.fence();
            if (p8) |q8| am.quantRows(self.ep.*, q8, cols8(w), xr, sums, xq, xa, @intCast(rows), @intCast(w.k)) else am.rowSums(self.ep.*, p, @intCast(w.group), xr, sums, @intCast(rows), @intCast(w.k));
            self.fence();
            if (p8 != null) am.bindScales(self.ep.*, xa);
            if (p8 != null and useDense128(w, rows, 1)) {
                am.dense128(self.ep.*, p8.?, xq, sums, matrix(w), Ref{ .buf = y, .off = y_off }, @intCast(rows));
            } else {
                am.dense(self.ep.*, p8 orelse p, if (p8 != null) xq else xr, sums, matrix(w), Ref{ .buf = y, .off = y_off }, @intCast(rows));
            }
            return;
        };
        skipping = skips("rows");
        if (skipped()) return;
        // a window's rows on the tiles: each weight read once for 8 rows, a row's sums the same at any width
        if (self.m.kernels.tiles) |*t| if (kern.tiled(w)) {
            if (row.simd_bits.call(t, w.bits, w.n, w.k, rows, w.n, rows <= 2)) |call| {
                const m = row.simd_bits.Matrix{ .w = w.w, .w_off = w.w_off, .scales = w.scales, .s_off = w.s_off, .biases = w.biases, .b_off = w.b_off };
                self.fence();
                row.simd_bits.encode(self.ep.*, call, m, x, x_off, y, y_off);
                return;
            } else |_| {}
        };
        const call = row.call(&self.m.kernels.rows, w, rows, false) catch unreachable;
        self.ep.*.setPipeline(call.pipeline);
        self.buf(x, x_off, 0);
        self.buf(w.w, w.w_off, 1);
        self.buf(w.scales, w.s_off, 2);
        self.buf(w.biases, w.b_off, 3);
        self.ep.*.setBytes(std.mem.asBytes(&call.dims), 4);
        self.buf(y, y_off, 5);
        self.threads(.{ call.groups * call.threads, 1, 1 }, .{ call.threads, 1, 1 });
    }

    /// Slot i takes expert ids[i] on input row i / repeat.
    pub fn indexed(self: Enc, x: row.Experts, slots: usize, in: Buffer, ids: Buffer, out: Buffer) void {
        self.indexedAt(x, slots, in, ids, 0, out);
    }

    /// `indexed` with the ids read from byte `ids_off` of their buffer.
    pub fn indexedAt(self: Enc, x: row.Experts, slots: usize, in: Buffer, ids: Buffer, ids_off: usize, out: Buffer) void {
        skipping = skips("indexed");
        if (skipped()) return;
        const call = row.callIndexed(&self.m.kernels.rows, x, slots, false) catch unreachable;
        self.ep.*.setPipeline(call.pipeline);
        self.buf(in, 0, 0);
        self.buf(x.one.w, x.one.w_off, 1);
        if (call.coded) { // a byte a group for its scale and bias, and the pairs the bytes name
            self.buf(x.codes.?, x.codes_off, 2);
            self.buf(x.table.?, 0, 3);
        } else {
            self.buf(x.one.scales, x.one.s_off, 2);
            self.buf(x.one.biases, x.one.b_off, 3);
        }
        self.ep.*.setBytes(std.mem.asBytes(&call.dims), 4);
        self.buf(out, 0, 5);
        self.buf(ids, ids_off, 6);
        self.threads(.{ call.groups * call.threads, call.slots, 1 }, .{ call.threads, 1, 1 });
    }

    /// Reads of `items` ranges of `bytes` from `off` in `b` (item i at ids[i] when given), a measurement: `mode` 0 one
    /// word every `stride` bytes, 1 all of it (a thread `stride` contiguous bytes), 2 all of it (lanes side by side).
    pub fn touch(self: Enc, b: Buffer, off: usize, bytes: usize, items: usize, stride: usize, ids: ?Buffer, ids_off: usize, mode: u32) void {
        self.pipe("ds_touch");
        self.buf(b, off, 0);
        self.buf(self.s.offs, 0, 1);
        self.args([4]u32{ @intCast(bytes), @intCast(stride), @intFromBool(ids != null), mode }, 2);
        self.buf(ids orelse self.s.offs, ids_off, 3);
        const count = if (mode == 0) (bytes / stride + 31) / 32 else (bytes + stride - 1) / stride;
        self.threads(.{ (count + 63) / 64 * 64, items, 1 }, .{ 64, 1, 1 });
    }

    /// `indexed` with the slots grouped by expert (`units`, ds_group_units): an expert's weights read once a unit, the
    /// three unit sizes side by side; `second`: the units' dispatch counts for the wider matrix (w2).
    pub fn grouped(self: Enc, x: row.Experts, slots: usize, in: Buffer, units: Buffer, out: Buffer, second: bool) void {
        skipping = skips("indexed");
        if (skipped()) return;
        for (0..3) |cls| {
            const call = row.callListed(&self.m.kernels.rows, x, slots, cls) catch unreachable;
            self.ep.*.setPipeline(call.pipeline);
            self.buf(in, 0, 0);
            self.buf(x.one.w, x.one.w_off, 1);
            if (call.coded) {
                self.buf(x.codes.?, x.codes_off, 2);
                self.buf(x.table.?, 0, 3);
            } else {
                self.buf(x.one.scales, x.one.s_off, 2);
                self.buf(x.one.biases, x.one.b_off, 3);
            }
            self.ep.*.setBytes(std.mem.asBytes(&call.dims), 4);
            self.buf(out, 0, 5);
            self.buf(units, (row.units_header + row.listOffset(cls, slots)) * 4, 6);
            if (cls > 0) joined = true; // the classes write their own slots
            self.fence();
            self.ep.*.dispatchIndirect(units, ((if (second) @as(usize, 3) else 0) + cls) * 12, mtl.Size.of(call.threads, 1, 1));
        }
    }

    /// Determine fused epilogue mode for `ds_attend_nax` / `ds_attend_nax_batch` feeding `wo_a`:
    /// 0 = solo (<nax_rows): pre-RoPEd Q, raw O + separate ds_rope_fp8 (spreads across all 80 cores);
    /// 1 = fused fwd Q-RoPE + inv O-RoPE + FP8 QDQ -> s.o (100% bit-exact; skips ds_rope(Q) + ds_rope_fp8);
    /// 2 = FUSE 1 + group-64 int8 -> s.dq/s.da/s.sums (skips ds_rope(Q), s.o, ds_rope_fp8, woA quantRows);
    /// 3 = FUSE 1 -> s.o + group-64 fp32 s.sums (wide BF16 woA; skips ds_rope(Q), ds_rope_fp8, woA rowSums).
    pub fn woAFuseMode(self: Enc, w: wts.WoA, rows: usize) u8 {
        if (rows < nax_rows) return 0;
        if (capture != null or self.lora != null) return 1;
        switch (w) {
            .bf16 => return 1,
            .affine => |x| {
                if (self.nax(x.one) == null) return 1;
                const will_split = self.stretches(x.one, rows, c.o_groups, c.o_groups * c.o_rank) != null;
                var whole = x.one;
                whole.k = c.o_groups * c.group_in;
                const p8 = self.nax8(whole, rows, will_split);
                if (p8 != null and cols8(x.one) == 64 and self.s.dq.length() > 0) return 2;
                if (p8 == null and wide and x.one.group == 64) return 3;
                return 1;
            },
        }
    }

    /// s.oa [rows, 8 x 1024] = each group's 4,096 of s.o [rows, 64 x 512] times its block of wo_a.
    pub fn woA(self: Enc, w: wts.WoA, rows: usize) void {
        self.woAWith(w, rows, false);
    }

    /// `woA`, skipping `quantRows` / `rowSums` when `ds_attend_nax` already produced `s.dq`/`s.da`/`s.sums` (`prepped`).
    pub fn woAWith(self: Enc, w: wts.WoA, rows: usize, prepped: bool) void {
        const s = self.s;
        switch (w) {
            .bf16 => |t| self.gemv(false, t, s.o, 0, c.heads * c.head_dim, s.oa, 0, rows, c.o_groups * c.o_rank, c.group_in, c.o_rank),
            .affine => |x| {
                if (rows >= nax_rows) if (self.nax(x.one)) |p| {
                    const g: i32 = c.o_groups;
                    const xr = Ref{ .buf = s.o };
                    const sums = Ref{ .buf = s.sums };
                    const will_split = self.stretches(x.one, rows, c.o_groups, c.o_groups * c.o_rank);
                    // int8: the rows' eight groups rounded as [rows * 8] rows of a group's inputs
                    var whole = x.one; // a row's inputs: every group's
                    whole.k = c.o_groups * c.group_in;
                    const p8 = self.nax8(whole, rows, will_split != null);
                    const xq = Ref{ .buf = s.dq };
                    if (!prepped) {
                        self.fence();
                        if (p8) |q8| am.quantRows(self.ep.*, q8, cols8(x.one), xr, sums, xq, Ref{ .buf = s.da }, @intCast(rows * c.o_groups), c.group_in) else am.rowSums(self.ep.*, p, @intCast(x.one.group), xr, sums, @intCast(rows * c.o_groups), c.group_in);
                    }
                    if (will_split) |st_| {
                        // a wide round: each group's block in depth stretches, the groups side by side
                        const kg = c.group_in / x.one.group;
                        const each = st_.segs * rows * c.o_rank * 4;
                        for (0..c.o_groups) |gi| {
                            var q = matrix(x.one);
                            q.w.off += gi * c.o_rank * (c.group_in * @as(usize, x.one.bits) / 8);
                            q.s.off += gi * c.o_rank * kg * 2;
                            q.b.off += gi * c.o_rank * kg * 2;
                            if (gi > 0) self.with();
                            self.fence();
                            if (p8 != null) am.bindScales(self.ep.*, Ref{ .buf = s.da, .off = gi * (c.group_in / cols8(x.one)) * 4 });
                            am.denseSplit(self.ep.*, p8 orelse st_.p, if (p8 != null) Ref{ .buf = s.dq, .off = gi * c.group_in } else Ref{ .buf = s.o, .off = gi * c.group_in * 2 }, Ref{ .buf = s.sums, .off = gi * kg * 4 }, q, Ref{ .buf = s.parts, .off = gi * each }, @intCast(rows), st_.segs, @intCast(x.one.group), c.o_groups * c.group_in, @intCast(c.o_groups * kg));
                        }
                        for (0..c.o_groups) |gi| {
                            if (gi > 0) self.with();
                            self.sumSegs(Ref{ .buf = s.parts, .off = gi * each }, s.oa, gi * c.o_rank * 2, rows, c.o_rank, c.o_groups * c.o_rank, st_.segs);
                        }
                        return;
                    }
                    self.fence();
                    if (p8 != null) am.bindScales(self.ep.*, Ref{ .buf = s.da });
                    if (p8 != null and useDense128(x.one, rows, c.o_groups)) {
                        am.denseBatch128(self.ep.*, p8.?, xq, sums, matrix(x.one), Ref{ .buf = s.oa }, @intCast(rows), c.o_groups, .{ .x_row = g * c.group_in, .y_row = g * c.o_rank, .sums_row = g, .x_batch = c.group_in, .y_batch = c.o_rank, .sums_batch = 1, .w_batch = c.o_rank });
                    } else {
                        am.denseBatch(self.ep.*, p8 orelse p, if (p8 != null) xq else xr, sums, matrix(x.one), Ref{ .buf = s.oa }, @intCast(rows), c.o_groups, .{ .x_row = g * c.group_in, .y_row = g * c.o_rank, .sums_row = g, .x_batch = c.group_in, .y_batch = c.o_rank, .sums_batch = 1, .w_batch = c.o_rank });
                    }
                    return;
                };
                if (wide and rows >= 3 and !x.one.fp4 and x.one.group == 64 and x.one.sum == .f32 and (x.one.bits == 4 or x.one.bits == 8)) {
                    if (self.m.kernels.tiles) |*t| {
                        if (row.simd_bits.callWoa(t, x.one.bits, x.one.n, x.one.k, rows, c.o_groups)) |call| {
                            skipping = skips("indexed");
                            if (skipped()) return;
                            const m = row.simd_bits.Matrix{ .w = x.one.w, .w_off = x.one.w_off, .scales = x.one.scales, .s_off = x.one.s_off, .biases = x.one.biases, .b_off = x.one.b_off };
                            self.fence();
                            row.simd_bits.encodeWoa(self.ep.*, call, m, s.o, 0, s.oa, 0);
                            return;
                        } else |_| {}
                    }
                }
                if (!x.one.fp4 and x.one.sum == .f32 and (x.one.bits == 4 or x.one.bits == 8) and x.one.n % 4 == 0) {
                    skipping = skips("indexed");
                    if (skipped()) return;
                    const pipe_woa = if (x.one.bits == 8) self.m.kernels.rows.woa_q8 else self.m.kernels.rows.woa_q4;
                    const dims = [6]i32{ @intCast(x.one.k), @intCast(x.one.n), @intCast(x.one.group), @intCast(rows), c.o_groups, 1 };
                    self.ep.*.setPipeline(pipe_woa);
                    self.buf(s.o, 0, 0);
                    self.buf(x.one.w, x.one.w_off, 1);
                    self.buf(x.one.scales, x.one.s_off, 2);
                    self.buf(x.one.biases, x.one.b_off, 3);
                    self.ep.*.setBytes(std.mem.asBytes(&dims), 4);
                    self.buf(s.oa, 0, 5);
                    self.groups(.{ x.one.n / 4, c.o_groups, (rows + 7) / 8 }, .{ 64, 1, 1 });
                    return;
                }
                self.indexed(x, rows * c.o_groups, s.o, s.wo_ids, s.oa);
            },
        }
    }

    /// `gemv` to fp32 with a threadgroup a row: the same sums, the rows side by side.
    pub fn gemvRows(self: Enc, w: wts.Tensor, x: Buffer, x_stride: usize, y: Buffer, rows: usize, n: usize, k: usize) void {
        self.pipe("ds_gemv_row_bf_f32");
        self.buf(x, 0, 0);
        self.tensor(w, 1);
        self.buf(y, 0, 2);
        self.args(GemvArgs{ .rows = @intCast(rows), .n = @intCast(n), .k = @intCast(k), .group_n = @intCast(n), .x_stride = @intCast(x_stride), .y_stride = @intCast(n) }, 3);
        self.groups(.{ (n + 7) / 8, rows, 1 }, .{ 256, 1, 1 });
    }

    /// y = x W^T with a bf16 W [n, k]; `group_n` outputs share one k-wide slice of each x row.
    pub fn gemv(self: Enc, comptime out_f32: bool, w: wts.Tensor, x: Buffer, x_off: usize, x_stride: usize, y: Buffer, y_off: usize, rows: usize, n: usize, k: usize, group_n: usize) void {
        if (self.units and wide and rows >= nax_rows and group_n == n and n >= 128 and k % 64 == 0) {
            const use64 = ((n + 63) / 64) * ((rows + 63) / 64) >= 160;
            const pipe_opt = if (out_f32)
                (if (use64) self.m.kernels.nax_bf_f32_64 else self.m.kernels.nax_bf_f32_32)
            else
                (if (use64) self.m.kernels.nax_bf_bf_64 else self.m.kernels.nax_bf_bf_32);
            if (pipe_opt) |p| {
                const tile: usize = if (use64) 64 else 32;
                self.skipAs(if (out_f32) "ds_gemv_bf_f32" else "ds_gemv_bf_bf");
                self.ep.*.setPipeline(p);
                self.buf(x, x_off, 0);
                self.tensor(w, 1);
                self.buf(y, y_off, 2);
                self.args(BfGemmArgs{ .rows = @intCast(rows), .n = @intCast(n), .k = @intCast(k), .x_stride = @intCast(x_stride), .y_stride = @intCast(n) }, 3);
                self.groups(.{ (n + tile - 1) / tile, (rows + tile - 1) / tile, 1 }, .{ 32, 2, 2 });
                return;
            }
        }
        if (out_f32) self.pipe("ds_gemv_bf_f32") else self.pipe("ds_gemv_bf_bf");
        self.buf(x, x_off, 0);
        self.tensor(w, 1);
        self.buf(y, y_off, 2);
        self.args(GemvArgs{ .rows = @intCast(rows), .n = @intCast(n), .k = @intCast(k), .group_n = @intCast(group_n), .x_stride = @intCast(x_stride), .y_stride = @intCast(n) }, 3);
        self.groups(.{ (n + 7) / 8, (rows + 7) / 8, 1 }, .{ 256, 1, 1 });
    }

    /// Attention over rows' windows and `picks` compressed keys (RoPE in and out, fp8): split by keys, or by row.
    /// Returns true if `woA`'s `s.dq`/`s.da`/`s.sums` were pre-populated by fused NAX attention epilogue.
    pub fn attend(self: Enc, q: Buffer, ring: Buffer, comp: Buffer, picks_buf: Buffer, picks: usize, ratio: usize, sink: wts.Tensor, o: Buffer, window_end: i32, freq: Buffer, fuse_mode: u8) bool {
        return self.attendRing(q, ring, st.ring, comp, picks_buf, picks, ratio, sink, o, window_end, freq, fuse_mode);
    }

    /// `attend` with explicit window ring size (`st.ring` normally, `st.prefill_ring` for >max_rows `runEncoder` chunks).
    pub fn attendRing(self: Enc, q: Buffer, ring: Buffer, ring_size: usize, comp: Buffer, picks_buf: Buffer, picks: usize, ratio: usize, sink: wts.Tensor, o: Buffer, window_end: i32, freq: Buffer, fuse_mode: u8) bool {
        const s = self.s;
        if ((self.units and self.rows >= nax_rows) or (wide and self.rows >= attend_nax_min and self.m.kernels.attend_nax != null)) {
            const k = &self.m.kernels;
            const tensor_attend: ?mtl.Pipeline = switch (fuse_mode) {
                2 => k.attend_nax_f2 orelse k.attend_nax_f1 orelse k.attend_nax,
                3 => k.attend_nax_f3 orelse k.attend_nax_f1 orelse k.attend_nax,
                1 => k.attend_nax_f1 orelse k.attend_nax,
                else => k.attend_nax,
            };
            const fused_q = tensor_attend != null and fuse_mode >= 1 and k.attend_nax_f1 != null;
            if (!fused_q) self.rope(q, self.rows, c.heads, c.head_dim, s.pos, freq, false);
            const fm: i32 = if (fused_q) @intCast(fuse_mode) else 0;
            const aa = AttnArgs{ .first_pos = @intCast(self.base), .ring = @intCast(ring_size), .window = c.window, .picks = @intCast(picks), .scale = 1.0 / @sqrt(@as(f32, c.head_dim)), .window_end = window_end, .fuse_out = fm };
            if (tensor_attend) |p| {
                skipping = skips("ds_attend_nax");
                self.ep.*.setPipeline(p);
            } else self.pipe("ds_attend_rows");
            self.buf(q, 0, 0);
            self.buf(ring, 0, 1);
            self.buf(comp, 0, 2);
            self.buf(picks_buf, self.picks0 * picks * 4, 3);
            self.tensor(sink, 4);
            self.buf(o, 0, 5);
            self.args(aa, 6);
            if (tensor_attend != null) {
                self.buf(freq, 0, 7);
                self.buf(if (fm == 2) s.dq else o, 0, 8);
                self.buf(if (fm == 2) s.da else o, 0, 9);
                self.buf(if (fm >= 2) s.sums else o, 0, 10);
                self.groups(.{ c.heads / 32, self.rows, 1 }, .{ 256, 1, 1 });
                if (!fused_q) self.ropeFp8(o, self.rows, s.pos, freq);
                return fm >= 2;
            }
            self.groups(.{ c.heads / 8, self.rows, 1 }, .{ 512, 1, 1 });
            self.rope(o, self.rows, c.heads, c.head_dim, s.pos, freq, true);
            self.fp8(o, self.rows, c.heads * c.head_dim);
            return false;
        }
        const chunks = self.attnChunks(picks, ratio, window_end);
        self.attendSplit(q, ring, comp, picks_buf, picks, chunks, window_end, freq, false);
        self.attendMerge(chunks, sink, o, freq, false);
        return false;
    }

    /// The 16-key chunks a split attention's rows can see: their window, then their visible picks (ds_topk writes a
    /// row's picks first and -1 after; `ratio` 0 or a fixed window end: every pick may be one). Chunks past those hold
    /// no key: each would add zeros to the merge's sums.
    pub fn attnChunks(self: Enc, picks: usize, ratio: usize, window_end: i32) usize {
        const all = (c.window + picks + 15) / 16;
        if (!live_chunks) return all;
        const end = if (window_end >= 0) @as(usize, @intCast(window_end)) + 1 else self.base + self.rows;
        const seen = if (ratio == 0 or window_end >= 0) picks else @min(picks, (self.base + self.rows) / ratio);
        return @max(1, @min(all, (@min(c.window, end) + seen + 15) / 16));
    }

    /// A wide shared forward's attention for one stream's rows on the tensor units (the prompt path's kernel), q
    /// already RoPE'd and o's RoPE and fp8 still to take back (layer.attention does both over all the rows).
    pub fn attendTensor(self: Enc, q: Buffer, ring: Buffer, comp: Buffer, picks_buf: Buffer, picks: usize, sink: wts.Tensor, o: Buffer, freq: Buffer) void {
        const aa = AttnArgs{ .first_pos = @intCast(self.base), .ring = st.ring, .window = c.window, .picks = @intCast(picks), .scale = 1.0 / @sqrt(@as(f32, c.head_dim)), .window_end = -1, .fuse_out = 0 };
        const qo = c.heads * c.head_dim * 2;
        const tensor_attend = self.m.kernels.attend_nax;
        if (tensor_attend) |p| {
            skipping = skips("ds_attend_nax");
            self.ep.*.setPipeline(p);
        } else self.pipe("ds_attend_rows");
        self.at(q, qo, 0);
        self.buf(ring, 0, 1);
        self.buf(comp, 0, 2);
        self.buf(picks_buf, (self.r0 + self.picks0) * picks * 4, 3);
        self.tensor(sink, 4);
        self.at(o, qo, 5);
        self.args(aa, 6);
        if (tensor_attend != null) {
            self.buf(freq, 0, 7);
            self.buf(o, 0, 8);
            self.buf(o, 0, 9);
            self.buf(o, 0, 10);
            self.groups(.{ c.heads / 32, self.rows, 1 }, .{ 256, 1, 1 });
        } else self.groups(.{ c.heads / 8, self.rows, 1 }, .{ 512, 1, 1 });
    }

    /// Single-dispatch batched NAX attention across all streams with fused inverse RoPE + FP8 QDQ (returns true if dispatched).
    pub fn attendTensorBatch(self: Enc, q: Buffer, picks_buf: Buffer, picks: usize, sink: wts.Tensor, o: Buffer, freq: Buffer, layer_i: usize, si: ?usize, fuse_mode: u8) bool {
        const kn = &self.m.kernels;
        const p = (switch (fuse_mode) {
            2 => kn.attend_nax_batch_f2,
            3 => kn.attend_nax_batch_f3,
            else => kn.attend_nax_batch,
        } orelse kn.attend_nax_batch) orelse return false;
        if (self.segs.len == 0 or self.segs.len > max_segs or self.rows > self.s.rows) return false;
        comptime std.debug.assert(@sizeOf(AttnBatchSeg) == 32);
        const seg_slot: usize = if (self.loop_pass == 0) layer_i else c.layers + (self.loop_pass - 1) * loop.core_layers + (layer_i - loop.core_start);
        const seg_base = seg_slot * max_segs;
        const descs = self.s.attn_segs.slice(AttnBatchSeg, seg_base + self.segs.len)[seg_base..];
        var res_ids: [max_segs * 2]mtl.objc.Id = undefined;
        var n_res: usize = 0;
        for (self.segs, 0..) |g, i| {
            const win = g.cache.windowFor(layer_i, self.loop_pass);
            const comp = if (si) |k| g.cache.sources[k].latents else win;
            descs[i] = .{
                .ring = win.gpuAddress(),
                .comp = comp.gpuAddress(),
                .first_pos = @intCast(g.cache.len),
                .r0 = @intCast(g.r0),
                .picks_off = @intCast(g.r0 + self.picks0),
            };
            res_ids[n_res] = win.id;
            n_res += 1;
            if (si != null) {
                res_ids[n_res] = comp.id;
                n_res += 1;
            }
        }
        const fm: i32 = @intCast(fuse_mode);
        const aa = AttnArgs{ .first_pos = 0, .ring = st.ring, .window = c.window, .picks = @intCast(picks), .scale = 1.0 / @sqrt(@as(f32, c.head_dim)), .window_end = -1, .fuse_out = fm };
        skipping = skips("ds_attend_nax");
        self.ep.*.useResources(res_ids[0..n_res], mtl.ResourceUsage.read);
        self.ep.*.setPipeline(p);
        self.buf(q, 0, 0);
        self.buf(picks_buf, 0, 1);
        self.tensor(sink, 2);
        self.buf(o, 0, 3);
        self.args(aa, 4);
        self.buf(freq, 0, 5);
        self.buf(self.s.attn_segs, seg_base * @sizeOf(AttnBatchSeg), 6);
        self.buf(self.s.row_seg, 0, 7);
        self.buf(if (fm == 2) self.s.dq else o, 0, 8);
        self.buf(if (fm == 2) self.s.da else o, 0, 9);
        self.buf(if (fm >= 2) self.s.sums else o, 0, 10);
        self.groups(.{ c.heads / 32, self.rows, 1 }, .{ 256, 1, 1 });
        return true;
    }

    /// Single-dispatch batched NAX attention for DSpark draft stages (eliminates FP32 split/merge PO traffic + ds_rope_fp8).
    pub fn attendStageBatch(self: Enc, q: Buffer, kv: Buffer, picks_buf: Buffer, each: usize, sink: wts.Tensor, o: Buffer, freq: Buffer, reqs: []const @import("draft.zig").DraftSeg, stage: usize, fuse_mode: u8) bool {
        const k = &self.m.kernels;
        const p = (switch (fuse_mode) {
            2 => k.attend_nax_batch_f2,
            3 => k.attend_nax_batch_f3,
            else => k.attend_nax_batch,
        } orelse k.attend_nax_batch) orelse return false;
        if (reqs.len == 0 or reqs.len > max_segs or self.rows > self.s.rows) return false;
        const seg_base = stage * max_segs;
        const descs = self.s.attn_segs.slice(AttnBatchSeg, seg_base + reqs.len)[seg_base..];
        var res_ids: [max_segs + 1]mtl.objc.Id = undefined;
        const kv_addr = kv.gpuAddress();
        for (reqs, 0..) |r, i| {
            const ring_buf = r.cache.stage_rings.?[stage];
            descs[i] = .{
                .ring = ring_buf.gpuAddress(),
                .comp = kv_addr + @as(u64, @intCast(i * each * c.head_dim * 2)),
                .first_pos = @intCast(r.at + 1),
                .r0 = @intCast(i * each),
                .picks_off = @intCast(i * each),
                .win_end = @intCast(r.at),
            };
            res_ids[i] = ring_buf.id;
        }
        res_ids[reqs.len] = kv.id;
        const fm: i32 = @intCast(@max(fuse_mode, 1));
        const aa = AttnArgs{ .first_pos = 0, .ring = st.ring, .window = c.window, .picks = @intCast(each), .scale = 1.0 / @sqrt(@as(f32, c.head_dim)), .window_end = -1, .fuse_out = fm };
        skipping = skips("ds_attend_nax");
        self.ep.*.useResources(res_ids[0 .. reqs.len + 1], mtl.ResourceUsage.read);
        self.ep.*.setPipeline(p);
        self.buf(q, 0, 0);
        self.buf(picks_buf, 0, 1);
        self.tensor(sink, 2);
        self.buf(o, 0, 3);
        self.args(aa, 4);
        self.buf(freq, 0, 5);
        self.buf(self.s.attn_segs, seg_base * @sizeOf(AttnBatchSeg), 6);
        self.buf(self.s.row_seg, 0, 7);
        self.buf(if (fm == 2) self.s.dq else o, 0, 8);
        self.buf(if (fm == 2) self.s.da else o, 0, 9);
        self.buf(if (fm >= 2) self.s.sums else o, 0, 10);
        self.groups(.{ c.heads / 32, self.rows, 1 }, .{ 256, 1, 1 });
        return true;
    }

    /// Fused inverse RoPE + FP8 e4m3 QDQ in place on attention output `o` [rows, 64, 512] (1 pass, bit-exact).
    pub fn ropeFp8(self: Enc, o: Buffer, rows: usize, positions: Buffer, freq: Buffer) void {
        self.pipe("ds_rope_fp8");
        self.at(o, c.heads * c.head_dim * 2, 0);
        self.at(positions, 4, 1);
        self.buf(freq, 0, 2);
        self.groups(.{ c.heads, rows, 1 }, .{ 256, 1, 1 });
    }

    /// Whether this view's rows take the split attention with their partials at their own scratch rows (`apart`).
    pub fn splitApart(self: Enc) bool {
        return !(self.units and self.rows >= nax_rows) and self.r0 + self.rows <= st.split_cap and self.r0 + self.rows <= self.s.rows;
    }

    /// The split attention's first half: the rows' chunk partials. `apart`: at the view's own scratch rows, so several
    /// streams' halves run side by side (`with`).
    pub fn attendSplit(self: Enc, q: Buffer, ring: Buffer, comp: Buffer, picks_buf: Buffer, picks: usize, chunks: usize, window_end: i32, freq: Buffer, apart: bool) void {
        const s = self.s;
        const aa = AttnArgs{ .first_pos = @intCast(self.base), .ring = st.ring, .window = c.window, .picks = @intCast(picks), .scale = 1.0 / @sqrt(@as(f32, c.head_dim)), .window_end = window_end };
        const r: usize = if (apart) self.r0 else 0;
        self.pipe("ds_attend_split");
        self.at(q, c.heads * c.head_dim * 2, 0);
        self.buf(ring, 0, 1);
        self.buf(comp, self.comp_off, 2);
        self.buf(picks_buf, (self.r0 + self.picks0) * picks * 4, 3);
        self.buf(s.attn_po, r * c.heads * st.split_chunks * c.head_dim * 4, 4);
        self.buf(s.attn_ml, r * c.heads * st.split_chunks * 8, 5);
        self.args(aa, 6);
        self.at(s.pos, 4, 7);
        self.buf(freq, 0, 8);
        self.groups(.{ c.heads / split_heads, chunks, self.rows }, .{ split_heads * 32, 1, 1 });
    }

    /// The split attention's second half: the partials merged into the rows' outputs.
    pub fn attendMerge(self: Enc, chunks: usize, sink: wts.Tensor, o: Buffer, freq: Buffer, apart: bool) void {
        const s = self.s;
        const r: usize = if (apart) self.r0 else 0;
        self.pipe("ds_attend_merge");
        self.buf(s.attn_po, r * c.heads * st.split_chunks * c.head_dim * 4, 0);
        self.buf(s.attn_ml, r * c.heads * st.split_chunks * 8, 1);
        self.tensor(sink, 2);
        self.at(o, c.heads * c.head_dim * 2, 3);
        self.args(@as(i32, @intCast(chunks)), 4);
        self.at(s.pos, 4, 5);
        self.buf(freq, 0, 6);
        self.groups(.{ c.heads, self.rows, 1 }, .{ c.head_dim, 1, 1 });
    }

    pub fn rms(self: Enc, x: Buffer, x_off: usize, w: wts.Tensor, y: Buffer, y_off: usize, rows: usize, n: usize) void {
        self.pipe("ds_rms");
        self.buf(x, x_off, 0);
        self.tensor(w, 1);
        self.buf(y, y_off, 2);
        self.args(RowsArgs{ .n = @intCast(n), .x_stride = @intCast(n), .y_stride = @intCast(n), .eps = c.norm_eps }, 3);
        self.groups(.{ rows, 1, 1 }, .{ 256, 1, 1 });
    }

    pub fn rope(self: Enc, x: Buffer, rows: usize, heads: usize, stride: usize, positions: Buffer, freq: Buffer, inverse: bool) void {
        self.pipe("ds_rope");
        self.at(x, heads * stride * 2, 0);
        self.at(positions, 4, 1);
        self.buf(freq, 0, 2);
        self.args(RopeArgs{ .heads = @intCast(heads), .stride = @intCast(stride), .offset = @intCast(stride - c.rope_dim), .inverse = @intFromBool(inverse) }, 3);
        self.threads(.{ c.rope_dim / 2, heads, rows }, .{ c.rope_dim / 2, 1, 1 });
    }

    pub fn fp8(self: Enc, x: Buffer, rows: usize, width: usize) void {
        self.pipe("ds_fp8_qdq");
        self.at(x, width * 2, 0);
        self.threads(.{ rows * width / 32, 1, 1 }, .{ 64, 1, 1 });
    }

    pub fn fp4(self: Enc, x: Buffer, rows: usize, width: usize, e4m3_scale: bool) void {
        self.pipe("ds_fp4_qdq");
        self.at(x, width * 2, 0);
        self.args(@as(i32, @intFromBool(e4m3_scale)), 1);
        self.threads(.{ rows * width / @as(usize, if (e4m3_scale) 16 else 32), 1, 1 }, .{ 64, 1, 1 });
    }

    /// The window keys' tail in place (kv_norm, RoPE, fp8), then into `ring` at their positions when given.
    pub fn kvFinish(self: Enc, kv: Buffer, norm: wts.Tensor, freq: Buffer, ring: ?Buffer) void {
        self.kvFinishRing(kv, norm, freq, ring, st.ring);
    }

    /// `kvFinish` with explicit destination ring size (`st.ring` or `st.prefill_ring`).
    pub fn kvFinishRing(self: Enc, kv: Buffer, norm: wts.Tensor, freq: Buffer, ring: ?Buffer, ring_size: usize) void {
        self.pipe("ds_kv_finish");
        self.at(kv, c.head_dim * 2, 0);
        self.tensor(norm, 1);
        self.at(self.s.pos, 4, 2);
        self.buf(freq, 0, 3);
        if (ring) |r| self.buf(r, 0, 4) else self.at(kv, c.head_dim * 2, 4);
        self.args([2]f32{ c.norm_eps, if (ring != null) @floatFromInt(ring_size) else 0 }, 5);
        self.groups(.{ self.rows, 1, 1 }, .{ 256, 1, 1 });
    }

    /// Copy `count` HD-wide BF16 window rows for positions [start_pos, start_pos + count) between two ring buffers.
    pub fn copyRing(self: Enc, src: Buffer, dst: Buffer, start_pos: usize, count: usize, src_ring: usize, dst_ring: usize) void {
        if (count == 0) return;
        self.pipe("ds_copy_ring");
        self.buf(src, 0, 0);
        self.buf(dst, 0, 1);
        self.args(RingCopyArgs{ .start_pos = @intCast(start_pos), .count = @intCast(count), .src_ring = @intCast(src_ring), .dst_ring = @intCast(dst_ring) }, 2);
        self.threads(.{ c.head_dim, count, 1 }, .{ 256, 1, 1 });
    }

    /// Single-dispatch multi-stream `kvFinish` into each stream's window ring (`stage_idx == null`) or draft stage ring.
    pub fn kvFinishBatch(self: Enc, kv: Buffer, norm: wts.Tensor, freq: Buffer, layer_i: usize, stage_idx: ?usize) void {
        var ring_ptrs: [max_segs]u64 = undefined;
        var res_ids: [max_segs]mtl.objc.Id = undefined;
        for (self.segs, 0..) |g, i| {
            const rb = if (stage_idx) |k| g.cache.stage_rings.?[k] else g.cache.windowFor(layer_i, self.loop_pass);
            ring_ptrs[i] = rb.gpuAddress();
            res_ids[i] = rb.id;
        }
        self.ep.*.useResources(res_ids[0..self.segs.len], mtl.ResourceUsage.write);
        self.pipe("ds_kv_finish_batch");
        self.buf(kv, 0, 0);
        self.tensor(norm, 1);
        self.buf(self.s.pos, 0, 2);
        self.buf(freq, 0, 3);
        self.ep.*.setBytes(std.mem.sliceAsBytes(ring_ptrs[0..self.segs.len]), 4);
        self.buf(self.s.row_seg, 0, 5);
        self.args([2]f32{ c.norm_eps, @floatFromInt(st.ring) }, 6);
        self.groups(.{ self.rows, 1, 1 }, .{ 256, 1, 1 });
    }

    pub fn put(self: Enc, src: Buffer, positions: Buffer, dst: Buffer, rows: usize, width: usize, ring: usize) void {
        self.putAt(src, self.r0 * width * 2, positions, self.r0 * 4, dst, rows, width, ring);
    }

    pub fn putAt(self: Enc, src: Buffer, src_off: usize, positions: Buffer, pos_off: usize, dst: Buffer, rows: usize, width: usize, ring: usize) void {
        self.pipe("ds_put_rows");
        self.buf(src, src_off, 0);
        self.buf(positions, pos_off, 1);
        self.buf(dst, 0, 2);
        self.args(CopyArgs{ .width = @intCast(width), .ring = @intCast(ring) }, 3);
        self.threads(.{ width, rows, 1 }, .{ @min(width, 256), 1, 1 });
    }

    pub fn putF32(self: Enc, src: Buffer, positions: Buffer, dst: Buffer, rows: usize, width: usize, ring: usize) void {
        self.putF32At(src, self.r0 * width * 4, positions, self.r0 * 4, dst, rows, width, ring);
    }

    pub fn putF32At(self: Enc, src: Buffer, src_off: usize, positions: Buffer, pos_off: usize, dst: Buffer, rows: usize, width: usize, ring: usize) void {
        self.pipe("ds_put_rows_f32");
        self.buf(src, src_off, 0);
        self.buf(positions, pos_off, 1);
        self.buf(dst, 0, 2);
        self.args(CopyArgs{ .width = @intCast(width), .ring = @intCast(ring) }, 3);
        self.threads(.{ width, rows, 1 }, .{ @min(width, 256), 1, 1 });
    }

    /// A boundary: (`mixes`) its pre, post and comb, and the streams collapsed with `pre_in`, normed into `normed`.
    pub fn boundary(self: Enc, hc: ?wts.Hc, pre_in: Buffer, pre_out: Buffer, norm: wts.Tensor) void {
        const s = self.s;
        self.settle(); // the boundary before this one's mixes: this one's expand and collapse read them
        if (hc) |h| if (pending_expand and step_boundary) {
            pending_expand = false;
            self.pipe("ds_hc_step");
            self.buf(s.x, 0, 0);
            self.buf(s.branch, 0, 1);
            self.buf(s.post, 0, 2);
            self.buf(s.comb, 0, 3);
            self.buf(pre_in, 0, 4);
            self.tensor(norm, 5);
            self.buf(s.x2, 0, 6);
            self.buf(s.experts, 0, 7);
            self.buf(s.shared, 0, 8);
            self.args([2]i32{ pending_topk, @intCast(self.rows) }, 9);
            self.buf(s.normed, 0, 10);
            self.args(HcArgs{ .eps = c.norm_eps, .hc_eps = c.hc_eps, .iters = c.sinkhorn }, 11);
            pending_topk = 0;
            self.groups(.{ self.rows, 1, 1 }, .{ 1024, 1, 1 });
            std.mem.swap(Buffer, &s.x, &s.x2);
            split_due = .{ .hc = h, .pre_out = pre_out };
            mix_due = true;
            return;
        };
        if (hc) |h| {
            if (pending_expand) {
                pending_expand = false;
                const by_rows = self.rows >= mix_rows; // a chunk's rows four to a threadgroup, FN read once for them
                if (by_rows) self.pipe("ds_hc_expand_mix_rows") else self.pipe("ds_hc_expand_mix");
                self.buf(s.x, 0, 0);
                self.buf(s.branch, 0, 1);
                self.buf(s.post, 0, 2);
                self.buf(s.comb, 0, 3);
                self.tensor(h.fn_, 4);
                self.buf(s.hc_part, 0, 5);
                self.buf(s.x2, 0, 6);
                self.buf(s.experts, 0, 7);
                self.buf(s.shared, 0, 8);
                self.args([2]i32{ pending_topk, @intCast(self.rows) }, 9);
                pending_topk = 0;
                const grid: [2]usize = if (by_rows) .{ c.hidden / 1024, (self.rows + 3) / 4 } else .{ c.hc * c.hidden / 1024, self.rows };
                self.groups(.{ grid[0], grid[1], 1 }, .{ 256, 1, 1 });
                std.mem.swap(Buffer, &s.x, &s.x2);
            } else if (self.rows >= 64) {
                self.pipe("ds_hc_mix_part_tiled");
                self.buf(s.x, 0, 0);
                self.tensor(h.fn_, 1);
                self.buf(s.hc_part, 0, 2);
                self.args(@as(i32, @intCast(self.rows)), 3);
                self.groups(.{ c.hc * c.hidden / 1024, (self.rows + 15) / 16, 1 }, .{ 256, 1, 1 });
            } else {
                self.pipe("ds_hc_mix_part");
                self.buf(s.x, 0, 0);
                self.tensor(h.fn_, 1);
                self.buf(s.hc_part, 0, 2);
                self.groups(.{ c.hc * c.hidden / 1024, self.rows, 1 }, .{ 256, 1, 1 });
            }
        } else self.flush();
        if (hc != null) self.pipe("ds_hc_boundary") else self.pipe("ds_hc_collapse");
        self.buf(s.x, 0, 0);
        if (hc) |h| {
            self.buf(s.hc_part, 0, 1);
            self.tensor(h.base, 2);
            self.tensor(h.scale, 3);
        } else {
            self.buf(s.x, 0, 1);
            self.buf(s.x, 0, 2);
            self.buf(s.x, 0, 3);
        }
        self.buf(pre_in, 0, 4);
        self.tensor(norm, 5);
        self.args(HcArgs{ .eps = c.norm_eps, .hc_eps = c.hc_eps, .iters = c.sinkhorn }, 6);
        self.buf(pre_out, 0, 7);
        self.buf(s.post, 0, 8);
        self.buf(s.comb, 0, 9);
        self.buf(s.normed, 0, 10);
        self.groups(.{ self.rows, 1, 1 }, .{ 1024, 1, 1 });
    }

    /// A stepped boundary's mix sums, beside the stage just encoded (the first after the boundary).
    pub fn mixNow(self: Enc) void {
        if (split_due == null or !mix_due) return;
        self.with();
        self.mixPart();
    }

    /// A stepped boundary's split, beside the stage just encoded (the one after `mixNow`'s).
    pub fn splitNow(self: Enc) void {
        if (split_due == null or mix_due) return;
        self.with();
        self.splitMixes();
    }

    /// Whatever a stepped boundary still owes, each behind its own barrier: before anything reads its pre, post or comb.
    pub fn settle(self: Enc) void {
        if (split_due == null) return;
        if (mix_due) self.mixPart();
        self.splitMixes();
    }

    fn mixPart(self: Enc) void {
        const s = self.s;
        mix_due = false;
        if (self.rows >= 64) {
            self.pipe("ds_hc_mix_part_tiled");
            self.buf(s.x, 0, 0);
            self.tensor(split_due.?.hc.fn_, 1);
            self.buf(s.hc_part, 0, 2);
            self.args(@as(i32, @intCast(self.rows)), 3);
            self.groups(.{ c.hc * c.hidden / 1024, (self.rows + 15) / 16, 1 }, .{ 256, 1, 1 });
            return;
        }
        self.pipe("ds_hc_mix_part");
        self.buf(s.x, 0, 0);
        self.tensor(split_due.?.hc.fn_, 1);
        self.buf(s.hc_part, 0, 2);
        self.groups(.{ c.hc * c.hidden / 1024, self.rows, 1 }, .{ 256, 1, 1 });
    }

    fn splitMixes(self: Enc) void {
        const s = self.s;
        const due = split_due.?;
        split_due = null;
        self.pipe("ds_hc_split");
        self.buf(s.hc_part, 0, 0);
        self.tensor(due.hc.base, 1);
        self.tensor(due.hc.scale, 2);
        self.args(HcArgs{ .eps = c.norm_eps, .hc_eps = c.hc_eps, .iters = c.sinkhorn }, 3);
        self.buf(due.pre_out, 0, 4);
        self.buf(s.post, 0, 5);
        self.buf(s.comb, 0, 6);
        self.groups(.{ self.rows, 1, 1 }, .{ 32, 1, 1 });
    }

    /// The sublayer's branch into the streams, deferred to the next boundary (or `flush`).
    pub fn expand(self: Enc) void {
        _ = self;
        pending_expand = true;
    }

    /// A deferred expand, now: before anything but a mixing boundary reads the streams.
    pub fn flush(self: Enc) void {
        self.settle();
        if (!pending_expand) return;
        pending_expand = false;
        const s = self.s;
        self.pipe("ds_hc_expand");
        self.buf(s.x, 0, 0);
        self.buf(s.branch, 0, 1);
        self.buf(s.post, 0, 2);
        self.buf(s.comb, 0, 3);
        self.buf(s.experts, 0, 4);
        self.buf(s.shared, 0, 5);
        self.args(pending_topk, 6);
        pending_topk = 0;
        self.threads(.{ c.hidden, self.rows, 1 }, .{ 256, 1, 1 });
    }
};

/// The groups this call completes at `ratio`: [first, end) (a group's last position is inside the call).
pub fn completed(base: usize, rows: usize, ratio: usize) [2]usize {
    return .{ base / ratio, (base + rows) / ratio };
}

pub fn run(m: *Model, s: *st.Scratch, cache: *st.Cache, tokens: []const u32, head: Head, dump: ?Dump) !void {
    return runWith(m, s, cache, tokens, head, dump, null);
}

/// `run` over prompt rows that may lie in image spans (`vis`): their rows are the tower's, not the token embedding.
pub fn runWith(m: *Model, s: *st.Scratch, cache: *st.Cache, tokens: []const u32, head: Head, dump: ?Dump, vis: ?*const Vis) !void {
    return runSegs(m, s, &.{.{ .cache = cache, .tokens = tokens }}, head, dump, vis, null, false, null);
}

/// `runWith` for a prompt pass's chunk: `next`, the chunk after it, has its engram rows gathered while this one runs.
pub fn runChunk(m: *Model, s: *st.Scratch, cache: *st.Cache, tokens: []const u32, head: Head, vis: ?*const Vis, next: ?Next) !void {
    return runSegs(m, s, &.{.{ .cache = cache, .tokens = tokens }}, head, null, vis, next, false, null);
}

/// A prompt pass's chunk through the encoder layers alone: every row's state below `st.dec_first`, that layer's
/// compressed keys, and its inputs kept in `carry` for `runTail`. The decoder's windows are not touched.
pub fn runEncoder(m: *Model, s: *st.Scratch, cache: *st.Cache, tokens: []const u32, next: ?Next, carry: *st.Carry) !void {
    return runSegs(m, s, &.{.{ .cache = cache, .tokens = tokens }}, .none, null, null, next, false, carry);
}

/// A stream's rows in a forward: its cache, its tokens, from scratch row `r0` (the rows of the streams before it).
pub const Seg = struct { cache: *st.Cache, tokens: []const u32, r0: usize = 0 };

/// Several streams' rows in one forward, each stream's attention on its own rows (row kernels: each matches alone).
pub fn many(m: *Model, s: *st.Scratch, segs: []const Seg, head: Head) !void {
    return runSegs(m, s, segs, head, null, null, null, false, null);
}

/// Several streams' whole prompts in one pass on the tensor units, as each alone takes them (each of `nax_rows`
/// rows or more): every stream's last row's logits to its cache.
pub fn manyPrompts(m: *Model, s: *st.Scratch, segs: []const Seg) !void {
    for (segs) |g| if (g.tokens.len < nax_rows) return error.DeepseekSharedForward;
    return runSegs(m, s, segs, .lasts, null, null, null, true, null);
}

fn runSegs(m: *Model, s: *st.Scratch, segs: []const Seg, head: Head, dump: ?Dump, vis: ?*const Vis, next: ?Next, prompts: bool, carry: ?*st.Carry) !void {
    if (carry != null and (segs.len != 1 or head != .none or dump != null or vis != null)) return error.DeepseekSharedForward;
    const row_cap: usize = if (carry != null and segs.len == 1) st.max_enc_rows else st.max_rows;
    var rows: usize = 0;
    for (segs) |g| {
        if (g.r0 != rows or g.tokens.len == 0 or g.tokens.len > row_cap) return error.DeepseekRowsExceeded;
        if (g.cache.len + g.tokens.len > g.cache.capacity) return error.DeepseekCacheFull;
        rows += g.tokens.len;
    }
    if (rows == 0 or rows > s.rows) return error.DeepseekRowsExceeded;
    if (head == .all and rows > s.logit_rows) return error.DeepseekRowsExceeded;
    if (segs.len > 1 and (vis != null or dump != null or head == .last)) return error.DeepseekSharedForward;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();

    // host side: ids, positions, the engram history and lookups, the first collapse (copy 0)
    var images = false;
    var dsts: [c.engram_layers.len][]u16 = undefined;
    var host: f64 = 0;
    // a lone chunk gathered ahead (runChunk's `next` the call before) keeps its ids and rows; the rest is gathered now
    const ready = segs.len == 1 and ahead.preparedFor(s, segs[0]);
    if (ready) s.engram_set = s.prepared.?.set;
    s.prepared = null;
    const row_seg_slice = s.row_seg.slice(u8, rows);
    for (segs, 0..) |g, seg_i| {
        const base = g.cache.len;
        const n = g.tokens.len;
        @memset(row_seg_slice[g.r0..][0..n], @intCast(seg_i));
        for (s.ids.slice(u32, g.r0 + n)[g.r0..], g.tokens) |*d, t| d.* = t;
        for (s.pos.slice(i32, g.r0 + n)[g.r0..], 0..) |*p, i| p.* = @intCast(base + i);
        if (!ready) g.cache.engram_ids.shrinkRetainingCapacity(base);
        if (g.cache.emitted.items.len > base) g.cache.emitted.shrinkRetainingCapacity(base);
        while (g.cache.emitted.items.len < base) g.cache.emitted.appendAssumeCapacity(0xFFFFFFFF);
        for (g.tokens, s.img.slice(i32, g.r0 + n)[g.r0..], s.img_code.slice(i32, g.r0 + n)[g.r0..], 0..) |t, *flag, *code, i| {
            code.* = Vis.code(vis, base + i);
            flag.* = @intFromBool(code.* != -1);
            images = images or code.* != -1;
            if (!ready) g.cache.engram_ids.appendAssumeCapacity(m.engram.compress(t, code.* == -1)); // image rows end every n-gram
            g.cache.emitted.appendAssumeCapacity(t);
        }
    }
    // the engram rows (layers 1 and 14 read them): gathered on the host once the first layer is on the GPU, when the
    // forward goes in parts (`early`); else now. When `ready and next != null` (streaming multi-chunk prefill), skip
    // splitting into parts so the entire chunk commits at once and `ahead.prepare` overlaps 100% of all 20 GPU layers
    // instead of only the final ~200 ms tail (eliminating ~900 ms GPU idle stalls during cold Engram page faults!).
    const early = commit_early and !(ready and next != null) and m.order != null and profile == null and dump == null and timing == null;
    var ahead_done = false;
    var ahead_s: f64 = 0;
    var mid_gpu_s: f64 = 0;
    if (!early and !ready) host += try gatherEngram(m, s, segs, &dsts);
    if (profile) |p| p[10] += host;
    for (s.pre[0].slice(f32, rows * c.hc), 0..) |*v, i| v.* = if (i % c.hc == 0) 1 else 0;

    var t_start: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &t_start);
    var cb = m.queue.commandBuffer();
    const w = &m.weights;
    var e = cb.compute(.concurrent);
    var sent: [8]mtl.CommandBuffer = undefined; // the parts already committed (`early`)
    var sent_n: usize = 0;
    comptime std.debug.assert(std.mem.indexOfScalar(usize, &c.engram_layers, 0) == null);
    pending_expand = false;
    clearMixes();
    pending_topk = 0;
    const wide_round = wide and !prompts and segs.len > 1 and segs.len >= wide_streams and rows >= wide_rows and rows >= nax_rows;
    // a wide engine's prompt chunk (a lone stream's, or several prompts' pass): a wide round's projections and experts
    const wide_chunk = wide and wide_prompts and rows >= nax_rows and (segs.len == 1 or prompts);
    const x: Enc = .{ .ep = &e, .cbp = &cb, .m = m, .s = s, .rows = rows, .base = segs[0].cache.len, .units = rows >= nax_rows and (segs.len == 1 or prompts or wide_round), .prompts = prompts, .segs = segs, .split = (wide_round or wide_chunk) and split_depth, .few = wide_round or wide_chunk, .capture_last_only = head != .all };
    x.pipe("ds_embed");
    x.buf(s.ids, 0, 0);
    x.tensor(w.embed, 1);
    x.buf(s.x, 0, 2);
    x.threads(.{ c.hidden, rows, 1 }, .{ 256, 1, 1 });
    if (images) {
        const v = &(m.vision orelse return error.NoVisionTower);
        x.pipe("ds_put_image");
        x.buf(s.x, 0, 0);
        x.buf(s.img_code, 0, 1);
        x.buf(vis.?.rows, 0, 2);
        x.tensor(v.start, 3);
        x.tensor(v.end, 4);
        x.tensor(v.newline, 5);
        x.threads(.{ c.hidden, rows, 1 }, .{ 256, 1, 1 });
    }
    const drafting = w.stages != null and w.dfly2 == null and for (segs) |g| {
        if (g.cache.stage_rings == null) break false;
    } else true;
    const loop_ptr: ?*const loop.LoopAdapter = if (carry == null) (if (m.loop_adapter) |*la| (if (la.active()) la else null) else null) else null;
    if (loop_ptr) |la| {
        // Prelude: layers 0..23 (stock, no LoRA)
        for (0..loop.core_start) |i| {
            if (i < c.draft_targets[0]) for (0..dummy_stages) |_| {
                x.pipe("ds_stream_mean");
                x.buf(s.x, 0, 0);
                x.buf(s.mh, 0, 1);
                x.args([2]i32{ 0, @intCast(c.draft_targets.len * c.hidden) }, 2);
                x.threads(.{ c.hidden, 1, 1 }, .{ 256, 1, 1 });
            };
            try layer.block(x, i, &w.layers[i]);
            if (early and i % part_layers == 0 and sent_n < sent.len) {
                e.end();
                m.order_at += 1;
                cb.signalEvent(m.order.?, m.order_at);
                cb.commit();
                sent[sent_n] = cb;
                sent_n += 1;
                if (i == 0 and !ready) _ = try gatherEngram(m, s, segs, &dsts);
                cb = m.queue.commandBuffer();
                cb.waitForEvent(m.order.?, m.order_at);
                e = cb.compute(.concurrent);
            }
            if (dump) |d| {
                x.flush();
                e.end();
                cb.commit();
                cb.wait();
                if (cb.status() != .completed) return error.DeepseekGpuFailed;
                @memcpy(d.layers[i].contents()[0 .. rows * c.hc * c.hidden * 2], s.x.contents()[0 .. rows * c.hc * c.hidden * 2]);
                cb = m.queue.commandBuffer();
                e = cb.compute(.concurrent);
            }
        }
        // Materialize h_23 and ffn_pre_23 as the recurrent anchor
        x.flush();
        x.pipe("ds_copy_rows");
        x.buf(s.x, 0, 0);
        x.buf(s.loop_anchor_x.?, 0, 1);
        x.args(@as(i32, c.hc * c.hidden), 2);
        x.threads(.{ c.hc * c.hidden, rows, 1 }, .{ 256, 1, 1 });
        x.with();
        x.pipe("ds_copy_rows");
        x.buf(s.pre[0], 0, 0);
        x.buf(s.loop_anchor_pre.?, 0, 1);
        x.args(@as(i32, c.hc * 2), 2);
        x.threads(.{ c.hc * 2, rows, 1 }, .{ c.hc * 2, 1, 1 });

        // Recurrent core: layers 24..35 run `la.depth` passes (pass 0 stock; pass >= 1 WorkspaceEntry + isolated SWA + core LoRA)
        for (0..la.depth) |pass| {
            if (pass >= 1) {
                if (la.omega != 0.0 and pass == la.depth - 1) {
                    x.pipe("ds_copy_rows");
                    x.buf(s.x, 0, 0);
                    x.buf(s.loop_prev_x.?, 0, 1);
                    x.args(@as(i32, c.hc * c.hidden), 2);
                    x.threads(.{ c.hc * c.hidden, rows, 1 }, .{ 256, 1, 1 });
                }
                loop.applyEntry(x, la.entryForPass(pass));
                x.with();
                x.pipe("ds_copy_rows");
                x.buf(s.loop_anchor_pre.?, 0, 0);
                x.buf(s.pre[0], 0, 1);
                x.args(@as(i32, c.hc * 2), 2);
                x.threads(.{ c.hc * 2, rows, 1 }, .{ c.hc * 2, 1, 1 });
            }
            for (loop.core_start..loop.core_end) |i| {
                var xp = x;
                xp.loop_pass = pass;
                xp.lora = if (pass >= 1) &la.core[i - loop.core_start] else null;
                xp.lora_scale = la.lora_scale;
                xp.capture_dfly_picks = (pass == la.depth - 1);
                try layer.block(xp, i, &w.layers[i]);
                if (early and pass == 0 and i % part_layers == 0 and sent_n < sent.len) {
                    e.end();
                    m.order_at += 1;
                    cb.signalEvent(m.order.?, m.order_at);
                    cb.commit();
                    sent[sent_n] = cb;
                    sent_n += 1;
                    cb = m.queue.commandBuffer();
                    cb.waitForEvent(m.order.?, m.order_at);
                    e = cb.compute(.concurrent);
                }
                if (dump) |d| if (pass == la.depth - 1) {
                    x.flush();
                    e.end();
                    cb.commit();
                    cb.wait();
                    if (cb.status() != .completed) return error.DeepseekGpuFailed;
                    @memcpy(d.layers[i].contents()[0 .. rows * c.hc * c.hidden * 2], s.x.contents()[0 .. rows * c.hc * c.hidden * 2]);
                    cb = m.queue.commandBuffer();
                    e = cb.compute(.concurrent);
                };
            }
            x.flush();
        }
        // Optional LoopCD-Hidden contrast before coda
        if (la.omega != 0.0) {
            loop.applyLoopCd(x, la.omega);
        }
        // Coda: layers 36..39 with coda LoRA (and normal DSpark draft_targets capture on 37..39)
        for (loop.coda_start..c.layers) |i| {
            if (drafting) if (std.mem.indexOfScalar(usize, &c.draft_targets, i)) |t| {
                x.flush();
                x.pipe("ds_stream_mean");
                x.buf(s.x, 0, 0);
                x.buf(s.mh, 0, 1);
                x.args([2]i32{ @intCast(t * c.hidden), @intCast(c.draft_targets.len * c.hidden) }, 2);
                x.threads(.{ c.hidden, rows, 1 }, .{ 256, 1, 1 });
            };
            var xc = x;
            xc.loop_pass = 0;
            xc.lora = &la.coda[i - loop.coda_start];
            xc.lora_scale = la.lora_scale;
            xc.capture_dfly_picks = true;
            try layer.block(xc, i, &w.layers[i]);
            if (dump) |d| {
                x.flush();
                e.end();
                cb.commit();
                cb.wait();
                if (cb.status() != .completed) return error.DeepseekGpuFailed;
                @memcpy(d.layers[i].contents()[0 .. rows * c.hc * c.hidden * 2], s.x.contents()[0 .. rows * c.hc * c.hidden * 2]);
                cb = m.queue.commandBuffer();
                e = cb.compute(.concurrent);
            }
        }
    } else for (&w.layers, 0..) |*l, i| {
        if (carry) |keep| if (i == st.dec_first) {
            // the decoder layers wait for the pass's end (`runTail`): this layer's inputs are kept by position, and its
            // compressor, the last KV source's, takes every row now (the boundary as the layer itself takes it)
            x.flush();
            const keep_n = @min(rows, st.ring);
            const keep_off = rows - keep_n;
            x.putAt(s.x, keep_off * c.hc * c.hidden * 2, s.pos, keep_off * 4, keep.x, keep_n, c.hc * c.hidden, st.ring);
            x.with();
            x.putF32At(s.pre[0], keep_off * c.hc * 4, s.pos, keep_off * 4, keep.pre, keep_n, c.hc, st.ring);
            x.boundary(l.hc_attn, s.pre[0], s.pre[1], l.attn_norm);
            try x.cut(0);
            try idx.compress(x, c.kv_sources.len - 1, c.ratios[i], l.attn.compressor.?, l.attn.indexer.?, m.freq(i));
            try x.cut(2);
            break;
        };
        if (drafting) if (std.mem.indexOfScalar(usize, &c.draft_targets, i)) |t| {
            // the draft head reads its target layers' attention inputs: the mean of the four streams
            x.flush();
            x.pipe("ds_stream_mean");
            x.buf(s.x, 0, 0);
            x.buf(s.mh, 0, 1);
            x.args([2]i32{ @intCast(t * c.hidden), @intCast(c.draft_targets.len * c.hidden) }, 2);
            x.threads(.{ c.hidden, rows, 1 }, .{ 256, 1, 1 });
        };
        if (i < c.draft_targets[0]) for (0..dummy_stages) |_| {
            x.pipe("ds_stream_mean");
            x.buf(s.x, 0, 0);
            x.buf(s.mh, 0, 1);
            x.args([2]i32{ 0, @intCast(c.draft_targets.len * c.hidden) }, 2);
            x.threads(.{ c.hidden, 1, 1 }, .{ 256, 1, 1 });
        };
        try layer.block(x, i, l);
        // Split large (>max_rows) encoder chunks at layer 9 into two ~700 ms waited command buffers so macOS IOGPU
        // never triggers its >1s preemption stall (~850 ms), overlapping ahead.prepare inside Part A.
        if (carry != null and rows > st.max_rows and i == 9 and profile == null and dump == null) {
            x.settle();
            e.end();
            cb.commit();
            if (next) |nx| if (segs.len == 1 and !ahead_done) {
                var a0: std.c.timespec = undefined;
                _ = std.c.clock_gettime(.MONOTONIC, &a0);
                ahead.prepare(m, s, segs[0].cache, segs[0].cache.len + rows, nx);
                var a1: std.c.timespec = undefined;
                _ = std.c.clock_gettime(.MONOTONIC, &a1);
                ahead_s = secs(a0, a1);
                ahead_done = true;
            };
            cb.wait();
            if (cb.status() != .completed) {
                if (cb.failure()) |why| std.log.err("deepseek_v41: encoder part A failed: {s}", .{why});
                return error.DeepseekGpuFailed;
            }
            mid_gpu_s += cb.gpuSeconds();
            cb = m.queue.commandBuffer();
            e = cb.compute(.concurrent);
        }
        if (early and i % part_layers == 0 and i + 1 < c.layers and sent_n < sent.len and !(carry != null and rows > st.max_rows and i > 0)) {
            // this much goes to the GPU now: it runs while the host gathers the engram rows (after layer 0, which
            // reads none) and encodes the layers after
            e.end();
            m.order_at += 1;
            cb.signalEvent(m.order.?, m.order_at); // the next part waits for this one's end: the buffers are untracked
            cb.commit();
            sent[sent_n] = cb;
            sent_n += 1;
            if (i == 0 and !ready) _ = try gatherEngram(m, s, segs, &dsts);
            cb = m.queue.commandBuffer();
            cb.waitForEvent(m.order.?, m.order_at);
            e = cb.compute(.concurrent);
        }
        if (dump) |d| { // the streams after each block: the buffers are untracked, so each block completes first
            x.flush();
            e.end();
            cb.commit();
            cb.wait();
            if (cb.status() != .completed) return error.DeepseekGpuFailed;
            @memcpy(d.layers[i].contents()[0 .. rows * c.hc * c.hidden * 2], s.x.contents()[0 .. rows * c.hc * c.hidden * 2]);
            cb = m.queue.commandBuffer();
            e = cb.compute(.concurrent);
        }
    }
    if (drafting and carry == null) dspark.condition(x);
    try x.cut(0);
    // the last block's FFN pre collapses the streams for the head
    if (carry == null) x.boundary(null, s.pre[0], s.pre[1], w.norm);
    switch (head) {
        .none => {},
        .last => x.linear(w.head, s.normed, (rows - 1) * c.hidden * 2, s.logits, 0, 1),
        .all => {
            x.linear(w.head, s.normed, 0, s.logits, 0, rows);
            if (gpu_pick) { // each row's greedy token found here: the host reads four bytes a row, not its 129,280 logits
                x.pipe("ds_argmax");
                x.buf(s.logits, 0, 0);
                x.buf(s.argmax, 0, 1);
                x.args(@as(i32, c.vocab), 2);
                x.groups(.{ rows, 1, 1 }, .{ 1024, 1, 1 });
            }
        },
        .lasts => if (segs.len > 1 and wide) {
            // Single-read batched LM head for multi-prompt bursts (gathers each stream's last normed row into dead s.x)
            var last_idx: [max_segs]i32 = undefined;
            for (segs, 0..) |g, i| last_idx[i] = @intCast(g.r0 + g.tokens.len - 1);
            x.pipe("ds_take_rows");
            x.buf(s.normed, 0, 0);
            x.ep.*.setBytes(std.mem.sliceAsBytes(last_idx[0..segs.len]), 1);
            x.buf(s.x, 0, 2);
            x.args(CopyArgs{ .width = c.hidden, .ring = 0 }, 3);
            x.threads(.{ c.hidden, segs.len, 1 }, .{ 256, 1, 1 });
            x.linear(w.head, s.x, 0, s.logits, 0, segs.len);
        } else for (segs, 0..) |g, i| x.linear(w.head, s.normed, (g.r0 + g.tokens.len - 1) * c.hidden * 2, s.logits, i * c.vocab * 2, 1),
    }
    e.end();
    var t_commit: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &t_commit);
    cb.commit();
    if (next) |nx| if (segs.len == 1 and !ahead_done) { // the next chunk's engram rows, on the host while the GPU runs this one
        var a0: std.c.timespec = undefined;
        _ = std.c.clock_gettime(.MONOTONIC, &a0);
        ahead.prepare(m, s, segs[0].cache, segs[0].cache.len + rows, nx);
        var a1: std.c.timespec = undefined;
        _ = std.c.clock_gettime(.MONOTONIC, &a1);
        ahead_s = secs(a0, a1);
    };
    if (profile) |p| p[11] += ahead_s;
    cb.wait();
    var gpu_s: f64 = mid_gpu_s + cb.gpuSeconds();
    for (sent[0..sent_n]) |part| gpu_s += part.gpuSeconds();
    last_pass_ms = .{ host * 1e3, gpu_s * 1e3, ahead_s * 1e3 };
    var parts_ok = true;
    for (sent[0..sent_n], 0..) |part, k| if (part.status() != .completed) {
        if (part.failure()) |why| std.log.err("deepseek_v41: the forward's part {d} of {d} failed: {s}", .{ k, sent_n + 1, why });
        parts_ok = false;
    };
    if (!parts_ok) {
        if (cb.failure()) |why| std.log.err("deepseek_v41: the forward's last part: {s}", .{why});
        return error.DeepseekGpuFailed;
    }
    if (profile) |p| p[9] += cb.gpuSeconds();
    if (timing) |t| {
        var t_end: std.c.timespec = undefined;
        _ = std.c.clock_gettime(.MONOTONIC, &t_end);
        t[0] += secs(t_start, t_commit);
        t[1] += cb.gpuSeconds();
        t[2] += secs(t_start, t_end);
    }
    if (cb.status() != .completed) {
        if (cb.failure()) |why| std.log.err("deepseek_v41: the forward failed: {s}", .{why});
        return error.DeepseekGpuFailed;
    }
    for (segs, 0..) |g, seg_i| {
        const n = g.tokens.len;
        g.cache.len += n;
        if (head != .none) {
            const last = if (head == .last) 0 else if (head == .lasts) seg_i else g.r0 + n - 1;
            @memcpy(g.cache.logits.contents()[0 .. c.vocab * 2], (s.logits.contents() + last * c.vocab * 2)[0 .. c.vocab * 2]);
            if (w.dfly2 != null and g.cache.dfly_hidden != null and g.cache.dfly_picks != null) {
                const h_row = g.r0 + n - 1;
                const p_row = if (head == .all) h_row else seg_i;
                @memcpy(g.cache.dfly_hidden.?.contents()[0 .. c.hidden * 2], (s.normed.contents() + h_row * c.hidden * 2)[0 .. c.hidden * 2]);
                for (0..c.stages) |di| {
                    @memcpy(g.cache.dfly_picks.?[di].contents()[0 .. st.picks * 4], (s.dfly_picks_win[di].contents() + p_row * st.picks * 4)[0 .. st.picks * 4]);
                }
            }
        }
        g.cache.last_start = g.cache.len - n;
        g.cache.last_rows = n;
        g.cache.last_r0 = g.r0;
    }
}

/// A prompt pass's decoder layers, once: where the pass ends, or where it keeps a state. `cache` holds the encoder's
/// state up to its `len` (`runEncoder`); the decoder's windows were whole `span` rows before that (the pass's start,
/// or its last tail). `tokens`: the prompt's last rows, as many as the tail takes (min(span, tailRows(dec_first))).
///
/// Layers from `st.dec_first` on hold only their window keys, and a row's window reaches 127 rows back in its layer's
/// inputs. So layer L takes the last `st.tailRows(L)` rows (the first of them see too little of their windows and
/// come out wrong, which is all that reads them: the rows the next set keeps are whole), down to the last layer's
/// 128 window keys and the last row's logits. A span no longer than a layer's rows drops none there: every row since
/// the windows were whole, over those windows. An index source's picks and the candidates stay where their layer
/// wrote them: the layers after read them past the rows dropped since (`Enc.picks0`, `Enc.keep0`).
pub fn runTail(m: *Model, s: *st.Scratch, cache: *st.Cache, tokens: []const u32, carry: *st.Carry, head: Head) !void {
    const end = cache.len;
    const n0 = tokens.len;
    if (n0 == 0 or n0 > s.rows or n0 > end or n0 > st.tailRows(st.dec_first) or head == .all or head == .lasts) return error.DeepseekRowsExceeded;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    defer cache.len = end; // the encoder is at `end`; while the tail is encoded, the cache reads as its rows' start

    for (s.pos.slice(i32, n0), 0..) |*p, i| p.* = @intCast(end - n0 + i);
    @memset(s.img.slice(i32, n0), 0); // a pass with images takes no tail
    @memset(s.img_code.slice(i32, n0), -1);

    var t_start: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &t_start);
    var cb = m.queue.commandBuffer();
    const w = &m.weights;
    var e = cb.compute(.concurrent);
    pending_expand = false;
    clearMixes();
    pending_topk = 0;
    const wide_chunk = wide and wide_prompts and n0 >= nax_rows;
    var seg = [1]Seg{.{ .cache = cache, .tokens = tokens }};
    var x: Enc = .{ .ep = &e, .cbp = &cb, .m = m, .s = s, .rows = n0, .base = end - n0, .units = n0 >= nax_rows, .segs = &seg, .split = wide_chunk and split_depth, .few = wide_chunk, .capture_last_only = true };
    // the rows' layer inputs back from their rings
    x.pipe("ds_take_rows");
    x.buf(carry.x, 0, 0);
    x.buf(s.pos, 0, 1);
    x.buf(s.x, 0, 2);
    x.args(CopyArgs{ .width = c.hc * c.hidden, .ring = st.ring }, 3);
    x.threads(.{ c.hc * c.hidden, n0, 1 }, .{ 256, 1, 1 });
    x.with();
    x.pipe("ds_take_rows");
    x.buf(carry.pre, 0, 0);
    x.buf(s.pos, 0, 1);
    x.buf(s.pre[0], 0, 2);
    x.args(CopyArgs{ .width = c.hc * 2, .ring = st.ring }, 3);
    x.threads(.{ c.hc * 2, n0, 1 }, .{ c.hc * 2, 1, 1 });

    const drafting = w.stages != null and w.dfly2 == null and cache.stage_rings != null;
    const last_rows = @min(n0, st.tailRows(c.layers - 1)); // the last layer's rows: the draft head's too
    for (w.layers[st.dec_first..], st.dec_first..) |*l, i| {
        {
            const want = @min(x.rows, st.tailRows(i));
            if (want < x.rows) {
                // this layer's rows to the front: the streams, the carried collapse, the positions
                const d = x.rows - want;
                x.flush();
                x.pipe("ds_copy_rows");
                x.buf(s.x, d * c.hc * c.hidden * 2, 0);
                x.buf(s.x2, 0, 1);
                x.args(@as(i32, c.hc * c.hidden), 2);
                x.threads(.{ c.hc * c.hidden, want, 1 }, .{ 256, 1, 1 });
                x.with();
                x.pipe("ds_copy_rows");
                x.buf(s.pre[0], d * c.hc * 4, 0);
                x.buf(s.pre[1], 0, 1);
                x.args(@as(i32, c.hc * 2), 2);
                x.threads(.{ c.hc * 2, want, 1 }, .{ c.hc * 2, 1, 1 });
                x.with();
                x.pipe("ds_iota");
                x.buf(s.pos, 0, 0);
                x.args(@as(i32, @intCast(end - want)), 1);
                x.threads(.{ want, 1, 1 }, .{ @min(want, 256), 1, 1 });
                std.mem.swap(Buffer, &s.x, &s.x2);
                std.mem.swap(Buffer, &s.pre[0], &s.pre[1]);
                x.keep0 += d;
                x.picks0 += d;
                x.rows = want;
                x.base = end - want;
                seg[0].tokens = tokens[n0 - want ..];
            }
            if (c.isIndexSource(i)) x.picks0 = 0; // this layer makes its rows' picks
            cache.len = x.base;
        }
        if (drafting) if (std.mem.indexOfScalar(usize, &c.draft_targets, i)) |t| {
            // the draft head reads the last layer's rows of each target's inputs: their means side by side
            x.flush();
            x.pipe("ds_stream_mean");
            x.buf(s.x, (x.rows - last_rows) * c.hc * c.hidden * 2, 0);
            x.buf(s.mh, 0, 1);
            x.args([2]i32{ @intCast(t * c.hidden), @intCast(c.draft_targets.len * c.hidden) }, 2);
            x.threads(.{ c.hidden, last_rows, 1 }, .{ 256, 1, 1 });
        };
        try layer.block(x, i, l);
    }
    if (drafting) dspark.condition(x);
    try x.cut(0);
    if (head == .last) {
        x.boundary(null, s.pre[0], s.pre[1], w.norm);
        x.linear(w.head, s.normed, (x.rows - 1) * c.hidden * 2, s.logits, 0, 1);
    }
    e.end();
    var t_commit: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &t_commit);
    cb.commit();
    cb.wait();
    if (profile) |p| p[9] += cb.gpuSeconds();
    if (timing) |t| {
        var t_end: std.c.timespec = undefined;
        _ = std.c.clock_gettime(.MONOTONIC, &t_end);
        t[0] += secs(t_start, t_commit);
        t[1] += cb.gpuSeconds();
        t[2] += secs(t_start, t_end);
    }
    if (cb.status() != .completed) {
        if (cb.failure()) |why| std.log.err("deepseek_v41: a prompt pass's tail failed: {s}", .{why});
        return error.DeepseekGpuFailed;
    }
    if (head == .last) {
        @memcpy(cache.logits.contents()[0 .. c.vocab * 2], s.logits.contents()[0 .. c.vocab * 2]);
        if (w.dfly2 != null and cache.dfly_hidden != null and cache.dfly_picks != null) {
            @memcpy(cache.dfly_hidden.?.contents()[0 .. c.hidden * 2], (s.normed.contents() + (x.rows - 1) * c.hidden * 2)[0 .. c.hidden * 2]);
            for (0..c.stages) |di| {
                @memcpy(cache.dfly_picks.?[di].contents()[0 .. st.picks * 4], s.dfly_picks_win[di].contents()[0 .. st.picks * 4]);
            }
        }
    }
    cache.last_start = end - x.rows;
    cache.last_rows = x.rows;
    cache.last_r0 = 0;
}

fn secs(a: std.c.timespec, b: std.c.timespec) f64 {
    return @as(f64, @floatFromInt(b.sec - a.sec)) + @as(f64, @floatFromInt(b.nsec - a.nsec)) / 1e9;
}
