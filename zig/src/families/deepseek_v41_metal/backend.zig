//! DeepSeek-V4.1-Flash on the lane engine: chunked prompts, DSpark drafts in windows, several streams a forward.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const c = @import("config.zig");
const st = @import("state.zig");
const fwd = @import("forward.zig");
const snapshot = @import("snapshot.zig");
const vision = @import("vision.zig");
const image = @import("image.zig");
const Model = @import("model.zig").Model;
const draw = @import("../lfm2_moe/backend.zig").draw;
const be = lanes.backend;
const am = @import("m5_affine_mm.zig");
const ffn = @import("moe.zig");
const rowp = @import("m5_row_projection.zig");

/// TF_DS_PASSES: each prompt chunk's rows and ms, logged.
pub var enc_chunk_rows: usize = st.max_enc_rows;
var log_passes = false;
/// `chunk`: a lone stream's prompt rows a call (the scratch); `shared_chunk`: its rows a call beside other streams.
pub const Options = struct { capacity: usize, chunk: usize = 1024, shared_chunk: usize = 1024, lanes: usize = max_streams };

/// The widest window: the pending row and the head's drafts (seven a pass at most).
pub const window_rows = 1 + c.draft_rows;
/// The widest window of copied drafts (a reply that repeats its prompt): under `fwd.nax_rows` its rows stay on the
/// row kernels, each row the bits of a window of one; a wide engine takes wider ones on the tensor units.
pub const exact_window = fwd.nax_rows - 1;
pub const wide_window = 64;
/// Window widths timed at load past the head's own (the costs between them are read off these).
const copy_widths = [_]usize{ 12, exact_window, 16, 24, 32, 48, wide_window };
/// Streams a shared forward takes at most.
pub const max_streams = 128;
/// Shared forwards timed at load: streams and their total rows, split evenly over the streams.
/// Prompts of at most this many tokens go several in one pass when they arrive together (TF_DS_NO_BATCH_PROMPTS: off).
const many_rows = 1024;
var batch_prompts = true;
/// How a window's drafts are chosen (TF_DS_CONF): 0 by the depth rule's per-level acceptance; 1 by each draft's
/// landing chance, from the head's probability for it (`probabilitiesFn`); 2 every draft kept (a measurement).
var conf_mode: u8 = 1;
/// A lone stream's draft pass runs seven rows after a window that kept five drafts or more (TF_DS_NO_LONG: always five).
var long_drafts = true;
/// Windows of copied drafts wider than the head's (TF_DS_NO_LONG_COPIES: the head's width, as before).
var long_copies = true;
/// The drafts a window must keep for the next pass to run seven rows (TF_DS_LONG_AFTER; 3 = >=3 accepted drafts, +7.8% solo lossless without prose regression).
var long_after: usize = 3;
/// Opt-in multi-stream 7-row draft trigger (TF_DS_MULTI_LONG=pct, TF_DS_MULTI_LONG_MAX=streams; default 0=off, opt-in for homogeneous high-acceptance batches).
var multi_long: usize = 0;
var multi_long_max: usize = 16;
/// TF_DS_PLOG=path: every tried draft's level, head probability and outcome, a line each (a measurement).
var plog: ?*std.c.FILE = null;
/// Lossy opt-in (TF_DS_RELAX=tgap[,norep[,solo_only]]): accept drafted token if target max_logit - draft_logit <= tgap
/// and it does not repeat a 3-gram in the last `norep` tokens or a 2-gram in the last 32 tokens.
var relax_tgap: f32 = 0.0;
var relax_norep: usize = 2048;
var relax_solo_only: bool = false;
/// DeepSeek-V4.1 DSML marker token (`｜DSML｜`) & special token boundary for DSML_EXACT guard.
const dsml_token_id: u32 = 128825;
const special_hi_min: u32 = 128799;
const shared_runs = [_][2]usize{ .{ 4, 8 }, .{ 4, 12 }, .{ 4, 16 }, .{ 4, 24 }, .{ 8, 32 }, .{ 8, 48 }, .{ 16, 64 }, .{ 16, 96 }, .{ 32, 128 }, .{ 32, 192 }, .{ 64, 256 }, .{ 64, 384 }, .{ 96, 384 }, .{ 96, 576 }, .{ 128, 512 } };

pub const Metal = struct {
    gpa: std.mem.Allocator,
    model: *Model,
    options: Options,
    max_lanes: usize,
    scratch: st.Scratch,
    /// The draft head's own scratch (a draft round runs between a window and the next).
    drafts: ?st.Scratch,
    caches: std.AutoHashMapUnmanaged(*lanes.Stream, *st.Cache) = .empty,
    /// Forward ms by window width and one draft round's, timed at load: the lane core weighs depths against them.
    costs: [window_rows + copy_widths.len]lanes.config.Cost = undefined,
    costs_n: usize = 0,
    shared: [shared_runs.len]lanes.config.Cost = undefined,
    shared_n: usize = 0,
    draft_ms: f64 = 0,
    /// Prompt passes under way, a chunk a `prefillStepFn` call.
    fills: std.AutoHashMapUnmanaged(*lanes.Stream, Fill) = .empty,
    /// A ring of kept layer inputs no prompt pass holds (`takeCarry`): the next pass's, without making one.
    spare_carry: ?*st.Carry = null,
    /// TF_DS_ROUNDS: shared rounds' ms by part, logged every 50 (forward, picks, drafts, keep, between calls, chunks).
    stat: Stat = .{},

    const Stat = struct {
        on: bool = false,
        rounds: usize = 0,
        rows: usize = 0,
        streams: usize = 0,
        fwd_ms: f64 = 0,
        pick_ms: f64 = 0,
        draft_ms: f64 = 0,
        keep_ms: f64 = 0,
        chunk_ms: f64 = 0,
        start: f64 = 0,
        profile: bool = false, // TF_DS_ROUNDS=2: each round's forward by section (slower: a waited buffer a section)
        sections: [fwd.sections.len]f64 = @splat(0),
        route: [9]u64 = @splat(0),

        fn flush(t: *Stat) void {
            if (!t.on or t.rounds < 50) return;
            const n: f64 = @floatFromInt(t.rounds);
            const wall = now() - t.start;
            const known = t.fwd_ms + t.pick_ms + t.draft_ms + t.keep_ms + t.chunk_ms;
            std.log.info("deepseek_v41 rounds: {d} rounds, {d:.1} streams {d:.1} rows a round; ms a round: {d:.1} in all, forward {d:.1}, picks {d:.1}, drafts {d:.1}, keep {d:.1}, prompt chunks {d:.1}, other {d:.1}", .{ t.rounds, @as(f64, @floatFromInt(t.streams)) / n, @as(f64, @floatFromInt(t.rows)) / n, wall / n, t.fwd_ms / n, t.pick_ms / n, t.draft_ms / n, t.keep_ms / n, t.chunk_ms / n, (wall - known) / n });
            if (t.profile and t.route[0] > 0) std.log.info("deepseek_v41 rounds:   routed slots a layer-round {d:.1}, distinct experts {d:.1} ({d:.0}% of slots), repeats inside a stream's window {d:.0}% of slots", .{ @as(f64, @floatFromInt(t.route[0])) / n / 40, @as(f64, @floatFromInt(t.route[1])) / n / 40, 100.0 * @as(f64, @floatFromInt(t.route[1])) / @as(f64, @floatFromInt(t.route[0])), 100.0 * @as(f64, @floatFromInt(t.route[2])) / @as(f64, @floatFromInt(t.route[0])) });
            if (t.profile and t.route[0] > 0) std.log.info("deepseek_v41 rounds:   experts a layer-round with 1 slot {d:.1}, 2 {d:.1}, 3 {d:.1}, 4 {d:.1}, 5 to 8 {d:.1}, more {d:.1}", .{ @as(f64, @floatFromInt(t.route[3])) / n / 40, @as(f64, @floatFromInt(t.route[4])) / n / 40, @as(f64, @floatFromInt(t.route[5])) / n / 40, @as(f64, @floatFromInt(t.route[6])) / n / 40, @as(f64, @floatFromInt(t.route[7])) / n / 40, @as(f64, @floatFromInt(t.route[8])) / n / 40 });
            if (t.profile) for (t.sections, fwd.sections) |v, name| std.log.info("deepseek_v41 rounds:   {s}: {d:.2} ms", .{ name, v * 1e3 / n });
            t.* = .{ .on = true, .start = now(), .profile = t.profile };
        }
    };

    /// A prompt pass's next row and its images' rows.
    /// A prompt pass: the rows in (`at`), the rows the decoder layers' windows are whole to (`dec_at`: behind `at`
    /// while chunks go through the encoder alone), and those chunks' kept layer inputs.
    const Fill = struct { at: usize, vis: ?fwd.Vis, dec_at: usize, carry: ?*st.Carry = null };

    pub fn init(gpa: std.mem.Allocator, model: *Model, options: Options) !*Metal {
        const out = try gpa.create(Metal);
        errdefer gpa.destroy(out);
        const max_lanes: usize = @max(@as(usize, 1), @min(options.lanes, max_streams));
        const scratch_rows = if (options.chunk >= st.max_rows) st.max_batch_rows else options.chunk;
        const loop_active = if (model.loop_adapter) |*la| la.active() else false;
        out.* = .{ .gpa = gpa, .model = model, .options = options, .max_lanes = max_lanes, .scratch = try st.Scratch.initLoop(gpa, model.device, scratch_rows, loop_active), .drafts = null };
        errdefer out.scratch.deinit();
        if (std.c.getenv("TF_DS_GROUP")) |v| {
            fwd.group_experts = true;
            fwd.group_single = if (std.mem.eql(u8, std.mem.span(v), "2")) 1 else if (std.mem.eql(u8, std.mem.span(v), "3")) 2 else 0;
        }
        if (std.c.getenv("TF_DS_LONE")) |v| fwd.lone_few = @min(4, std.fmt.parseInt(u32, std.mem.span(v), 10) catch 0);
        if (std.c.getenv("TF_DS_HYBRID")) |v| fwd.hybrid = @min(4, std.fmt.parseInt(u32, std.mem.span(v), 10) catch 0);
        if (std.c.getenv("TF_DS_NO_BATCH_PROMPTS") != null) batch_prompts = false;
        if (std.c.getenv("TF_DS_PLOG")) |path| plog = std.c.fopen(path, "a");
        if (std.c.getenv("TF_DS_CONF")) |v| conf_mode = std.fmt.parseInt(u8, std.mem.span(v), 10) catch conf_mode;
        if (std.c.getenv("TF_DS_ENGRAM_RESIDENT") != null) model.engram.makeResident();
        if (std.c.getenv("TF_DS_ROUNDS") != null) out.stat = .{ .on = true, .start = now(), .profile = std.mem.eql(u8, std.mem.span(std.c.getenv("TF_DS_ROUNDS").?), "2") };
        if (std.c.getenv("TF_DS_WIDE")) |v| {
            fwd.wide = true;
            const n = std.fmt.parseInt(usize, std.mem.span(v), 10) catch 0;
            if (n >= fwd.nax_rows) fwd.wide_rows = n;
        }
        if (std.c.getenv("TF_DS_WIDE_REAL")) |v| fwd.wide_real = std.fmt.parseFloat(f64, std.mem.span(v)) catch fwd.wide_real;
        if (std.c.getenv("TF_DS_WIDE_STREAMS")) |v| fwd.wide_streams = std.fmt.parseInt(usize, std.mem.span(v), 10) catch fwd.wide_streams;
        if (std.c.getenv("TF_DS_BF16") != null) @import("kernels.zig").int8_experts = false;
        if (std.c.getenv("TF_DS_NO_SPLIT") != null) fwd.split_depth = false;
        if (std.c.getenv("TF_DS_NO_COUNTED") != null) fwd.counted_tiles = false;
        // folded fp4 tiles have no step a group, so a 64-row tile's second fragment costs only its multiply-accumulates
        // and an expert's codes are decoded once for 64 rows: 64-row tiles from a mean of 24 rows an expert
        if (model.kernels.nax_fp4f != null and model.weights.layers[0].moe.w1.fold != null) {
            am.glu_rows_64 = 24;
            am.to_rows_64 = 24;
            am.glu_rows_128 = 36;
            am.to_rows_128 = 36;
        }
        // TF_DS_TILE_ROWS=glu,plain[,glu128,plain128]: the mean rows an expert from which gathers take 64- or 128-row tiles
        if (std.c.getenv("TF_DS_TILE_ROWS")) |v| {
            var it = std.mem.tokenizeScalar(u8, std.mem.span(v), ',');
            if (it.next()) |t| am.glu_rows_64 = std.fmt.parseInt(u32, t, 10) catch am.glu_rows_64;
            if (it.next()) |t| am.to_rows_64 = std.fmt.parseInt(u32, t, 10) catch am.to_rows_64;
            if (it.next()) |t| am.glu_rows_128 = std.fmt.parseInt(u32, t, 10) catch am.glu_rows_128;
            if (it.next()) |t| am.to_rows_128 = std.fmt.parseInt(u32, t, 10) catch am.to_rows_128;
        }
        if (std.c.getenv("TF_DS_NO_LONG") != null) long_drafts = false;
        if (std.c.getenv("TF_DS_NO_LONG_COPIES") != null) long_copies = false;
        if (std.c.getenv("TF_DS_NO_WIDE_PROMPTS") != null) fwd.wide_prompts = false;
        if (std.c.getenv("TF_DS_ALL_CHUNKS") != null) fwd.live_chunks = false;
        if (std.c.getenv("TF_DS_FULL_DECODER") != null) fwd.tail_decoder = false;
        if (loop_active) fwd.tail_decoder = false;
        if (std.c.getenv("TF_DS_ENC_CHUNK")) |v| {
            const parsed = std.fmt.parseInt(usize, std.mem.span(v), 10) catch st.max_enc_rows;
            enc_chunk_rows = std.math.clamp(parsed, st.max_rows, st.max_enc_rows);
        }
        if (std.c.getenv("TF_DS_PASSES") != null) log_passes = true;
        if (std.c.getenv("TF_DS_NO_STEP") != null) fwd.step_boundary = false;
        if (std.c.getenv("TF_DS_CPU_PICK") != null) fwd.gpu_pick = false;
        if (std.c.getenv("TF_DS_ONE_COMMIT") != null) fwd.commit_early = false;
        if (std.c.getenv("TF_DS_MIX_ROWS")) |v| fwd.mix_rows = std.fmt.parseInt(usize, std.mem.span(v), 10) catch fwd.mix_rows;
        if (std.c.getenv("TF_DS_ROUTER_ROWS")) |v| fwd.router_rows = std.fmt.parseInt(usize, std.mem.span(v), 10) catch fwd.router_rows;
        if (std.c.getenv("TF_DS_REROUTE")) |v| { // keep,among,rows (lossy): "4,24,9" is Spark's kp=24 OEA setting
            var it = std.mem.splitScalar(u8, std.mem.span(v), ',');
            const keep = std.fmt.parseInt(u32, it.next() orelse "", 10) catch 0;
            const among = std.fmt.parseInt(u32, it.next() orelse "12", 10) catch 12;
            const from = std.fmt.parseInt(usize, it.next() orelse "9", 10) catch 9;
            if (keep >= 1 and keep < c.topk and among >= c.topk and among <= 24 and from >= 2) {
                fwd.reroute_keep = keep;
                fwd.reroute_among = among;
                fwd.reroute_rows = from;
                std.log.info("deepseek_v41: TF_DS_REROUTE on (lossy): a shared round of {d} rows or more keeps each row's first {d} experts, the others prefer the round's core among its first {d}", .{ from, keep, among });
            } else std.log.warn("deepseek_v41: TF_DS_REROUTE={s} ignored: keep,among,rows with 1 <= keep < {d}, {d} <= among <= 24, rows >= 2", .{ std.mem.span(v), c.topk, c.topk });
        }
        if (std.c.getenv("TF_DS_MOE_PRUNE")) |v| { // tau,mink,sing_tau,sing_mink,row0 (lossy, Spark solo pruning)
            var it = std.mem.splitScalar(u8, std.mem.span(v), ',');
            fwd.prune_tau = std.fmt.parseFloat(f32, it.next() orelse "0.14") catch 0.14;
            fwd.prune_mink = std.fmt.parseInt(u32, it.next() orelse "4", 10) catch 4;
            fwd.prune_sing_tau = std.fmt.parseFloat(f32, it.next() orelse "1.0") catch 1.0;
            fwd.prune_sing_mink = std.fmt.parseInt(u32, it.next() orelse "1", 10) catch 1;
            fwd.prune_row0 = std.fmt.parseInt(u32, it.next() orelse "0", 10) catch 0;
            fwd.prune_on = fwd.prune_mink < c.topk or fwd.prune_sing_mink < c.topk;
            if (fwd.prune_on) std.log.info("deepseek_v41: TF_DS_MOE_PRUNE on (lossy): tau={d:.3} mink={d} sing_tau={d:.3} sing_mink={d} row0={d}", .{ fwd.prune_tau, fwd.prune_mink, fwd.prune_sing_tau, fwd.prune_sing_mink, fwd.prune_row0 });
        }
        if (std.c.getenv("TF_DS_MOE_PRUNE_WIDE")) |v| { // tau,mink,sing_tau,sing_mink[,core_only] (lossy, wide shared-round pruning)
            var it = std.mem.splitScalar(u8, std.mem.span(v), ',');
            fwd.prune_wide_tau = std.fmt.parseFloat(f32, it.next() orelse "0.14") catch 0.14;
            fwd.prune_wide_mink = std.fmt.parseInt(u32, it.next() orelse "4", 10) catch 4;
            fwd.prune_wide_sing_tau = std.fmt.parseFloat(f32, it.next() orelse "0.14") catch 0.14;
            fwd.prune_wide_sing_mink = std.fmt.parseInt(u32, it.next() orelse "4", 10) catch 4;
            fwd.prune_wide_core_only = std.fmt.parseInt(u32, it.next() orelse "0", 10) catch 0;
            fwd.prune_wide_on = fwd.prune_wide_mink < c.topk or fwd.prune_wide_sing_mink < c.topk or fwd.prune_wide_core_only != 0;
            if (fwd.prune_wide_on) std.log.info("deepseek_v41: TF_DS_MOE_PRUNE_WIDE on (lossy): tau={d:.3} mink={d} sing_tau={d:.3} sing_mink={d} core_only={d}", .{ fwd.prune_wide_tau, fwd.prune_wide_mink, fwd.prune_wide_sing_tau, fwd.prune_wide_sing_mink, fwd.prune_wide_core_only });
        }
        if (std.c.getenv("TF_DS_HEAD8")) |v| fwd.head_int8 = !std.mem.eql(u8, std.mem.span(v), "0");
        if (std.c.getenv("TF_DS_RELAX")) |v| { // tgap[,norep[,solo_only]] (lossy, Spark relaxed spec verify + anti-repetition)
            var it = std.mem.splitScalar(u8, std.mem.span(v), ',');
            relax_tgap = std.fmt.parseFloat(f32, it.next() orelse "0.0") catch 0.0;
            relax_norep = std.fmt.parseInt(usize, it.next() orelse "2048", 10) catch 2048;
            relax_solo_only = (std.fmt.parseInt(u32, it.next() orelse "0", 10) catch 0) != 0;
            if (relax_tgap > 0.0) std.log.info("deepseek_v41: TF_DS_RELAX on (lossy): tgap={d:.3}, norep={d}, solo_only={}", .{ relax_tgap, relax_norep, relax_solo_only });
        }
        if (std.c.getenv("TF_DS_DSML_EXACT")) |v| fwd.dsml_exact = !std.mem.eql(u8, std.mem.span(v), "0");
        if (std.c.getenv("TF_DS_DENSE128_MIN")) |v| fwd.dense128_min = std.fmt.parseInt(usize, std.mem.span(v), 10) catch fwd.dense128_min;
        if (std.c.getenv("TF_DS_ATTEND_NAX_MIN")) |v| fwd.attend_nax_min = std.fmt.parseInt(usize, std.mem.span(v), 10) catch fwd.attend_nax_min;
        if (std.c.getenv("TF_DS_WIDE_DRAFT_ROWS")) |v| fwd.wide_draft_rows = std.fmt.parseInt(usize, std.mem.span(v), 10) catch fwd.wide_draft_rows;
        if (std.c.getenv("TF_DS_LONG_AFTER")) |v| long_after = std.fmt.parseInt(usize, std.mem.span(v), 10) catch long_after;
        if (std.c.getenv("TF_DS_MULTI_LONG")) |v| multi_long = std.fmt.parseInt(usize, std.mem.span(v), 10) catch multi_long;
        if (std.c.getenv("TF_DS_MULTI_LONG_MAX")) |v| multi_long_max = std.fmt.parseInt(usize, std.mem.span(v), 10) catch multi_long_max;
        if (std.c.getenv("TF_DS_NO_LEAN") != null) rowp.lean_pairs = false;
        if (std.c.getenv("TF_DS_HYBRID_SINGLE")) |v| fwd.hybrid_single = std.fmt.parseInt(i32, std.mem.span(v), 10) catch 0;
        if (std.c.getenv("TF_DS_SPLIT_STEP_US")) |v| fwd.step_us = std.fmt.parseFloat(f64, std.mem.span(v)) catch fwd.step_us;
        if (model.weights.stages != null or model.weights.dfly2 != null) {
            out.drafts = try st.Scratch.initDraft(gpa, model.device, @max(@as(usize, 16), max_lanes) * c.draft_rows);
            errdefer if (out.drafts) |*d| d.deinit();
            try out.time();
        }
        return out;
    }

    pub fn deinit(self: *Metal) void {
        var it = self.caches.valueIterator();
        while (it.next()) |cache| {
            cache.*.deinit();
            self.gpa.destroy(cache.*);
        }
        self.caches.deinit(self.gpa);
        var fills = self.fills.valueIterator();
        while (fills.next()) |f| {
            if (f.vis) |v| self.freeVis(v);
            if (f.carry) |k| {
                k.deinit();
                self.gpa.destroy(k);
            }
        }
        self.fills.deinit(self.gpa);
        if (self.spare_carry) |k| {
            k.deinit();
            self.gpa.destroy(k);
        }
        if (self.drafts) |*d| d.deinit();
        self.scratch.deinit();
        self.gpa.destroy(self);
    }

    fn hasDfly2(self: *const Metal) bool {
        return self.model.weights.dfly2 != null;
    }

    fn loopDepth(self: *const Metal) usize {
        return if (self.model.loop_adapter) |*la| la.depth else 1;
    }

    fn initCache(self: *const Metal, cap: usize) !st.Cache {
        return st.Cache.initFull(self.gpa, self.model.device, cap, self.drafts != null, self.hasDfly2(), self.loopDepth());
    }

    fn syncDflyState(self: *Metal, cache: *st.Cache, kept_len: usize) void {
        if (!self.hasDfly2() or kept_len == 0) return;
        const row_idx = cache.last_r0 + kept_len - 1;
        if (cache.dfly_hidden) |dh| {
            @memcpy(dh.contents()[0 .. c.hidden * 2], (self.scratch.normed.contents() + row_idx * c.hidden * 2)[0 .. c.hidden * 2]);
        }
        if (cache.dfly_picks) |dp| {
            for (0..c.stages) |di| {
                @memcpy(dp[di].contents()[0 .. st.picks * 4], (self.scratch.dfly_picks_win[di].contents() + row_idx * st.picks * 4)[0 .. st.picks * 4]);
            }
        }
    }

    pub fn facts(self: *const Metal) lanes.Model {
        if (self.drafts == null) return .{ .exact_width = 1, .batch_rows = 1, .max_streams = 1, .streams_exact = true, .plain_guard = true };
        const dfly = self.hasDfly2();
        // shared forwards: every row on the row kernels, so a stream's rows give its own bits (forward.many)
        return .{
            // the head's windows are `window_rows`; copied drafts start there and double while every one lands
            .exact_width = self.widest(),
            .first_copy_rows = window_rows,
            .mtp = true,
            .speculate = true, // drafts from a window's kept rows (draftFn), after its keep
            .speculate_early = false,
            // DFly2-B6 drafts a fixed block of 5 tokens; DSpark drafts 5 (or 7 under landing-chance mode)
            .drafts = if (dfly) c.dfly_drafts else if (conf_mode != 0) c.draft_rows else c.draft_block,
            .window_costs = self.costs[0..self.costs_n],
            // the head drafts its five in one call: priced a step at a fifth of it
            .mtp_step_ms = self.draft_ms / @as(f64, if (dfly) c.dfly_drafts else c.draft_block),
            .plain_guard = if (std.c.getenv("TF_DS_PLAIN_GUARD")) |v| v[0] != '0' else false,
            .hidden_rows = true,
            .batch_rows = @intCast(self.max_lanes * window_rows),
            .max_streams = @intCast(self.max_lanes),
            .shared_costs = self.shared[0..self.shared_n],
            .draft_streams = true, // a shared round's streams draft in one batch (forward.draftMany)
            .draft_probabilities = conf_mode != 0,
            .streams_exact = true,
        };
    }

    /// The widest window this engine verifies (copied drafts; the head's own are `window_rows`).
    pub fn widest(self: *const Metal) u32 {
        _ = self;
        if (!long_copies) return window_rows;
        return if (fwd.wide and fwd.wide_prompts) wide_window else exact_window;
    }

    /// Each window width's forward ms and a draft round's on a 256-token history (the fastest of three).
    fn time(self: *Metal) !void {
        var cache = try self.initCache(512);
        defer cache.deinit();
        var ids: [256]u32 = undefined;
        for (&ids, 0..) |*id, i| id.* = @intCast((i * 7919 + 13) % c.vocab);
        try fwd.run(self.model, &self.scratch, &cache, &ids, .last, null);
        const base = cache.len;
        var held: [c.draft_rows]u32 = undefined;
        if (std.c.getenv("TF_DS_DUMMY")) |v| fwd.dummy_stages = std.fmt.parseInt(usize, std.mem.span(v), 10) catch 0;
        var widths: [window_rows + copy_widths.len]usize = undefined;
        for (widths[0..window_rows], 1..) |*w, i| w.* = i;
        self.costs_n = window_rows;
        for (copy_widths) |w| if (w > window_rows and w <= self.widest()) {
            widths[self.costs_n] = w;
            self.costs_n += 1;
        };
        for (self.costs[0..self.costs_n], widths[0..self.costs_n]) |*cost, w| {
            fwd.counts = .{ 0, 0 };
            defer if (w == 1 or w == 6) std.log.info("deepseek_v41: a {d}-row window: {d} barriers, {d} dispatches a forward", .{ w, fwd.counts[0] / 3, fwd.counts[1] / 3 });
            var best: f64 = std.math.floatMax(f64);
            for (0..3) |_| {
                const t0 = now();
                try fwd.run(self.model, &self.scratch, &cache, ids[0..w], .all, null);
                best = @min(best, now() - t0);
                cache.len = base;
            }
            cost.* = .{ .width = @intCast(w), .ms = best };
        }
        var best: f64 = std.math.floatMax(f64);
        for (0..3) |_| {
            const t0 = now();
            try fwd.draft(self.model, &self.drafts.?, &cache, ids[0], base - 1, &held, c.draft_block);
            best = @min(best, now() - t0);
        }
        self.draft_ms = best;
        if (self.hasDfly2()) {
            std.log.info("deepseek_v41: DFly2-B6 draft round (block=6, 5 drafts): {d:.1} ms", .{best});
        } else {
            var long: f64 = std.math.floatMax(f64);
            for (0..3) |_| {
                const t0 = now();
                try fwd.draft(self.model, &self.drafts.?, &cache, ids[0], base - 1, &held, c.draft_rows);
                long = @min(long, now() - t0);
            }
            std.log.info("deepseek_v41: a draft round of {d} rows {d:.1} ms, of {d} rows {d:.1} ms", .{ c.draft_block, best, c.draft_rows, long });
        }
        const n_caches = @max(16, self.max_lanes);
        var more: [max_streams - 1]st.Cache = undefined;
        var made: usize = 0;
        defer for (more[0..made]) |*m| m.deinit();
        for (more[0 .. n_caches - 1]) |*m| {
            m.* = try self.initCache(512);
            made += 1;
        }
        {
            const per_pass = @max(1, @min(16, self.scratch.rows / ids.len));
            var k0: usize = 0;
            while (k0 < made) {
                const k1 = @min(made, k0 + per_pass);
                if (k1 - k0 >= 2) {
                    var psegs: [16]fwd.Seg = undefined;
                    for (k0..k1, 0..) |ki, j| psegs[j] = .{ .cache = &more[ki], .tokens = &ids, .r0 = j * ids.len };
                    try fwd.manyPrompts(self.model, &self.scratch, psegs[0 .. k1 - k0]);
                } else {
                    try fwd.run(self.model, &self.scratch, &more[k0], &ids, .last, null);
                }
                k0 = k1;
            }
        }
        var caches: [max_streams]*st.Cache = undefined;
        caches[0] = &cache;
        for (caches[1..n_caches], more[0 .. n_caches - 1]) |*cc, *m| cc.* = m;
        self.shared_n = 0;
        for (shared_runs) |run| {
            const n = run[0];
            if (n > n_caches) continue;
            const each = run[1] / n;
            var segs: [max_streams]fwd.Seg = undefined;
            for (segs[0..n], caches[0..n], 0..) |*g, cc, k| g.* = .{ .cache = cc, .tokens = ids[(k * 7) % 240 ..][0..each], .r0 = k * each }; // each stream its own tokens (its own experts)
            best = std.math.floatMax(f64);
            for (0..3) |_| {
                const t0 = now();
                try fwd.many(self.model, &self.scratch, segs[0..n], .all);
                best = @min(best, now() - t0);
                for (caches[0..n]) |cc| cc.len = base;
            }
            const went_wide = fwd.wide and n >= fwd.wide_streams and run[1] >= fwd.wide_rows;
            self.shared[self.shared_n] = .{ .width = @intCast(run[1]), .ms = if (went_wide) best * fwd.wide_real else best };
            self.shared_n += 1;
            if (self.stat.on) std.log.info("deepseek_v41: a shared round of {d} streams, {d} rows: {d:.1} ms{s}", .{ n, run[1], best, if (went_wide) " (wide)" else "" });
        }
        { // every stream's draft round in one batch
            var outs: [max_streams][c.draft_rows]u32 = undefined;
            var dr: [max_streams]fwd.DraftSeg = undefined;
            for (dr[0..n_caches], caches[0..n_caches], outs[0..n_caches]) |*d, cc, *o| d.* = .{ .cache = cc, .token = ids[0], .at = base - 1, .out = o };
            for ([_]usize{ 4, 8, 16, 64, 96, 128 }) |n| {
                if (n > n_caches) continue;
                best = std.math.floatMax(f64);
                for (0..3) |_| {
                    const t0 = now();
                    try fwd.draftMany(self.model, &self.drafts.?, dr[0..n], c.draft_block);
                    best = @min(best, now() - t0);
                }
                std.log.info("deepseek_v41: a draft round of {d} streams: {d:.1} ms", .{ n, best });
            }
        }
        std.log.info("deepseek_v41: window ms by width 1 {d:.1}, 2 {d:.1}, 4 {d:.1}, 6 {d:.1}, {d} {d:.1}; a draft round {d:.1} ms", .{ self.costs[0].ms, self.costs[1].ms, self.costs[3].ms, self.costs[5].ms, window_rows, self.costs[window_rows - 1].ms, self.draft_ms });
        for (self.costs[window_rows..self.costs_n]) |cost| std.log.info("deepseek_v41: a window of {d} rows (copied drafts): {d:.1} ms", .{ cost.width, cost.ms });
        {
            var si: usize = 0;
            for (shared_runs) |run| {
                if (run[0] > n_caches) continue;
                std.log.info("deepseek_v41: shared forward, {d} streams {d} rows: {d:.1} ms", .{ run[0], run[1], self.shared[si].ms });
                si += 1;
            }
        }
        if (std.c.getenv("TF_DS_ABLATE") != null) { // a window's ms without each kernel's dispatches (what each costs)
            const keys = [_][]const u8{ "indexed", "rows", "ds_route", "ds_swiglu", "ds_gemv_bf_f32", "ds_gemv_bf_bf", "ds_hc_boundary", "ds_hc_expand_mix", "ds_hc_mix_part", "ds_hc_collapse", "ds_hc_expand", "ds_attend_split", "ds_attend_merge", "ds_kv_finish", "ds_rms", "ds_rope", "ds_fp8_qdq", "ds_fp4_qdq", "ds_put_rows", "ds_put_rows_f32", "ds_pool2", "ds_index_scores_1x8", "ds_index_scores_2x16", "ds_index_scores_kept", "ds_kept_keys", "ds_block_max", "ds_topk", "ds_topk_bf", "ds_engram", "ds_embed", "ds_stream_mean", "ds_scale" };
            for ([_]usize{ 1, 6 }) |w| {
                var base_ms: f64 = std.math.floatMax(f64);
                for (0..5) |_| {
                    const t0 = now();
                    try fwd.run(self.model, &self.scratch, &cache, ids[0..w], .all, null);
                    base_ms = @min(base_ms, now() - t0);
                    cache.len = base;
                }
                std.log.info("deepseek_v41 ablate: a {d}-row window {d:.2} ms", .{ w, base_ms });
                for (keys) |key| {
                    fwd.skip = key;
                    var ms: f64 = std.math.floatMax(f64);
                    for (0..5) |_| {
                        const t0 = now();
                        fwd.run(self.model, &self.scratch, &cache, ids[0..w], .all, null) catch {};
                        ms = @min(ms, now() - t0);
                        cache.len = base;
                    }
                    fwd.skip = null;
                    if (base_ms - ms > 0.05) std.log.info("deepseek_v41 ablate:   {d} rows without {s}: -{d:.2} ms", .{ w, key, base_ms - ms });
                }
            }
            // each kernel whose second run leaves its outputs as they were, twice: what it costs where it stands
            const twice = [_][]const u8{ "ds_route", "ds_swiglu", "ds_gemv_bf_f32", "ds_gemv_bf_bf", "ds_hc_boundary", "ds_hc_expand_mix", "ds_attend_split", "ds_attend_merge", "ds_put_rows", "ds_put_rows_f32", "ds_index_scores_1x8", "ds_index_scores_2x16", "ds_index_scores_kept", "ds_kept_keys", "ds_block_max", "ds_topk", "ds_topk_bf", "ds_embed", "ds_pool2" };
            for ([_]usize{ 1, 6 }) |w| {
                var base_ms: f64 = std.math.floatMax(f64);
                for (0..5) |_| {
                    const t0 = now();
                    try fwd.run(self.model, &self.scratch, &cache, ids[0..w], .all, null);
                    base_ms = @min(base_ms, now() - t0);
                    cache.len = base;
                }
                for (twice) |key| {
                    fwd.dup = key;
                    var ms: f64 = std.math.floatMax(f64);
                    for (0..5) |_| {
                        const t0 = now();
                        fwd.run(self.model, &self.scratch, &cache, ids[0..w], .all, null) catch {};
                        ms = @min(ms, now() - t0);
                        cache.len = base;
                    }
                    fwd.dup = null;
                    if (ms - base_ms > 0.05) std.log.info("deepseek_v41 ablate:   {d} rows with {s} twice: +{d:.2} ms", .{ w, key, ms - base_ms });
                }
            }
            try fwd.run(self.model, &self.scratch, &cache, ids[0..1], .all, null); // the cache's rows back to real values
            cache.len = base;
        }
        if (std.c.getenv("TF_DS_LAT") != null) {
            try self.splitCheck(&cache);
            try self.unitsCheck(&cache);
            try self.codedCheck(&cache);
            try self.peakCheck();
            { // where a forward's wall time goes: encoding (the GPU idle), the GPU, the rest (commit, wait, wake)
                for ([_][2]usize{ .{ 1, 1 }, .{ 1, 6 }, .{ 1, 8 }, .{ 4, 16 }, .{ 16, 64 } }) |run| {
                    const n = run[0];
                    const each = run[1] / n;
                    var segs: [max_streams]fwd.Seg = undefined;
                    for (segs[0..n], caches[0..n], 0..) |*g, cc, k| g.* = .{ .cache = cc, .tokens = ids[(k * 7) % 240 ..][0..each], .r0 = k * each };
                    var t: [3]f64 = @splat(0);
                    fwd.timing = &t;
                    const reps = 10;
                    for (0..reps) |_| {
                        try fwd.many(self.model, &self.scratch, segs[0..n], .all);
                        for (caches[0..n]) |cc| cc.len = base;
                    }
                    fwd.timing = null;
                    std.log.info("deepseek_v41 latency: {d} streams {d} rows: encoding {d:.2} ms, GPU {d:.2} ms, {d:.2} ms in all a forward", .{ n, run[1], t[0] * 1e3 / reps, t[1] * 1e3 / reps, t[2] * 1e3 / reps });
                }
            }
            { // a forward sent in parts against in one piece: wall time and logits
                defer fwd.commit_early = true;
                const bytes = self.scratch.logits.length();
                const keep = try self.gpa.alloc(u8, bytes);
                defer self.gpa.free(keep);
                for ([_][2]usize{ .{ 1, 1 }, .{ 1, 6 }, .{ 1, 8 }, .{ 4, 16 }, .{ 8, 32 }, .{ 16, 64 } }) |run| {
                    const n = run[0];
                    const each = run[1] / n;
                    var segs: [max_streams]fwd.Seg = undefined;
                    for (segs[0..n], caches[0..n], 0..) |*g, cc, k| g.* = .{ .cache = cc, .tokens = ids[(k * 7) % 240 ..][0..each], .r0 = k * each };
                    for ([_]bool{ true, false, true, false }, 0..) |parts, turn| {
                        fwd.commit_early = parts;
                        var ms: f64 = std.math.floatMax(f64);
                        for (0..7) |_| {
                            const t0 = now();
                            try fwd.many(self.model, &self.scratch, segs[0..n], .all);
                            ms = @min(ms, now() - t0);
                            for (caches[0..n]) |cc| cc.len = base;
                        }
                        const got = self.scratch.logits.contents()[0..bytes];
                        var differ: usize = 0;
                        if (turn == 0) @memcpy(keep, got);
                        for (keep, got) |u, v| differ += @intFromBool(u != v);
                        std.log.info("deepseek_v41 latency: {d} streams {d} rows, sent {s}: {d:.2} ms; {d} logit bytes differ from the first run", .{ n, run[1], if (parts) "in parts" else "in one piece", ms, differ });
                    }
                }
            }
            { // whole windows and shared rounds with boundaries stepped against the control's two stages: time and logits
                defer fwd.step_boundary = true;
                const bytes = self.scratch.logits.length();
                const keep = try self.gpa.alloc(u8, bytes);
                defer self.gpa.free(keep);
                for ([_][2]usize{ .{ 1, 1 }, .{ 1, 6 }, .{ 1, 8 }, .{ 2, 12 }, .{ 4, 16 }, .{ 8, 32 }, .{ 16, 64 } }) |run| {
                    const n = run[0];
                    const each = run[1] / n;
                    var segs: [max_streams]fwd.Seg = undefined;
                    for (segs[0..n], caches[0..n], 0..) |*g, cc, k| g.* = .{ .cache = cc, .tokens = ids[(k * 7) % 240 ..][0..each], .r0 = k * each };
                    for ([_]bool{ true, false, true, false }, 0..) |stepped, turn| {
                        fwd.step_boundary = stepped;
                        var ms: f64 = std.math.floatMax(f64);
                        for (0..5) |_| {
                            const t0 = now();
                            try fwd.many(self.model, &self.scratch, segs[0..n], .all);
                            ms = @min(ms, now() - t0);
                            for (caches[0..n]) |cc| cc.len = base;
                        }
                        const got = self.scratch.logits.contents()[0..bytes];
                        var differ: usize = 0;
                        if (turn == 0) @memcpy(keep, got);
                        for (keep, got) |u, v| differ += @intFromBool(u != v);
                        std.log.info("deepseek_v41 latency: {d} streams {d} rows, boundaries {s}: {d:.2} ms; {d} logit bytes differ from the first run", .{ n, run[1], if (stepped) "stepped" else "in two stages", ms, differ });
                    }
                }
            }
            { // whole windows over coded scales against the checkpoint's own, turn about
                defer rowp.coded = true;
                for ([_]usize{ 1, 6, 8 }) |w| for ([_]bool{ true, false, true, false }) |by_code| {
                    rowp.coded = by_code;
                    var ms: f64 = std.math.floatMax(f64);
                    for (0..5) |_| {
                        const t0 = now();
                        try fwd.run(self.model, &self.scratch, &cache, ids[0..w], .all, null);
                        ms = @min(ms, now() - t0);
                        cache.len = base;
                    }
                    std.log.info("deepseek_v41 latency: a {d}-row window, scales {s}: {d:.2} ms", .{ w, if (by_code) "coded" else "plain", ms });
                };
            }
            { // shared rounds the same way, and their logits' bytes against each other
                defer rowp.coded = true;
                const bytes = self.scratch.logits.length();
                const keep = try self.gpa.alloc(u8, bytes);
                defer self.gpa.free(keep);
                for ([_][2]usize{ .{ 2, 16 }, .{ 4, 16 }, .{ 4, 24 }, .{ 8, 32 }, .{ 16, 64 } }) |run| {
                    const n = run[0];
                    const each = run[1] / n;
                    var segs: [max_streams]fwd.Seg = undefined;
                    for (segs[0..n], caches[0..n], 0..) |*g, cc, k| g.* = .{ .cache = cc, .tokens = ids[(k * 7) % 240 ..][0..each], .r0 = k * each };
                    for ([_]bool{ true, false, true, false }, 0..) |by_code, turn| {
                        rowp.coded = by_code;
                        var ms: f64 = std.math.floatMax(f64);
                        for (0..5) |_| {
                            const t0 = now();
                            try fwd.many(self.model, &self.scratch, segs[0..n], .all);
                            ms = @min(ms, now() - t0);
                            for (caches[0..n]) |cc| cc.len = base;
                        }
                        const got = self.scratch.logits.contents()[0..bytes];
                        var differ: usize = 0;
                        if (turn == 0) @memcpy(keep, got);
                        for (keep, got) |u, v| differ += @intFromBool(u != v);
                        std.log.info("deepseek_v41 latency: {d} streams {d} rows{s}, scales {s}: {d:.2} ms; {d} logit bytes differ from the first run", .{ n, run[1], if (fwd.wide and n >= fwd.wide_streams and run[1] >= fwd.wide_rows) " (wide)" else "", if (by_code) "coded" else "plain", ms, differ });
                    }
                }
            }
            try self.latency(&cache, .all);
        }
        // TF_DS_TILE_LAT: a prompt chunk's routed-expert tiles alone, at even fills (us a dispatch, multiply-accumulates a second)
        if (std.c.getenv("TF_DS_FOLD_CHECK") != null) try self.foldCheck();
        // TF_DS_ROW_LAT: a window's routed experts on the row kernels alone (us a stage of 6 and of 36 slots)
        if (std.c.getenv("TF_DS_ROW_LAT") != null) try self.latency(&cache, .rows);
        if (std.c.getenv("TF_DS_TILE_LAT") != null) {
            try self.peakCheck();
            try self.latency(&cache, .tiles);
        }
        if (std.c.getenv("TF_DS_LOGITS")) |in_path| if (std.c.getenv("TF_DS_LOGITS_OUT")) |out_path| {
            // every position's logits over a file's tokens (u32), in calls of 8 rows on the row kernels, to a file
            // (bf16 [tokens, vocab]): two packs' distributions over the same text, compared outside (kl.py)
            const in = std.c.fopen(in_path, "rb") orelse return error.DeepseekLogitsFile;
            defer _ = std.c.fclose(in);
            const toks = try self.gpa.alloc(u32, 1 << 16);
            defer self.gpa.free(toks);
            const len = std.c.fread(@ptrCast(toks.ptr), 4, toks.len, in);
            const out = std.c.fopen(out_path, "wb") orelse return error.DeepseekLogitsFile;
            defer _ = std.c.fclose(out);
            var text = try self.initCache(len + 64);
            defer text.deinit();
            // TF_DS_LOGITS_ROWS: the rows a call (16 or more take the tensor units, as a prompt chunk does)
            const step: usize = if (std.c.getenv("TF_DS_LOGITS_ROWS")) |v| std.fmt.parseInt(usize, std.mem.span(v), 10) catch 8 else 8;
            // TF_DS_CAPTURE=dir: the dense projections' inputs too, a file a layer there (fwd.Capture)
            var cap: fwd.Capture = undefined;
            var sections: [fwd.sections.len]f64 = @splat(0);
            if (std.c.getenv("TF_DS_CAPTURE")) |dir| {
                for (&cap.files, 0..) |*f, i| {
                    var name: [1024]u8 = undefined;
                    const path = try std.fmt.bufPrint(&name, "{s}/layer-{d:0>2}.bf16\x00", .{ std.mem.span(dir), i });
                    f.* = std.c.fopen(@ptrCast(path.ptr), "wb") orelse return error.DeepseekLogitsFile;
                }
                cap.layer = 0;
                cap.failed = false;
                fwd.capture = &cap;
                fwd.profile = &sections;
            }
            defer if (fwd.capture != null) {
                for (cap.files) |f| _ = std.c.fclose(f);
                fwd.capture = null;
                fwd.profile = null;
            };
            var at: usize = 0;
            while (at < len) {
                const w = @min(@max(1, @min(step, self.scratch.rows)), len - at);
                try fwd.run(self.model, &self.scratch, &text, toks[at..][0..w], .all, null);
                if (std.c.fwrite(self.scratch.logits.contents(), c.vocab * 2, w, out) != w) return error.DeepseekLogitsFile;
                at += w;
            }
            if (fwd.capture != null and cap.failed) return error.DeepseekLogitsFile;
            std.log.info("deepseek_v41: the logits after each of {d} tokens written", .{len});
        };
        if (std.c.getenv("TF_DS_DRAFT_IN")) |in_path| if (std.c.getenv("TF_DS_DRAFT_OUT")) |dir| {
            // what a draft head trains on: a file's texts (u32 n, then n tokens, a text after another), each through
            // the model from position 0 in calls of TF_DS_LOGITS_ROWS rows (8). To files in the folder, a position
            // after another: what the head reads of it (the target layers' stream means, bf16 [targets x hidden]:
            // mh.bf16), the model's own head's input (bf16 [hidden]: normed.bf16) and its greedy next token
            // (pick.u32). And a call after another (draft.bin): the head's own picks and their probabilities from
            // the call's last row with that greedy token pending, as a round of the block's five rows and as one
            // of draft_rows (u32 [5], f32 [5], u32 [draft_rows], f32 [draft_rows]): what a trainer's forward of
            // the head must give, and how often each level lands as it is (TF_DS_DRAFT_NO_BLOCKS: left out).
            if (self.drafts == null) return error.DeepseekCheckpointHasNoDraftHead;
            const src = std.c.fopen(in_path, "rb") orelse return error.DeepseekLogitsFile;
            defer _ = std.c.fclose(src);
            var outs: [4]*std.c.FILE = undefined;
            for (&outs, [_][]const u8{ "mh.bf16", "normed.bf16", "pick.u32", "draft.bin" }) |*f, name| {
                var buf: [1024]u8 = undefined;
                const path = try std.fmt.bufPrint(&buf, "{s}/{s}\x00", .{ std.mem.span(dir), name });
                f.* = std.c.fopen(@ptrCast(path.ptr), "wb") orelse return error.DeepseekLogitsFile;
            }
            defer for (outs) |f| {
                _ = std.c.fclose(f);
            };
            const call_rows: usize = if (std.c.getenv("TF_DS_LOGITS_ROWS")) |v| std.fmt.parseInt(usize, std.mem.span(v), 10) catch 8 else 8;
            const text_ids = try self.gpa.alloc(u32, 1 << 16);
            defer self.gpa.free(text_ids);
            const greedy = try self.gpa.alloc(u32, @max(1, @min(call_rows, self.scratch.rows)));
            defer self.gpa.free(greedy);
            const blocks = std.c.getenv("TF_DS_DRAFT_NO_BLOCKS") == null; // set: draft.bin stays empty (a long pass)
            var n_texts: usize = 0;
            var n_rows: usize = 0;
            var wrote = true;
            const began = now();
            while (true) {
                var n: u32 = 0;
                if (std.c.fread(@ptrCast(&n), 4, 1, src) != 1) break;
                if (n == 0 or n > text_ids.len or std.c.fread(@ptrCast(text_ids.ptr), 4, n, src) != n) return error.DeepseekLogitsFile;
                var one = try self.initCache(n + 64);
                defer one.deinit();
                var at: usize = 0;
                while (at < n) {
                    const w = @min(greedy.len, n - at);
                    try fwd.run(self.model, &self.scratch, &one, text_ids[at..][0..w], .all, null);
                    const gpu_ids = self.scratch.argmax.slice(u32, w);
                    const rows_logits = self.scratch.logits.slice(u16, w * c.vocab);
                    for (greedy[0..w], 0..) |*p, r| {
                        if (fwd.gpu_pick and gpu_ids[r] < c.vocab) {
                            p.* = gpu_ids[r];
                            continue;
                        }
                        var top: f32 = -std.math.inf(f32);
                        for (rows_logits[r * c.vocab ..][0..c.vocab], 0..) |bits, id| {
                            const v: f32 = @bitCast(@as(u32, bits) << 16);
                            if (v > top) {
                                top = v;
                                p.* = @intCast(id);
                            }
                        }
                    }
                    wrote = wrote and std.c.fwrite(self.scratch.mh.contents(), c.draft_targets.len * c.hidden * 2, w, outs[0]) == w;
                    wrote = wrote and std.c.fwrite(self.scratch.normed.contents(), c.hidden * 2, w, outs[1]) == w;
                    wrote = wrote and std.c.fwrite(@ptrCast(greedy.ptr), 4, w, outs[2]) == w;
                    at += w;
                    if (!blocks) continue;
                    for ([_]usize{ c.draft_block, c.draft_rows }) |each| {
                        var block_ids: [c.draft_rows]u32 = @splat(0);
                        var block_p: [c.draft_rows]f32 = @splat(0);
                        try fwd.draftMany(self.model, &self.drafts.?, &.{.{ .cache = &one, .token = greedy[w - 1], .at = at - 1, .out = &block_ids, .probs = &block_p }}, each);
                        wrote = wrote and std.c.fwrite(@ptrCast(&block_ids), 4, each, outs[3]) == each;
                        wrote = wrote and std.c.fwrite(@ptrCast(&block_p), 4, each, outs[3]) == each;
                    }
                }
                n_texts += 1;
                n_rows += n;
            }
            if (!wrote) return error.DeepseekLogitsFile;
            std.log.info("deepseek_v41: a draft head's rows of {d} texts, {d} positions, written in {d:.0} s", .{ n_texts, n_rows, (now() - began) / 1000 });
        };
        if (std.c.getenv("TF_DS_TAIL_CHECK") != null) {
            // a prompt pass with the decoder layers over a tail (runEncoder at enc_chunk_rows, runTail) against every
            // layer over every row (3968-row runChunk): logits and kept state, byte for byte
            const n_full: usize = @min(self.scratch.rows, @as(usize, st.max_rows));
            const n_enc: usize = @min(self.scratch.rows, enc_chunk_rows);
            const carry = try self.takeCarry();
            defer self.giveCarry(carry);
            for ([_]usize{ 600, 1500, 3000, n_full, n_full + 1500, n_enc, n_enc + 41, 2 * n_enc + 41 }) |len| {
                const toks = try self.gpa.alloc(u32, len);
                defer self.gpa.free(toks);
                for (toks, 0..) |*id, i| id.* = @intCast((i * 7919 + 13 + len) % c.vocab);
                var kept: [2]*snapshot.Snap = undefined;
                var logits: [2][]u8 = undefined;
                var ms: [2]f64 = undefined;
                for (0..2) |turn| {
                    var pass = try self.initCache(len + 64);
                    defer pass.deinit();
                    const t0 = now();
                    const step = if (turn == 0) n_full else n_enc;
                    var at: usize = 0;
                    while (at < len) {
                        const end = @min(len, at + step);
                        if (turn == 0) {
                            try fwd.runChunk(self.model, &self.scratch, &pass, toks[at..end], if (end == len) .last else .none, null, null);
                        } else {
                            try fwd.runEncoder(self.model, &self.scratch, &pass, toks[at..end], null, carry);
                            if (end == len) {
                                const rows = @min(len, st.tailRows(st.dec_first));
                                try fwd.runTail(self.model, &self.scratch, &pass, toks[len - rows ..], carry, .last);
                            }
                        }
                        at = end;
                    }
                    ms[turn] = now() - t0;
                    kept[turn] = try snapshot.save(self.gpa, &pass, @intCast(len));
                    logits[turn] = try self.gpa.dupe(u8, pass.logits.contents()[0 .. c.vocab * 2]);
                }
                defer for (kept, logits) |k, l| {
                    snapshot.drop(self.gpa, k);
                    self.gpa.free(l);
                };
                var state: usize = 0;
                var first_diff: usize = std.math.maxInt(usize);
                for (kept[0].bytes, kept[1].bytes, 0..) |u, v, bi| if (u != v) {
                    state += 1;
                    if (first_diff == std.math.maxInt(usize)) first_diff = bi;
                };
                var out: usize = 0;
                for (logits[0], logits[1]) |u, v| out += @intFromBool(u != v);
                std.log.info("deepseek_v41 tail check: {d} rows: every layer {d:.0} ms ({d:.0} tok/s), decoder over a tail {d:.0} ms ({d:.0} tok/s); {d} of {d} state bytes (first@{d}) and {d} of {d} logit bytes differ", .{ len, ms[0], @as(f64, @floatFromInt(len)) * 1e3 / ms[0], ms[1], @as(f64, @floatFromInt(len)) * 1e3 / ms[1], state, kept[0].bytes.len, if (state > 0) first_diff else 0, out, logits[0].len });
            }
        }
        if (std.c.getenv("TF_DS_PROFILE_CHUNK") != null) { // a lone prompt chunk by section, at depth one chunk
            const n: usize = @min(self.scratch.rows, @as(usize, st.max_rows));
            const enc_n: usize = @min(self.scratch.rows, enc_chunk_rows);
            const total_toks: usize = @max(3 * n, 3 * enc_n);
            var big = try self.initCache(total_toks);
            defer big.deinit();
            const toks = try self.gpa.alloc(u32, total_toks);
            defer self.gpa.free(toks);
            for (toks, 0..) |*id, i| id.* = @intCast((i * 7919 + 13) % c.vocab);
            try fwd.run(self.model, &self.scratch, &big, toks[0..n], .none, null);
            var sections: [fwd.sections.len]f64 = @splat(0);
            const t0 = now();
            try fwd.run(self.model, &self.scratch, &big, toks[n .. 2 * n], .none, null);
            const plain = now() - t0;
            fwd.profile = &sections;
            try fwd.run(self.model, &self.scratch, &big, toks[2 * n .. 3 * n], .none, null);
            fwd.profile = null;
            var total: f64 = 0;
            for (sections) |v| total += v;
            std.log.info("deepseek_v41 profile: a lone chunk of {d} rows: {d:.0} ms ({d:.0} tok/s); by section {d:.0} ms in all", .{ n, plain, @as(f64, @floatFromInt(n)) * 1e3 / plain, total * 1e3 });
            for (sections, fwd.sections) |v, name| std.log.info("deepseek_v41 profile:   {s}: {d:.1} ms", .{ name, v * 1e3 });
            // the same chunk as a prompt pass takes it: the encoder layers over every row (up to enc_n = 7936), then the decoder's tail
            const carry = try self.takeCarry();
            defer self.giveCarry(carry);
            big.len = 0;
            big.engram_ids.shrinkRetainingCapacity(0);
            try fwd.runEncoder(self.model, &self.scratch, &big, toks[0..enc_n], null, carry);
            const t1 = now();
            try fwd.runEncoder(self.model, &self.scratch, &big, toks[enc_n .. 2 * enc_n], null, carry);
            const enc_ms = now() - t1;
            const rows = st.tailRows(st.dec_first);
            const t2 = now();
            try fwd.runTail(self.model, &self.scratch, &big, toks[2 * enc_n - rows .. 2 * enc_n], carry, .last);
            const tail_ms = now() - t2;
            var enc: [fwd.sections.len]f64 = @splat(0);
            fwd.profile = &enc;
            try fwd.runEncoder(self.model, &self.scratch, &big, toks[2 * enc_n .. 3 * enc_n], null, carry);
            const tc = self.scratch.tile_counts.slice(u32, 6); // the last encoder layer's gathers, as its sort counted them
            std.log.info("deepseek_v41 profile: the last encoder layer's expert tiles for {d} slots: {d} of the gate and up, {d} of w2", .{ enc_n * c.topk, tc[1], tc[4] });
            var dec: [fwd.sections.len]f64 = @splat(0);
            fwd.profile = &dec;
            try fwd.runTail(self.model, &self.scratch, &big, toks[3 * enc_n - rows .. 3 * enc_n], carry, .last);
            fwd.profile = null;
            std.log.info("deepseek_v41 profile: the chunk ({d} rows) through the encoder layers: {d:.0} ms ({d:.0} tok/s); a tail of {d} rows: {d:.0} ms; by section, encoder then tail:", .{ enc_n, enc_ms, @as(f64, @floatFromInt(enc_n)) * 1e3 / enc_ms, rows, tail_ms });
            for (enc, dec, fwd.sections) |u, v, name| std.log.info("deepseek_v41 profile:   {s}: {d:.1} ms, {d:.1} ms", .{ name, u * 1e3, v * 1e3 });
        }
        if (std.c.getenv("TF_DS_PROFILE") != null) { // GPU ms by section of shared forwards (each section its own waited buffer)
            for ([_][2]usize{ .{ 1, 1 }, .{ 1, 6 }, .{ 4, 24 }, .{ 16, 64 }, .{ 32, 192 }, .{ 64, 256 }, .{ 64, 384 }, .{ 96, 576 }, .{ 128, 512 } }) |run| {
                const n = run[0];
                if (n > n_caches) continue;
                const each = run[1] / n;
                var segs: [max_streams]fwd.Seg = undefined;
                for (segs[0..n], caches[0..n], 0..) |*g, cc, k| g.* = .{ .cache = cc, .tokens = ids[(k * 7) % 240 ..][0..each], .r0 = k * each }; // each stream its own tokens (its own experts)
                var sections: [fwd.sections.len]f64 = @splat(0);
                fwd.profile = &sections;
                const reps = 3;
                for (0..reps) |_| {
                    try fwd.many(self.model, &self.scratch, segs[0..n], .all);
                    for (caches[0..n]) |cc| cc.len = base;
                }
                fwd.profile = null;
                var total: f64 = 0;
                for (sections) |v| total += v;
                std.log.info("deepseek_v41 profile: {d} streams {d} rows, {d:.1} ms in all", .{ n, run[1], total * 1e3 / reps });
                for (sections, fwd.sections) |v, name| std.log.info("deepseek_v41 profile:   {s}: {d:.2} ms", .{ name, v * 1e3 / reps });
            }
        }
    }

    /// TF_DS_FOLD_CHECK: the folded fp4 tiles against sums on the host, over the int8 x the kernels made and the
    /// checkpoint's own codes and scale bytes: three experts' rows through the gate and up into SwiGLU, then
    /// through w2; then the same with those experts' tiles taking the wide steps.
    fn foldCheck(self: *Metal) !void {
        const m = self.model;
        const s = &self.scratch;
        const p = m.kernels.nax_fp4f orelse return;
        const qf: usize = @import("kernels.zig").fold_cols;
        const fp4 = [16]f64{ 0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6 };
        const picks = [_][2]usize{ .{ 5, 37 }, .{ 77, 3 }, .{ 300, 56 } }; // (expert, slots): partial tiles, a tail
        const slots: usize = 96;
        const rows = slots / c.topk;
        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        const offs = try m.device.buffer((c.experts + 1) * 4, opts);
        defer offs.deinit();
        const order = try m.device.buffer(slots * 4, opts);
        defer order.deinit();
        var owner: [slots]usize = undefined;
        {
            var before: usize = 0;
            for (offs.slice(i32, c.experts), 0..) |*v, ex| {
                v.* = @intCast(before);
                for (picks) |pk| if (pk[0] == ex) {
                    for (owner[before..][0..pk[1]]) |*o| o.* = ex;
                    before += pk[1];
                };
            }
            offs.slice(i32, c.experts + 1)[c.experts] = @intCast(before);
            std.debug.assert(before == slots);
        }
        for (order.slice(i32, slots), 0..) |*v, i| v.* = @intCast(i);
        var prng = std.Random.DefaultPrng.init(11);
        const rnd = prng.random();
        const half = struct {
            fn of(v: f32) u16 { // bf16, round to nearest even
                const u: u32 = @bitCast(v);
                return @intCast((u + 0x7fff + ((u >> 16) & 1)) >> 16);
            }
            fn back(h: u16) f64 {
                return @as(f32, @bitCast(@as(u32, h) << 16));
            }
        };
        for (s.normed.slice(u16, rows * c.hidden), 0..) |*v, i| v.* = half.of((rnd.float(f32) * 4 - 2) * @as(f32, if (i % 97 == 0) 40 else 1));
        for (s.wsort.slice(f32, slots), 0..) |*v, i| v.* = 0.5 + @as(f32, @floatFromInt(i)) / 200.0;
        const cols_glu = [_]usize{ 0, 1, 15, 16, 31, 32, 63, 64, 1000, c.moe_inter - 1 };
        const cols_w2 = [_]usize{ 0, 1, 31, 32, 63, 64, 2500, c.hidden - 1 };
        const sample = [_]usize{ 0, 15, 16, 36, 37, 39, 40, 71, 72, 95 };
        const xq_keep = try self.gpa.alloc(i8, rows * c.hidden);
        defer self.gpa.free(xq_keep);
        const xa_keep = try self.gpa.alloc(f32, rows * (c.hidden / qf));
        defer self.gpa.free(xa_keep);
        for ([_]usize{ 0, 15 }) |li| {
            const mo = &m.weights.layers[li].moe;
            if (!mo.w1.one.fp4 or mo.w1.fold == null or mo.w3.fold == null or mo.w2.fold == null) continue;
            for ([_]bool{ false, true }) |wide| {
                var was: [3][picks.len]u8 = undefined;
                for ([_]*const rowp.Experts{ &mo.w1, &mo.w3, &mo.w2 }, &was) |x, *keep| for (picks, keep) |pk, *k| {
                    const flag = &x.fold.?.slice(u8, x.experts * x.one.n + x.experts)[x.experts * x.one.n + pk[0]];
                    k.* = flag.*;
                    if (wide) flag.* = 1;
                };
                defer for ([_]*const rowp.Experts{ &mo.w1, &mo.w3, &mo.w2 }, was) |x, keep| for (picks, keep) |pk, k| {
                    x.fold.?.slice(u8, x.experts * x.one.n + x.experts)[x.experts * x.one.n + pk[0]] = k;
                };
                const sums = fwd.Ref{ .buf = s.sums };
                const xq = fwd.Ref{ .buf = s.xq };
                const xa = fwd.Ref{ .buf = s.xa };
                { // the gate and up into SwiGLU
                    const pool = mtl.objc.Pool.push();
                    defer pool.pop();
                    var cb = m.queue.commandBuffer();
                    var e = cb.compute(.serial);
                    am.quantRows(e, p, @intCast(qf), fwd.Ref{ .buf = s.normed }, sums, xq, xa, @intCast(rows), c.hidden);
                    am.bindScales(e, xa);
                    am.gatherGluWeighted(e, p, xq, sums, fwd.matrixFor(mo.w1, true, true), fwd.matrixFor(mo.w3, true, true), fwd.Ref{ .buf = offs }, fwd.Ref{ .buf = order }, fwd.Ref{ .buf = s.wsort }, fwd.Ref{ .buf = s.act }, @intCast(slots), c.experts, c.topk, c.swiglu_limit);
                    e.end();
                    cb.commit();
                    cb.wait();
                    if (cb.status() != .completed) return error.DeepseekGpuFailed;
                }
                @memcpy(xq_keep, s.xq.slice(i8, rows * c.hidden));
                @memcpy(xa_keep, s.xa.slice(f32, rows * (c.hidden / qf)));
                var worst: [2]f64 = .{ 0, 0 };
                var checked: [2]usize = .{ 0, 0 };
                const act = s.act.slice(u16, slots * c.moe_inter);
                for (sample) |i| for (cols_glu) |n| {
                    var gu: [2]f64 = .{ 0, 0 };
                    for ([_]*const rowp.Experts{ &mo.w1, &mo.w3 }, &gu) |x, *sum| {
                        const w: [*]const u8 = x.one.w.contents() + x.one.w_off + (owner[i] * x.one.n + n) * (x.one.k / 2);
                        const sc: [*]const u8 = x.codes.?.contents() + x.codes_off + (owner[i] * x.one.n + n) * (x.one.k / 32);
                        for (0..x.one.k) |k| {
                            const nib = (w[k / 2] >> @intCast(4 * (k % 2))) & 15;
                            const xv = @as(f64, xa_keep[(i / c.topk) * (c.hidden / qf) + k / qf]) * @as(f64, @floatFromInt(xq_keep[(i / c.topk) * c.hidden + k]));
                            sum.* += fp4[nib] * std.math.ldexp(@as(f64, 1), @as(i32, sc[k / 32]) - 127) * xv;
                        }
                    }
                    const g = @min(half.back(half.of(@floatCast(gu[0]))), @as(f64, c.swiglu_limit));
                    const u = std.math.clamp(half.back(half.of(@floatCast(gu[1]))), -@as(f64, c.swiglu_limit), @as(f64, c.swiglu_limit));
                    const want = @as(f64, s.wsort.slice(f32, slots)[i]) * (g / (1 + @exp(-g)) * u);
                    const got = half.back(act[i * c.moe_inter + n]);
                    worst[0] = @max(worst[0], @abs(got - want) / (@abs(want) + 1e-3));
                    checked[0] += 1;
                };
                { // w2 over the activations the kernel wrote
                    const pool = mtl.objc.Pool.push();
                    defer pool.pop();
                    var cb = m.queue.commandBuffer();
                    var e = cb.compute(.serial);
                    am.quantRows(e, p, @intCast(qf), fwd.Ref{ .buf = s.act }, sums, xq, xa, @intCast(slots), c.moe_inter);
                    am.bindScales(e, xa);
                    am.gatherTo(e, p, xq, sums, fwd.matrixFor(mo.w2, true, true), fwd.Ref{ .buf = offs }, fwd.Ref{ .buf = s.experts }, fwd.Ref{ .buf = order }, @intCast(slots), c.experts);
                    e.end();
                    cb.commit();
                    cb.wait();
                    if (cb.status() != .completed) return error.DeepseekGpuFailed;
                }
                const q2 = s.xq.slice(i8, slots * c.moe_inter);
                const a2 = s.xa.slice(f32, slots * (c.moe_inter / qf));
                const out = s.experts.slice(u16, slots * c.hidden);
                for (sample) |i| for (cols_w2) |n| {
                    const x = &mo.w2;
                    const w: [*]const u8 = x.one.w.contents() + x.one.w_off + (owner[i] * x.one.n + n) * (x.one.k / 2);
                    const sc: [*]const u8 = x.codes.?.contents() + x.codes_off + (owner[i] * x.one.n + n) * (x.one.k / 32);
                    var want: f64 = 0;
                    var mag: f64 = 0;
                    for (0..x.one.k) |k| {
                        const nib = (w[k / 2] >> @intCast(4 * (k % 2))) & 15;
                        const xv = @as(f64, a2[i * (c.moe_inter / qf) + k / qf]) * @as(f64, @floatFromInt(q2[i * c.moe_inter + k]));
                        const t = fp4[nib] * std.math.ldexp(@as(f64, 1), @as(i32, sc[k / 32]) - 127) * xv;
                        want += t;
                        mag += @abs(t);
                    }
                    const got = half.back(out[i * c.hidden + n]);
                    worst[1] = @max(worst[1], @abs(got - want) / (@abs(want) + 1e-4 * mag + 1e-30));
                    checked[1] += 1;
                };
                std.log.info("deepseek_v41 fold check: layer {d}{s}: gate, up and SwiGLU at {d} values off the host's by {e:.2} at most (relative); w2 at {d} values by {e:.2} (a bf16 step is 3.9e-3)", .{ li, if (wide) " (wide steps)" else "", checked[0], worst[0], checked[1], worst[1] });
            }
        }
    }

    /// TF_DS_LAT, TF_DS_TILE_LAT: the tensor units alone, by operand types.
    fn peakCheck(self: *Metal) !void {
        // the tensor units alone: multiply-accumulates on register values, 16,384 threadgroups of four simdgroups
        for (self.model.kernels.nax_peak, [_][]const u8{ "bf16", "int8", "bf16 by int8" }) |pipe, name| if (pipe) |p| {
            const reps: i32 = 100;
            const tgs: [2]usize = .{ 128, 128 };
            var peak_s: f64 = std.math.floatMax(f64);
            for (0..3) |_| {
                const pool = mtl.objc.Pool.push();
                defer pool.pop();
                var cb = self.model.queue.commandBuffer();
                var e = cb.compute(.concurrent);
                e.setPipeline(p);
                e.setBuffer(self.scratch.logits, 0, 0);
                e.setBytes(std.mem.asBytes(&reps), 1);
                e.dispatchGroups(mtl.Size.of(tgs[0], tgs[1], 1), mtl.Size.of(128, 1, 1));
                e.end();
                cb.commit();
                cb.wait();
                if (cb.status() != .completed) return error.DeepseekGpuFailed;
                peak_s = @min(peak_s, cb.gpuSeconds());
            }
            const macs = @as(f64, @floatFromInt(tgs[0] * tgs[1] * 4 * @as(usize, @intCast(reps)) * 8)) * 8192.0;
            std.log.info("deepseek_v41 latency: the tensor units alone, {s}: {d:.1}e12 multiply-accumulates a second ({d:.2} ms)", .{ name, macs / peak_s / 1e12, peak_s * 1e3 });
        };
    }

    /// TF_DS_LAT: a wide round's projections whole and in depth stretches on the same rows: how far their outputs
    /// part (the stretches add in another order: a few bf16 steps at most).
    fn splitCheck(self: *Metal, cache: *st.Cache) !void {
        const m = self.model;
        const s = &self.scratch;
        const rows = 61;
        const l = &m.weights.layers[7];
        const a = &l.attn;
        const Case = enum { wq_a_wkv, wq_b, wo_a, wo_b, shared };
        for ([_]Case{ .wq_a_wkv, .wq_b, .wo_a, .wo_b, .shared }) |case| {
            const outs: [2]struct { buf: mtl.Buffer, n: usize } = switch (case) {
                .wq_a_wkv => .{ .{ .buf = s.qr, .n = c.q_rank }, .{ .buf = s.kv, .n = c.head_dim } },
                .wq_b => .{ .{ .buf = s.q, .n = c.heads * c.head_dim }, .{ .buf = s.q, .n = 0 } },
                .wo_a => .{ .{ .buf = s.oa, .n = c.o_groups * c.o_rank }, .{ .buf = s.oa, .n = 0 } },
                .wo_b => .{ .{ .buf = s.branch, .n = c.hidden }, .{ .buf = s.branch, .n = 0 } },
                .shared => .{ .{ .buf = s.sh_gate, .n = c.moe_inter }, .{ .buf = s.sh_up, .n = c.moe_inter } },
            };
            var whole: [2][]u16 = undefined;
            for (&whole, outs) |*w, o| w.* = try self.gpa.alloc(u16, rows * o.n);
            defer for (whole) |w| self.gpa.free(w);
            for ([_]bool{ false, true }) |split| {
                const pool = mtl.objc.Pool.push();
                defer pool.pop();
                var cb = m.queue.commandBuffer();
                var e = cb.compute(.concurrent);
                const x: fwd.Enc = .{ .ep = &e, .cbp = &cb, .m = m, .s = s, .rows = rows, .base = cache.len, .units = true, .split = split };
                switch (case) {
                    .wq_a_wkv => x.linearPair(a.wq_a, a.wkv, s.normed, 0, s.qr, s.kv, rows),
                    .wq_b => x.linear(a.wq_b, s.qr, 0, s.q, 0, rows),
                    .wo_a => x.woA(a.wo_a, rows),
                    .wo_b => x.linear(a.wo_b, s.oa, 0, s.branch, 0, rows),
                    .shared => x.linearPair(l.moe.shared.w1, l.moe.shared.w3, s.normed, 0, s.sh_gate, s.sh_up, rows),
                }
                e.end();
                cb.commit();
                cb.wait();
                if (cb.status() != .completed) return error.DeepseekGpuFailed;
                for (whole, outs) |w, o| {
                    const got = o.buf.slice(u16, rows * o.n);
                    if (!split) {
                        @memcpy(w, got);
                        continue;
                    }
                    var differ: usize = 0;
                    var far: f32 = 0;
                    var top: f32 = 0;
                    for (w, got) |u, v| {
                        const fu: f32 = @bitCast(@as(u32, u) << 16);
                        const fv: f32 = @bitCast(@as(u32, v) << 16);
                        differ += @intFromBool(u != v);
                        far = @max(far, @abs(fu - fv));
                        top = @max(top, @abs(fu));
                    }
                    if (o.n > 0) std.log.info("deepseek_v41 latency: {s} [{d}, {d}] in stretches: {d} of {d} values differ, by {e:.2} at most (largest value {e:.2})", .{ @tagName(case), rows, o.n, differ, w.len, far, top });
                }
            }
        }
    }

    /// TF_DS_LAT: the routed w1 of slots that share experts, one slot after another against as units of two (and of
    /// up to four): the outputs must be the same bits.
    /// TF_DS_LAT: the routed w1, w3 and w2 of slots over coded scales and biases against the checkpoint's own.
    fn codedCheck(self: *Metal, cache: *st.Cache) !void {
        const m = self.model;
        const s = &self.scratch;
        const slots = 72;
        const ids = try m.device.buffer(slots * 4, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
        defer ids.deinit();
        defer rowp.coded = true;
        for ([_]usize{ 0, 5, 15, 29, 39 }) |li| {
            const mo = &m.weights.layers[li].moe;
            if (mo.w1.codes == null) {
                std.log.info("deepseek_v41 latency: layer {d}: no coded scales", .{li});
                continue;
            }
            for (ids.slice(u32, slots), 0..) |*v, i| v.* = @intCast((i * 53 + li * 7 + 1) % c.experts);
            inline for (.{ "w1", "w3", "w2" }) |name| {
                const xs = @field(mo, name);
                const wide_out = comptime std.mem.eql(u8, name, "w2");
                const n = slots * xs.one.n;
                const want = try self.gpa.alloc(u16, n);
                defer self.gpa.free(want);
                for ([_]bool{ false, true }) |by_code| {
                    const pool = mtl.objc.Pool.push();
                    defer pool.pop();
                    rowp.coded = by_code;
                    var cb = m.queue.commandBuffer();
                    var e = cb.compute(.concurrent);
                    const x: fwd.Enc = .{ .ep = &e, .cbp = &cb, .m = m, .s = s, .rows = slots / c.topk, .base = cache.len };
                    if (wide_out) x.indexed(xs, slots, s.act, ids, s.experts) else x.indexed(xs, slots, s.normed, ids, s.gate);
                    e.end();
                    cb.commit();
                    cb.wait();
                    if (cb.status() != .completed) return error.DeepseekGpuFailed;
                    const got = (if (wide_out) s.experts else s.gate).slice(u16, n);
                    if (!by_code) {
                        @memcpy(want, got);
                        continue;
                    }
                    var differ: usize = 0;
                    var nonzero: usize = 0;
                    for (want, got) |u, v| {
                        differ += @intFromBool(u != v);
                        nonzero += @intFromBool(u & 0x7fff != 0);
                    }
                    std.log.info("deepseek_v41 latency: layer {d} ({d}-bit) {s} of {d} slots over coded scales: {d} of {d} values differ ({d} nonzero)", .{ li, xs.one.bits, name, slots, differ, n, nonzero });
                }
            }
        }
    }

    fn unitsCheck(self: *Metal, cache: *st.Cache) !void {
        const m = self.model;
        const s = &self.scratch;
        const slots = 72;
        const ids = try m.device.buffer(slots * 4, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
        defer ids.deinit();
        for ([_]usize{ 5, 15 }) |li| for ([_]i32{ 2, 0 }) |single| {
            const mo = &m.weights.layers[li].moe;
            // experts with 1, 2, 3, 4 and 5 slots among the 72
            for (ids.slice(u32, slots), 0..) |*v, i| {
                const at = i % 15;
                const which: usize = if (at < 1) 0 else if (at < 3) 1 else if (at < 6) 2 else if (at < 10) 3 else 4;
                v.* = @intCast((i / 15) * 5 + which + 20);
            }
            const n = slots * mo.w1.one.n;
            const want = try self.gpa.alloc(u16, n);
            defer self.gpa.free(want);
            for ([_]bool{ false, true }) |units| {
                const pool = mtl.objc.Pool.push();
                defer pool.pop();
                var cb = m.queue.commandBuffer();
                var e = cb.compute(.concurrent);
                const x: fwd.Enc = .{ .ep = &e, .cbp = &cb, .m = m, .s = s, .rows = slots / c.topk, .base = cache.len };
                if (units) {
                    ffn.groupUnits(x, mo, ids, 0, slots, c.experts, single, 0);
                    x.grouped(mo.w1, slots, s.normed, s.units, s.gate, false);
                } else x.indexed(mo.w1, slots, s.normed, ids, s.gate);
                e.end();
                cb.commit();
                cb.wait();
                if (cb.status() != .completed) return error.DeepseekGpuFailed;
                const got = s.gate.slice(u16, n);
                if (!units) {
                    @memcpy(want, got);
                    continue;
                }
                var differ: usize = 0;
                for (want, got) |u, v| differ += @intFromBool(u != v);
                std.log.info("deepseek_v41 latency: layer {d} ({d}-bit) w1 of {d} slots as units (single {d}, pairs kernel {}): {d} of {d} values differ from one slot after another", .{ li, mo.w1.one.bits, slots, single, rowp.lean_pairs, differ, n });
            }
        };
    }

    /// TF_DS_LAT: a kernel's dispatch (or a few) 200 times behind barriers in one command buffer: GPU us a repetition.
    /// `cold`: each repetition its own weights (other experts, another layer's matrix), as a forward meets them.
    const LatOp = enum { w1, w2, touch_w1, touch_then_w1, wq_b, touch_wq_b, touch_then_wq_b, boundary, boundary_then_wq_b, touch_with_boundary_then_wq_b, head, sh_w1, wo_b, rows_boundary, b_w1, w1_b, split, split_w1, merge, merge_w1, router, router_w1, wqb_w1, w1_wqb, wqb_rows, woa_rows, woa_w1, w13, b_w13, tile_glu, tile_w2, u_wq_a, u_wkv, u_wq_b, u_wo_a, u_wo_b, u_sh_w1, u_boundary, u_rms, u_rope, u_fp8, u_sums_o, u_sums_x, u_head, u_qrows, units_w1, router_cols, router_row, u_attend, glu, sh_glu, route, emix, rms, kvfin, split_picks, merge_picks, pair, sh13, sh_w2, w2_sh, embed_none };
    const LatIds = enum { distinct, pairs, same };
    const LatCase = struct { op: LatOp, n: usize, layer: usize = 5, ids: LatIds = .distinct, cold: bool = false, stride: usize = 64, mode: u32 = 0, per: usize = 1 };
    fn latency(self: *Metal, cache: *st.Cache, which: enum { all, tiles, rows }) !void {
        const tiles = which == .tiles;
        const m = self.model;
        const s = &self.scratch;
        const total = 32768;
        const ids = try m.device.buffer(total * 4, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
        defer ids.deinit();
        // the tiles at a chunk's size: n experts with `per` sorted rows each, layers of each width
        const tile_cases = [_]LatCase{
            .{ .op = .tile_glu, .n = 384, .per = 62, .cold = true },             .{ .op = .tile_w2, .n = 384, .per = 62, .cold = true },
            .{ .op = .tile_glu, .n = 372, .per = 64, .cold = true },             .{ .op = .tile_w2, .n = 372, .per = 64, .cold = true },
            .{ .op = .tile_glu, .n = 384, .per = 32, .cold = true },             .{ .op = .tile_w2, .n = 384, .per = 32, .cold = true },
            .{ .op = .tile_glu, .n = 384, .per = 16, .cold = true },             .{ .op = .tile_w2, .n = 384, .per = 16, .cold = true },
            .{ .op = .tile_glu, .n = 186, .per = 128, .cold = true },            .{ .op = .tile_w2, .n = 186, .per = 128, .cold = true },
            .{ .op = .tile_glu, .n = 384, .per = 62, .cold = true, .layer = 15 }, .{ .op = .tile_w2, .n = 384, .per = 62, .cold = true, .layer = 15 },
            .{ .op = .tile_glu, .n = 372, .per = 64, .cold = true, .layer = 15 }, .{ .op = .tile_w2, .n = 372, .per = 64, .cold = true, .layer = 15 },
        };
        const row_cases = [_]LatCase{
            .{ .op = .w13, .n = 6, .cold = true },              .{ .op = .w13, .n = 36, .cold = true },
            .{ .op = .w2, .n = 6, .cold = true },               .{ .op = .w2, .n = 36, .cold = true },
            .{ .op = .w13, .n = 36, .cold = true, .layer = 15 }, .{ .op = .w2, .n = 36, .cold = true, .layer = 15 },
            .{ .op = .w1, .n = 36 },
        };
        const all_cases = [_]LatCase{
            .{ .op = .u_attend, .n = 64 },                  .{ .op = .u_attend, .n = 256 },
            // a lone window's stages, each alone behind barriers (n slots, n / 6 rows; cold: each repetition its weights)
            .{ .op = .emix, .n = 6 },                       .{ .op = .emix, .n = 36 },
            .{ .op = .emix, .n = 6, .mode = 2 },            .{ .op = .emix, .n = 36, .mode = 2 },           .{ .op = .emix, .n = 36, .stride = 1 },
            .{ .op = .emix, .n = 96, .mode = 2 },           .{ .op = .emix, .n = 96 },                      .{ .op = .emix, .n = 384, .mode = 2 },      .{ .op = .emix, .n = 384 },
            .{ .op = .pair, .n = 6, .cold = true },         .{ .op = .pair, .n = 36, .cold = true },
            .{ .op = .rms, .n = 6 },                        .{ .op = .rms, .n = 36 },
            .{ .op = .kvfin, .n = 6 },                      .{ .op = .kvfin, .n = 36 },
            .{ .op = .wqb_rows, .n = 6, .cold = true },     .{ .op = .wqb_rows, .n = 36, .cold = true },
            .{ .op = .split_picks, .n = 6, .stride = 0 },   .{ .op = .split_picks, .n = 36, .stride = 0 },
            .{ .op = .merge_picks, .n = 6, .stride = 0 },   .{ .op = .merge_picks, .n = 36, .stride = 0 },
            .{ .op = .split_picks, .n = 6, .stride = 2 },   .{ .op = .split_picks, .n = 36, .stride = 2 },
            .{ .op = .merge_picks, .n = 6, .stride = 2 },   .{ .op = .merge_picks, .n = 36, .stride = 2 },
            .{ .op = .woa_rows, .n = 6, .cold = true },     .{ .op = .woa_rows, .n = 36, .cold = true },
            .{ .op = .wo_b, .n = 1, .cold = true },         .{ .op = .wo_b, .n = 6, .cold = true },
            .{ .op = .router, .n = 6, .cold = true },       .{ .op = .router, .n = 36, .cold = true },
            .{ .op = .router_row, .n = 36, .cold = true },  .{ .op = .router, .n = 96, .cold = true },      .{ .op = .router_cols, .n = 96, .cold = true },
            .{ .op = .router_row, .n = 96, .cold = true },  .{ .op = .router_cols, .n = 384, .cold = true }, .{ .op = .router_row, .n = 384, .cold = true },
            .{ .op = .router_cols, .n = 1152, .cold = true }, .{ .op = .router_row, .n = 1152, .cold = true },
            .{ .op = .emix, .n = 96 },                      .{ .op = .emix, .n = 96, .mode = 1 },           .{ .op = .emix, .n = 144 },
            .{ .op = .emix, .n = 144, .mode = 1 },          .{ .op = .emix, .n = 384 },                     .{ .op = .emix, .n = 384, .mode = 1 },
            .{ .op = .emix, .n = 1152 },                    .{ .op = .emix, .n = 1152, .mode = 1 },
            .{ .op = .sh13, .n = 6, .cold = true },         .{ .op = .sh13, .n = 36, .cold = true },
            .{ .op = .route, .n = 6 },                      .{ .op = .route, .n = 36 },
            .{ .op = .sh_glu, .n = 6 },                     .{ .op = .sh_glu, .n = 36 },
            .{ .op = .w13, .n = 6, .cold = true },          .{ .op = .w13, .n = 36, .cold = true },
            .{ .op = .w13, .n = 6, .cold = true, .mode = 1 }, .{ .op = .w13, .n = 36, .cold = true, .mode = 1 }, // mode 1: the checkpoint's scales and biases
            .{ .op = .w13, .n = 36, .cold = true, .layer = 15 }, .{ .op = .w13, .n = 36, .cold = true, .layer = 15, .mode = 1 },
            .{ .op = .w1, .n = 36 },                        .{ .op = .w1, .n = 36, .mode = 1 },
            .{ .op = .glu, .n = 6 },                        .{ .op = .glu, .n = 36 },
            .{ .op = .w2, .n = 6, .cold = true },           .{ .op = .w2, .n = 36, .cold = true },
            .{ .op = .w2, .n = 36, .cold = true, .mode = 1 }, .{ .op = .w2, .n = 36, .cold = true, .layer = 15 }, .{ .op = .w2, .n = 36, .cold = true, .layer = 15, .mode = 1 },
            .{ .op = .w2_sh, .n = 6, .cold = true },        .{ .op = .w2_sh, .n = 36, .cold = true },
            .{ .op = .sh_w2, .n = 6, .cold = true },        .{ .op = .sh_w2, .n = 36, .cold = true },
        };
        const cases: []const LatCase = switch (which) {
            .tiles => &tile_cases,
            .rows => &row_cases,
            .all => &all_cases,
        };
        const reps: usize = if (tiles) 8 else 200;
        const tile_counts = try m.device.buffer(64, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
        defer tile_counts.deinit();
        // the tiles' sorted rows: repetition r's `n` experts (its own when cold) with `per` rows each, in expert order
        const offs_stride = c.experts + 1;
        const offs_all = try m.device.buffer(reps * offs_stride * 4, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
        defer offs_all.deinit();
        const order = try m.device.buffer(32768 * 4, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
        defer order.deinit();
        for (order.slice(i32, 32768), 0..) |*v, i| v.* = @intCast(i);
        for (cases) |case| {
            const n = case.n;
            if (case.op == .u_attend) { // every row's picks: the cache's first 128 groups, then none
                for (s.picks.slice(i32, n * st.picks), 0..) |*v, i| v.* = if (i % st.picks < 128) @intCast(i % st.picks) else -1;
            }
            for (ids.slice(u32, total), 0..) |*v, i| v.* = @intCast(switch (case.ids) {
                .distinct => (i * 37 + 11) % c.experts,
                .pairs => (i / 2 * 37 + 11) % c.experts,
                .same => (i / n * 37 + 11) % c.experts,
            });
            for (0..reps) |r| {
                const first = if (case.cold) (r * n) % c.experts else 0;
                var before: usize = 0;
                const row_offs = offs_all.slice(i32, reps * offs_stride)[r * offs_stride ..][0..offs_stride];
                for (row_offs[0..c.experts], 0..) |*v, ex| {
                    v.* = @intCast(before);
                    if ((ex + c.experts - first) % c.experts < n) before += case.per;
                }
                row_offs[c.experts] = @intCast(before);
            }
            var best: f64 = std.math.floatMax(f64);
            rowp.coded = !(case.mode == 1 and (case.op == .w1 or case.op == .w2 or case.op == .w13));
            defer rowp.coded = true;
            for (0..3) |_| {
                const pool = mtl.objc.Pool.push();
                defer pool.pop();
                var cb = m.queue.commandBuffer();
                var e = cb.compute(.concurrent);
                fwd.pending_expand = false;
                fwd.clearMixes();
                const x: fwd.Enc = .{ .ep = &e, .cbp = &cb, .m = m, .s = s, .rows = n, .base = cache.len };
                for (0..reps) |r| {
                    const li = if (case.cold and r % 2 == 1) (case.layer + 1) % c.layers else case.layer; // a layer of the same width
                    const dl = &m.weights.layers[if (case.cold) r % c.layers else case.layer]; // dense: any layer
                    const l = &m.weights.layers[li];
                    const mo = &l.moe;
                    const off = if (case.cold) (r * n % (total - n)) * 4 else 0;
                    const one = mo.w1.one;
                    const bytes = one.n * one.k * one.bits / 8;
                    const qb = dl.attn.wq_b;
                    var xr = x;
                    xr.rows = @max(1, n / 6);
                    var xu = x; // a wide round's view: the tensor units, in depth stretches unless TF_DS_NO_SPLIT
                    xu.units = true;
                    xu.split = fwd.split_depth;
                    const qb_bytes = qb.n * qb.k * qb.bits / 8;
                    switch (case.op) {
                        .w1 => x.indexedAt(mo.w1, n, s.normed, ids, off, s.gate),
                        .w2 => x.indexedAt(mo.w2, n, s.act, ids, off, s.experts),
                        .touch_w1 => x.touch(one.w, one.w_off, bytes, n, case.stride, ids, off, case.mode),
                        .touch_then_w1 => {
                            x.touch(one.w, one.w_off, bytes, n, case.stride, ids, off, case.mode);
                            x.indexedAt(mo.w1, n, s.normed, ids, off, s.gate);
                        },
                        .wq_b => x.linear(qb, s.qr, 0, s.q, 0, n),
                        .touch_wq_b => x.touch(qb.w, qb.w_off, qb_bytes, 1, case.stride, null, 0, case.mode),
                        .touch_then_wq_b => {
                            x.touch(qb.w, qb.w_off, qb_bytes, 1, case.stride, null, 0, case.mode);
                            x.linear(qb, s.qr, 0, s.q, 0, n);
                        },
                        .boundary => x.boundary(l.hc_attn, s.pre[0], s.pre[1], l.attn_norm),
                        .boundary_then_wq_b => {
                            x.boundary(l.hc_attn, s.pre[0], s.pre[1], l.attn_norm);
                            x.linear(qb, s.qr, 0, s.q, 0, n);
                        },
                        .touch_with_boundary_then_wq_b => {
                            x.touch(qb.w, qb.w_off, qb_bytes, 1, case.stride, null, 0, case.mode);
                            x.with();
                            x.boundary(l.hc_attn, s.pre[0], s.pre[1], l.attn_norm);
                            x.linear(qb, s.qr, 0, s.q, 0, n);
                        },
                        .head => x.linear(m.weights.head, s.normed, 0, s.logits, 0, n),
                        .units_w1 => { // the slots grouped by expert (`stride`: ds_group_units' single), then w1 on the units
                            ffn.groupUnits(x, mo, ids, off, n, c.experts, @intCast(case.stride), 0);
                            x.grouped(mo.w1, n, s.normed, s.units, s.gate, false);
                        },
                        .u_wq_a => xu.linear(dl.attn.wq_a, s.normed, 0, s.qr, 0, n),
                        .u_wkv => xu.linear(dl.attn.wkv, s.normed, 0, s.kv, 0, n),
                        .u_wq_b => xu.linear(qb, s.qr, 0, s.q, 0, n),
                        .u_wo_a => xu.woA(dl.attn.wo_a, n),
                        .u_wo_b => xu.linear(dl.attn.wo_b, s.oa, 0, s.branch, 0, n),
                        .u_sh_w1 => x.linear(dl.moe.shared.w1, s.normed, 0, s.sh_gate, 0, n),
                        .u_boundary => xu.boundary(l.hc_attn, s.pre[0], s.pre[1], l.attn_norm),
                        .u_rms => xu.rms(s.qr, 0, l.attn.q_norm, s.qr, 0, n, c.q_rank),
                        .u_rope => xu.rope(s.q, n, c.heads, c.head_dim, s.pos, m.freq(li), false),
                        .u_fp8 => xu.fp8(s.o, n, c.heads * c.head_dim),
                        .u_sums_o => {
                            const pp = m.kernels.naxPipes(.{ .bits = qb.bits, .group = @intCast(qb.group) }).?;
                            xu.fence();
                            am.rowSums(e, pp, 64, fwd.Ref{ .buf = s.o }, fwd.Ref{ .buf = s.sums }, @intCast(n * c.o_groups), c.group_in);
                        },
                        .u_sums_x => {
                            const pp = m.kernels.naxPipes(.{ .bits = qb.bits, .group = @intCast(qb.group) }).?;
                            xu.fence();
                            am.rowSums(e, pp, 64, fwd.Ref{ .buf = s.normed }, fwd.Ref{ .buf = s.sums }, @intCast(n), c.hidden);
                        },
                        .u_head => xu.linear(m.weights.head, s.normed, 0, s.logits, 0, n),
                        .u_qrows => {
                            const pp = m.kernels.nax_i8[one.bits].?;
                            xu.fence();
                            am.quantRows(e, pp, 64, fwd.Ref{ .buf = s.normed }, fwd.Ref{ .buf = s.sums }, fwd.Ref{ .buf = s.xq }, fwd.Ref{ .buf = s.xa }, @intCast(n), c.hidden);
                        },
                        .tile_glu, .tile_w2 => { // as moe() takes them: the fp4 form, else the coded one, else int8
                            const fp4 = one.fp4;
                            const by_code = fp4 or (rowp.coded and mo.w1.codes != null and mo.w3.codes != null and mo.w2.codes != null and m.kernels.nax_coded[one.bits] != null);
                            const fold: ?am.Pipes = if (fp4 and mo.w1.fold != null) m.kernels.nax_fp4f else null;
                            const folded = fold != null;
                            const p = fold orelse if (fp4) m.kernels.nax_fp4.? else if (by_code) m.kernels.nax_coded[one.bits].? else m.kernels.nax_i8[one.bits] orelse m.kernels.nax[one.bits].?;
                            const int8 = fp4 or m.kernels.nax_i8[one.bits] != null;
                            const slots: u32 = @intCast(n * case.per);
                            const offs = fwd.Ref{ .buf = offs_all, .off = r * offs_stride * 4 };
                            const xin = fwd.Ref{ .buf = if (int8) s.xq else if (case.op == .tile_glu) s.normed else s.act };
                            const glu = case.op == .tile_glu;
                            const bm = am.tileRows(slots, c.experts, glu);
                            const tc = tile_counts.slice(u32, 3);
                            tc[0] = @intCast(if (glu) one.n / 32 else mo.w2.one.n / 64);
                            tc[1] = @intCast(n * ((case.per + bm - 1) / bm));
                            tc[2] = 1;
                            x.fence();
                            if (int8) am.bindScales(e, fwd.Ref{ .buf = s.xa });
                            if (glu) {
                                am.gatherGluWeightedCounted(e, p, xin, fwd.Ref{ .buf = s.sums }, fwd.matrixFor(mo.w1, by_code, folded), fwd.matrixFor(mo.w3, by_code, folded), offs, fwd.Ref{ .buf = order }, fwd.Ref{ .buf = s.wsort }, fwd.Ref{ .buf = s.act }, slots, c.experts, c.topk, c.swiglu_limit, fwd.Ref{ .buf = tile_counts });
                            } else am.gatherToCounted(e, p, xin, fwd.Ref{ .buf = s.sums }, fwd.matrixFor(mo.w2, by_code, folded), offs, fwd.Ref{ .buf = s.experts }, fwd.Ref{ .buf = order }, slots, c.experts, fwd.Ref{ .buf = tile_counts });
                        },
                        // a small dispatch on n / 6 rows beside (`with`) the routed w1 of their n slots
                        .rows_boundary => xr.boundary(l.hc_attn, s.pre[0], s.pre[1], l.attn_norm),
                        .b_w1 => {
                            xr.boundary(l.hc_attn, s.pre[0], s.pre[1], l.attn_norm);
                            x.with();
                            x.indexedAt(mo.w1, n, s.normed, ids, off, s.gate);
                        },
                        .w1_b => {
                            x.indexedAt(mo.w1, n, s.normed, ids, off, s.gate);
                            x.with();
                            xr.boundary(l.hc_attn, s.pre[0], s.pre[1], l.attn_norm);
                        },
                        .split => xr.attendSplit(s.q, cache.windows[li], cache.windows[li], s.picks, 0, xr.attnChunks(0, 0, -1), -1, m.freq(li), false),
                        .split_w1 => {
                            xr.attendSplit(s.q, cache.windows[li], cache.windows[li], s.picks, 0, xr.attnChunks(0, 0, -1), -1, m.freq(li), false);
                            x.with();
                            x.indexedAt(mo.w1, n, s.normed, ids, off, s.gate);
                        },
                        .merge => xr.attendMerge(xr.attnChunks(0, 0, -1), l.attn.sink, s.o, m.freq(li), false),
                        .merge_w1 => {
                            xr.attendMerge(xr.attnChunks(0, 0, -1), l.attn.sink, s.o, m.freq(li), false);
                            x.with();
                            x.indexedAt(mo.w1, n, s.normed, ids, off, s.gate);
                        },
                        .router => xr.gemv(true, mo.router, s.normed, 0, c.hidden, s.router, 0, n / 6, c.experts, c.hidden, c.experts),
                        .router_w1 => {
                            xr.gemv(true, mo.router, s.normed, 0, c.hidden, s.router, 0, n / 6, c.experts, c.hidden, c.experts);
                            x.with();
                            x.indexedAt(mo.w1, n, s.normed, ids, off, s.gate);
                        },
                        .wqb_rows => xr.linear(qb, s.qr, 0, s.q, 0, n / 6),
                        .wqb_w1 => {
                            xr.linear(qb, s.qr, 0, s.q, 0, n / 6);
                            x.with();
                            x.indexedAt(mo.w1, n, s.normed, ids, off, s.gate);
                        },
                        .w1_wqb => {
                            x.indexedAt(mo.w1, n, s.normed, ids, off, s.gate);
                            x.with();
                            xr.linear(qb, s.qr, 0, s.q, 0, n / 6);
                        },
                        .woa_rows => xr.woA(l.attn.wo_a, n / 6),
                        .woa_w1 => {
                            xr.woA(l.attn.wo_a, n / 6);
                            x.with();
                            x.indexedAt(mo.w1, n, s.normed, ids, off, s.gate);
                        },
                        .w13 => {
                            x.indexedAt(mo.w1, n, s.normed, ids, off, s.gate);
                            x.with();
                            x.indexedAt(mo.w3, n, s.normed, ids, off, s.up);
                        },
                        .b_w13 => {
                            xr.boundary(l.hc_attn, s.pre[0], s.pre[1], l.attn_norm);
                            x.with();
                            x.indexedAt(mo.w1, n, s.normed, ids, off, s.gate);
                            x.with();
                            x.indexedAt(mo.w3, n, s.normed, ids, off, s.up);
                        },
                        .sh_w1 => x.linear(dl.moe.shared.w1, s.normed, 0, s.sh_gate, 0, n),
                        // a prompt chunk's attention for n rows over their window and 512 picks
                        .u_attend => xu.attendTensor(s.q, cache.windows[li], cache.sources[0].latents, s.picks, st.picks, l.attn.sink, s.o, m.freq(li)),
                        .router_cols => ffn.router(xr, mo.router, n / 6, c.experts),
                        .router_row => xr.gemvRows(mo.router, s.normed, c.hidden, s.router, n / 6, c.experts, c.hidden),
                        .glu => ffn.glu(x, n, true),
                        .sh_glu => ffn.gluTo(xr, n / 6, false, s.route_weight, s.sh_gate, s.sh_up, s.sh_act),
                        .route => ffn.route(xr, mo, c.topk, c.experts),
                        .emix => { // mode 1: a threadgroup a row and slice at any row count
                            fwd.pending_expand = true;
                            fwd.pending_topk = c.topk;
                            const was = fwd.mix_rows;
                            if (case.mode == 1) fwd.mix_rows = std.math.maxInt(usize);
                            const stepped = fwd.step_boundary;
                            if (case.mode == 2) fwd.step_boundary = false; // mode 2: the control's two stages
                            xr.boundary(l.hc_attn, s.pre[0], s.pre[1], l.attn_norm);
                            if (case.stride == 1) xr.settle(); // stride 1: with the mixes behind their own barriers (64: left for later)
                            fwd.mix_rows = was;
                            fwd.step_boundary = stepped;
                        },
                        .rms => xr.rms(s.qr, 0, l.attn.q_norm, s.qr, 0, n / 6, c.q_rank),
                        .kvfin => xr.kvFinish(s.kv, l.attn.kv_norm, m.freq(li), cache.windows[li]),
                        .split_picks => xr.attendSplit(s.q, cache.windows[li], cache.sources[0].latents, s.picks, st.picks, xr.attnChunks(st.picks, case.stride, -1), -1, m.freq(li), false),
                        .merge_picks => xr.attendMerge(xr.attnChunks(st.picks, case.stride, -1), l.attn.sink, s.o, m.freq(li), false),
                        .pair => xr.linearPair(dl.attn.wq_a, dl.attn.wkv, s.normed, 0, s.qr, s.kv, n / 6),
                        .sh13 => {
                            xr.linear(dl.moe.shared.w1, s.normed, 0, s.sh_gate, 0, n / 6);
                            x.with();
                            xr.linear(dl.moe.shared.w3, s.normed, 0, s.sh_up, 0, n / 6);
                        },
                        .sh_w2 => xr.linear(dl.moe.shared.w2, s.sh_act, 0, s.shared, 0, n / 6),
                        .w2_sh => {
                            x.indexedAt(mo.w2, n, s.act, ids, off, s.experts);
                            x.with();
                            xr.linear(dl.moe.shared.w2, s.sh_act, 0, s.shared, 0, n / 6);
                        },
                        .embed_none => {},
                        .wo_b => x.linear(dl.attn.wo_b, s.oa, 0, s.branch, 0, n),
                    }
                }
                e.end();
                cb.commit();
                cb.wait();
                if (cb.status() != .completed) return error.DeepseekGpuFailed;
                best = @min(best, cb.gpuSeconds() * 1e6 / @as(f64, @floatFromInt(reps)));
            }
            std.log.info("deepseek_v41 latency: {s} x{d} per {d} layer {d}{s}{s}: {d:.1} us", .{ @tagName(case.op), n, case.per, case.layer, if (case.cold) " cold" else " warm", if (!rowp.coded) " plain" else "", best });
            if (case.op == .tile_glu or case.op == .tile_w2) {
                const one = m.weights.layers[case.layer].moe.w1.one;
                const macs = @as(f64, @floatFromInt(n * case.per * one.n * one.k)) * @as(f64, if (case.op == .tile_glu) 2 else 1);
                std.log.info("deepseek_v41 latency:   {d} slots in tiles of {d} rows: {d:.1}e12 multiply-accumulates a second", .{ n * case.per, am.tileRows(@intCast(n * case.per), c.experts, case.op == .tile_glu), macs / best / 1e6 });
            }
            if (case.op == .u_attend) {
                var h: u64 = 0xcbf29ce484222325;
                for (s.o.slice(u16, n * c.heads * c.head_dim)) |v| h = (h ^ v) *% 0x100000001b3;
                std.log.info("deepseek_v41 latency: u_attend x{d}: its outputs' hash {x}", .{ n, h });
            }
        }
    }

    pub fn backend(self: *Metal) be.Backend {
        return .{ .ptr = self, .vtable = &.{ .prefill = prefillFn, .prefill_step = prefillStepFn, .prefill_many = prefillManyFn, .many_rows = many_rows, .first = firstFn, .first_masked = firstMaskedFn, .queue = queueFn, .read = readFn, .verify = verifyFn, .keep = keepFn, .draft = draftFn, .held = heldFn, .probabilities = probabilitiesFn, .release = releaseFn, .reports_fill = true } };
    }

    fn cast(ptr: *anyopaque) *Metal {
        return @ptrCast(@alignCast(ptr));
    }

    fn cacheOf(self: *Metal, stream: *lanes.Stream) !*st.Cache {
        return self.caches.get(stream) orelse error.UnknownDeepseekStream;
    }

    /// The whole prompt pass: the chunks `prefillStepFn` takes one a call, run back to back.
    fn prefillFn(ptr: *anyopaque, stream: *lanes.Stream) !void {
        while (!try cast(ptr).chunk(stream)) {}
    }

    /// Several short prompts in one pass (each as it would go alone: whole, on the tensor units); false: each alone.
    fn prefillManyFn(ptr: *anyopaque, ss: []const *lanes.Stream) !bool {
        const self = cast(ptr);
        if (!batch_prompts or ss.len < 2 or ss.len > max_streams) return false;
        for (ss) |s| {
            const n = s.prompt().len;
            const saved_at: usize = if (s.reuse.saved) |saved| @as(*const snapshot.Snap, @ptrCast(@alignCast(saved))).at else 0;
            if (n < fwd.nax_rows or n > many_rows or n > self.scratch.rows or s.images.len > 0 or saved_at >= 32 or self.caches.contains(s)) return false;
            for (s.reuse.marks) |m| if (m < n) return false; // a state to keep inside the prompt: it goes alone, in chunks
        }
        const t0 = now();
        defer self.stat.chunk_ms += now() - t0;
        var begun: usize = 0;
        errdefer for (ss[0..begun]) |s| releaseFn(self, s);
        for (ss) |s| {
            _ = self.beginWith(s, false) catch |e| {
                for (ss[0..begun]) |b| releaseFn(self, b);
                begun = 0;
                if (e == error.LaneMemory) return false;
                return e;
            };
            begun += 1;
        }
        var segs: [max_streams]fwd.Seg = undefined;
        var lo: usize = 0;
        while (lo < ss.len) {
            var hi = lo;
            var r0: usize = 0;
            while (hi < ss.len and r0 + ss[hi].prompt().len <= self.scratch.rows) : (hi += 1) {
                segs[hi - lo] = .{ .cache = try self.cacheOf(ss[hi]), .tokens = ss[hi].prompt(), .r0 = r0 };
                r0 += ss[hi].prompt().len;
            }
            try fwd.manyPrompts(self.model, &self.scratch, segs[0 .. hi - lo]);
            lo = hi;
        }
        for (ss) |s| {
            s.fill_at.store(@intCast(s.prompt().len), .monotonic);
            self.endFill(s);
        }
        return true;
    }

    /// One chunk of the prompt pass, the other streams' rounds running between calls; true once the prompt is in.
    fn prefillStepFn(ptr: *anyopaque, stream: *lanes.Stream, _: u32) !bool {
        if (stream.isCancelled()) return error.Cancelled;
        return cast(ptr).chunk(stream);
    }

    /// The next chunk of the stream's prompt, its caches made (and a kept prefix restored) before the first.
    fn chunk(self: *Metal, stream: *lanes.Stream) !bool {
        errdefer releaseFn(self, stream);
        const t0 = now();
        defer self.stat.chunk_ms += now() - t0;
        const ids = stream.prompt();
        const fill = self.fills.getPtr(stream) orelse try self.begin(stream);
        // a lone stream takes the widest chunk; beside other streams (they decode between chunks) the shared one.
        // When single-stream text prefill uses the encoder+tail split, `runEncoder` can take up to `enc_chunk_rows`
        // (7936) tokens via Scratch's 8 MiB `prefill_win`, doubling expert tile fill from 62 -> 124 rows/expert!
        const vis: ?*const fwd.Vis = if (fill.vis) |*v| v else null;
        const max_one: usize = @min(self.scratch.rows, @as(usize, st.max_rows));
        const can_big_enc = self.caches.count() == 1 and fwd.tail_decoder and vis == null and
            max_one >= st.tailRows(st.dec_first) and (fill.dec_at != fill.at or ids.len - fill.dec_at > fwd.tail_min);
        const enc_one: usize = if (can_big_enc) @min(self.scratch.rows, enc_chunk_rows) else max_one;
        const step = if (self.caches.count() == 1) enc_one else @min(max_one, self.options.shared_chunk);
        const end = cut(stream, fill.at, step, step > self.options.shared_chunk);
        const after = cut(stream, end, step, step > self.options.shared_chunk);
        const next: ?fwd.Next = if (after > end) .{ .tokens = ids[end..after], .vis = vis } else null;
        const cache = try self.cacheOf(stream);
        const head: fwd.Head = if (end == ids.len) .last else .none;
        // the decoder's windows are read where the pass ends and where it keeps a state: only there do layers 20 on run,
        // over a tail of the rows since they last did (`fwd.runTail`); a short span gains nothing and goes whole
        const kept = stream.reuse.hook != null and std.mem.indexOfScalar(u32, stream.reuse.marks, @intCast(end)) != null;
        const whole = end == ids.len or kept;
        const tail = fwd.tail_decoder and vis == null and max_one >= st.tailRows(st.dec_first) and
            (fill.dec_at != fill.at or !whole or end - fill.dec_at > fwd.tail_min);
        if (tail) {
            if (fill.carry == null) fill.carry = try self.takeCarry();
            try fwd.runEncoder(self.model, &self.scratch, cache, ids[fill.at..end], next, fill.carry.?);
            const t1 = now();
            var rows: usize = 0;
            if (whole) {
                rows = @min(end - fill.dec_at, st.tailRows(st.dec_first));
                try fwd.runTail(self.model, &self.scratch, cache, ids[end - rows .. end], fill.carry.?, head);
                fill.dec_at = end;
            }
            if (log_passes) std.log.info("deepseek_v41 pass: rows {d} to {d} of {d} through the encoder in {d:.0} ms (host={d:.0} gpu={d:.0} ahead={d:.0}), a tail of {d} rows in {d:.0} ms{s}", .{ fill.at, end, ids.len, t1 - t0, fwd.last_pass_ms[0], fwd.last_pass_ms[1], fwd.last_pass_ms[2], rows, now() - t1, if (kept) " (a state kept here)" else "" });
        } else {
            try fwd.runChunk(self.model, &self.scratch, cache, ids[fill.at..end], head, vis, next);
            fill.dec_at = end;
            if (log_passes) std.log.info("deepseek_v41 pass: rows {d} to {d} of {d} through every layer in {d:.0} ms{s}", .{ fill.at, end, ids.len, now() - t0, if (kept) " (a state kept here)" else "" });
        }
        fill.at = end;
        stream.fill_at.store(@intCast(end), .monotonic);
        if (stream.reuse.hook) |hk| if (std.mem.indexOfScalar(u32, stream.reuse.marks, @intCast(end)) != null)
            hk.at(hk.ptr, stream, @intCast(end));
        if (end < ids.len) return false;
        self.endFill(stream);
        return true;
    }

    /// Where a chunk from `at` ends: `step` rows on, at a chunk boundary (`wide`: the last it reaches) or a save mark.
    fn cut(stream: *lanes.Stream, at: usize, step: usize, wide: bool) usize {
        const ids = stream.prompt();
        var end: usize = @min(ids.len, at + step);
        var reached: ?usize = null;
        for (stream.chunks) |boundary| if (boundary > at) {
            if (boundary > end) break;
            reached = boundary;
            if (!wide) break;
        };
        if (reached) |r| if (!wide or end < ids.len) {
            end = r;
        };
        for (stream.reuse.marks) |m| if (m > at) {
            end = @min(end, m);
            break;
        };
        return end;
    }

    /// A prompt pass starts: the stream's caches, a kept prefix of its prompt restored, its images through the tower.
    fn begin(self: *Metal, stream: *lanes.Stream) !*Fill {
        return self.beginWith(stream, true);
    }

    fn beginWith(self: *Metal, stream: *lanes.Stream, allow_restore: bool) !*Fill {
        const ids = stream.prompt();
        if (ids.len == 0 or ids.len + stream.max_new > self.options.capacity or self.caches.contains(stream)) return error.InvalidDeepseekPrompt;
        const rows = @min(self.options.capacity, ids.len + stream.max_new + wide_window);
        var held: usize = 0;
        var them = self.caches.valueIterator();
        while (them.next()) |other| held += other.*.capacity;
        if (held + rows > self.options.capacity) return error.LaneMemory; // the streams share --context: it waits for room
        const cache = try self.gpa.create(st.Cache);
        errdefer self.gpa.destroy(cache);
        cache.* = try self.initCache(rows);
        errdefer cache.deinit();
        try self.caches.put(self.gpa, stream, cache);
        errdefer _ = self.caches.remove(stream);
        var at: usize = 0;
        stream.cached = 0;
        if (allow_restore) {
            if (stream.reuse.saved) |saved| { // a kept state of this prompt's prefix: the pass starts there
                const snap: *snapshot.Snap = @ptrCast(@alignCast(saved));
                if (snap.at < ids.len) if (snapshot.restore(cache, snap)) |_| {
                    at = snap.at;
                } else |_| {};
                stream.cached = @intCast(at);
                stream.reuse_failed = at == 0;
            }
        }
        const vis: ?fwd.Vis = if (stream.images.len > 0) try self.images(stream, ids.len) else null;
        const got = self.fills.getOrPut(self.gpa, stream) catch |e| {
            if (vis) |v| self.freeVis(v);
            return e;
        };
        got.value_ptr.* = .{ .at = at, .vis = vis, .dec_at = at };
        return got.value_ptr;
    }

    /// A prompt pass's ring of kept layer inputs: the spare one when it is free, else a new one.
    fn takeCarry(self: *Metal) !*st.Carry {
        if (self.spare_carry) |k| {
            self.spare_carry = null;
            return k;
        }
        const k = try self.gpa.create(st.Carry);
        errdefer self.gpa.destroy(k);
        k.* = try st.Carry.init(self.gpa, self.model.device);
        return k;
    }

    fn giveCarry(self: *Metal, k: *st.Carry) void {
        if (self.spare_carry == null) {
            self.spare_carry = k;
            return;
        }
        k.deinit();
        self.gpa.destroy(k);
    }

    /// The stream's prompt pass is over: its images' rows are freed.
    fn endFill(self: *Metal, stream: *lanes.Stream) void {
        const entry = self.fills.fetchRemove(stream) orelse return;
        if (entry.value.vis) |v| self.freeVis(v);
        if (entry.value.carry) |k| self.giveCarry(k);
    }

    fn freeVis(self: *Metal, v: fwd.Vis) void {
        v.rows.deinit();
        self.gpa.free(v.codes);
    }

    /// The stream's images through the tower: their aligner rows and each prompt position's code (-1 for text).
    fn images(self: *Metal, stream: *lanes.Stream, prompt_len: usize) !fwd.Vis {
        const v = &(self.model.vision orelse return error.DeepseekCheckpointHasNoVisionTower);
        var total: usize = 0;
        for (stream.images) |img| {
            const g = vision.tokenGrid(img.gh, img.gw);
            if (img.tokens != vision.spanTokens(img.gh, img.gw) or img.at + img.tokens > prompt_len) return error.DeepseekImageOutOfStep;
            total += @as(usize, g[0]) * g[1];
        }
        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        const rows = try self.model.device.buffer(total * c.hidden * 2, opts);
        errdefer rows.deinit();
        const codes = try self.gpa.alloc(i32, prompt_len);
        errdefer self.gpa.free(codes);
        @memset(codes, -1);
        var row: usize = 0;
        for (stream.images) |img| {
            const g = vision.tokenGrid(img.gh, img.gw);
            const pixels = try self.model.device.buffer(img.pixels.len * 2, opts);
            defer pixels.deinit();
            for (pixels.slice(u16, img.pixels.len), img.pixels) |*d, x| d.* = image.bf16(x);
            const out = try self.model.device.buffer(@as(usize, g[0]) * g[1] * c.hidden * 2, opts);
            defer out.deinit();
            try vision.run(self.model, v, pixels, img.gh, img.gw, out);
            @memcpy((rows.contents() + row * c.hidden * 2)[0 .. @as(usize, g[0]) * g[1] * c.hidden * 2], out.contents()[0 .. @as(usize, g[0]) * g[1] * c.hidden * 2]);
            var p: usize = img.at;
            codes[p] = -2;
            p += 1;
            for (0..g[0]) |y| {
                for (0..g[1]) |x| {
                    codes[p] = @intCast(row + y * g[1] + x);
                    p += 1;
                }
                codes[p] = -4;
                p += 1;
            }
            codes[p] = -3;
            row += @as(usize, g[0]) * g[1];
        }
        return .{ .codes = codes, .rows = rows };
    }

    fn firstFn(ptr: *anyopaque, stream: *lanes.Stream, position: u64) !u64 {
        const self = cast(ptr);
        const cache = try self.cacheOf(stream);
        if (position != cache.len) return error.InvalidDeepseekPosition;
        const tok = try pick(self.gpa, cache.logits.slice(u16, c.vocab), stream.sampling, position, &.{});
        if (tok == dsml_token_id) cache.in_dsml = true;
        return tok;
    }

    fn firstMaskedFn(ptr: *anyopaque, stream: *lanes.Stream, position: u64, mask: []const u32) !u64 {
        const self = cast(ptr);
        const cache = try self.cacheOf(stream);
        if (position != cache.len) return error.InvalidDeepseekPosition;
        const tok = try pick(self.gpa, cache.logits.slice(u16, c.vocab), stream.sampling, position, mask);
        if (tok == dsml_token_id) cache.in_dsml = true;
        return tok;
    }

    fn queueFn(ptr: *anyopaque, stream: *lanes.Stream, feed: be.Feed, position: u64) !u64 {
        const self = cast(ptr);
        const cache = try self.cacheOf(stream);
        if (position != cache.len + 1) return error.InvalidDeepseekPosition;
        const token: u32 = switch (feed) {
            .value => |v| v,
            .handle => |h| @intCast(h),
        };
        try fwd.run(self.model, &self.scratch, cache, &.{token}, .last, null);
        return try pick(self.gpa, cache.logits.slice(u16, c.vocab), stream.sampling, position, &.{});
    }

    fn readFn(_: *anyopaque, handle: u64) !u32 {
        if (handle >= c.vocab) return error.InvalidDeepseekToken;
        return @intCast(handle);
    }

    /// The stream's held drafts as tokens (structured output masks them before a window takes them).
    fn heldFn(ptr: *anyopaque, stream: *lanes.Stream, out: []u32) !void {
        const self = cast(ptr);
        const cache = try self.cacheOf(stream);
        if (out.len > cache.held_n) return error.DeepseekWindowOutOfStep;
        @memcpy(out, cache.held[0..out.len]);
    }

    /// Each held draft's chance of landing with every draft before it: the head's probabilities, calibrated.
    fn probabilitiesFn(ptr: *anyopaque, stream: *lanes.Stream, out: []f64) !bool {
        const self = cast(ptr);
        if (conf_mode == 0) return false;
        const cache = try self.cacheOf(stream);
        if (out.len > cache.held_n) return false;
        var chance: f64 = 1;
        for (out, cache.held_p[0..out.len], 0..) |*o, p, j| {
            chance *= if (j >= cache.drafted) 0.0 else if (conf_mode == 2) 1.0 else landing(p);
            o.* = chance;
        }
        return true;
    }

    fn verifyFn(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) !void {
        const self = cast(ptr);
        if (windows.len != out.len or windows.len == 0 or windows.len > max_streams) return error.InvalidDeepseekWindows;
        const mask_words = (c.vocab + 31) / 32;
        var ids: [max_streams][wide_window]u32 = undefined;
        var segs: [max_streams]fwd.Seg = undefined;
        var r0: usize = 0;
        for (windows, out, ids[0..windows.len], segs[0..windows.len]) |w, o, *row_ids, *g| {
            const rows = w.rows();
            if (rows > self.widest() or w.parents != null or w.early) return error.UnsupportedDeepseekWindow;
            const cache = try self.cacheOf(w.stream);
            if (w.held > cache.held_n) return error.DeepseekWindowOutOfStep;
            for (w.positions, 0..) |p, r| if (p != cache.len + r + 1) return error.InvalidDeepseekPosition;
            if (w.masks.len != 0 and w.masks.len != rows * mask_words) return error.InvalidDeepseekMasks;
            if (o.sampled.len != rows or o.drafts.len != rows - 1) return error.InvalidDeepseekOutputs;
            row_ids[0] = w.pending;
            @memcpy(row_ids[1..][0..w.held], cache.held[0..w.held]);
            @memcpy(row_ids[1 + w.held ..][0..w.tokens.len], w.tokens);
            // the window's drafts that are the head's chain (held, or read back to the host): their probabilities
            var chain: usize = 0;
            while (chain < rows - 1 and chain < c.draft_rows and row_ids[1 + chain] == cache.held[chain]) chain += 1;
            cache.win_n = chain;
            @memcpy(cache.win_p[0..chain], cache.held_p[0..chain]);
            g.* = .{ .cache = cache, .tokens = row_ids[0..rows], .r0 = r0 };
            r0 += rows;
        }
        const t0 = now();
        if (self.stat.profile) {
            fwd.profile = &self.stat.sections;
            fwd.route_stats = &self.stat.route;
        }
        defer fwd.profile = null;
        defer fwd.route_stats = null;
        try fwd.many(self.model, &self.scratch, segs[0..windows.len], .all);
        fwd.profile = null;
        const t1 = now();
        defer {
            self.stat.rounds += 1;
            self.stat.rows += r0;
            self.stat.streams += windows.len;
            self.stat.fwd_ms += t1 - t0;
            self.stat.pick_ms += now() - t1;
            self.stat.flush();
        }
        for (windows, out, segs[0..windows.len]) |w, o, g| {
            const rows = g.tokens.len;
            const logits = self.scratch.logits.slice(u16, (g.r0 + rows) * c.vocab)[g.r0 * c.vocab ..];
            const greedy = if (w.stream.sampling) |x| x.temperature <= 0 else true;
            const found = self.scratch.argmax.slice(u32, g.r0 + rows)[g.r0..];
            const hist = g.cache.emitted.items;
            const win_start = g.cache.len - rows;
            var prefix_ok = true;
            var stream_dsml = g.cache.in_dsml;
            const allow_relax = relax_tgap > 0.0 and (!relax_solo_only or windows.len == 1);
            for (o.sampled, w.positions, 0..) |*t, p, r| {
                if (g.tokens[r] == dsml_token_id) stream_dsml = true;
                const mask = if (w.masks.len > 0) w.masks[r * mask_words ..][0..mask_words] else &.{};
                // greedy and unmasked: the forward's own pick (the same token: the greatest logit, the lowest index on ties)
                var chosen: u32 = if (fwd.gpu_pick and greedy and mask.len == 0 and found[r] < c.vocab) found[r] else try pick(self.gpa, logits[r * c.vocab ..][0..c.vocab], w.stream.sampling, p, mask);
                if (chosen == dsml_token_id) stream_dsml = true;
                if (allow_relax and !(fwd.dsml_exact and stream_dsml) and prefix_ok and greedy and mask.len == 0 and r + 1 < rows) {
                    const draft_tok = g.tokens[r + 1];
                    const is_special = draft_tok <= 1 or draft_tok >= special_hi_min or chosen <= 1 or chosen >= special_hi_min;
                    if (!is_special and chosen != draft_tok and draft_tok < c.vocab and chosen < c.vocab) {
                        const row_l = logits[r * c.vocab ..][0..c.vocab];
                        const max_l: f32 = @bitCast(@as(u32, row_l[chosen]) << 16);
                        const dft_l: f32 = @bitCast(@as(u32, row_l[draft_tok]) << 16);
                        if (std.math.isFinite(max_l) and std.math.isFinite(dft_l) and max_l - dft_l <= relax_tgap) {
                            const hlen = @min(hist.len, win_start + r + 1);
                            if (!wouldRepeat(hist[0..hlen], draft_tok, relax_norep)) {
                                chosen = draft_tok;
                            }
                        }
                    }
                    if (chosen != draft_tok) prefix_ok = false;
                }
                if (chosen == dsml_token_id) stream_dsml = true;
                t.* = chosen;
            }
            if (stream_dsml) g.cache.in_dsml = true;
            @memcpy(o.drafts, g.tokens[1..rows]);
            g.cache.held_n = 0;
        }
    }

    /// True if appending `tok` to `hist` repeats a trigram within the last `norep` tokens or a bigram within the last 32.
    fn wouldRepeat(hist: []const u32, tok: u32, norep: usize) bool {
        if (norep == 0 or hist.len < 2) return false;
        const p1 = hist[hist.len - 1];
        const p2 = hist[hist.len - 2];
        const lo2 = if (hist.len > 32) hist.len - 32 else 0;
        var i = lo2;
        while (i + 1 < hist.len) : (i += 1) {
            if (hist[i] == p1 and hist[i + 1] == tok) return true;
        }
        if (hist.len >= 3) {
            const lo3 = if (hist.len > norep) hist.len - norep else 0;
            var j = lo3;
            while (j + 2 < hist.len) : (j += 1) {
                if (hist[j] == p2 and hist[j + 1] == p1 and hist[j + 2] == tok) return true;
            }
        }
        return false;
    }

    /// A window's kept rows are a prefix of it: the cache goes back to them (everything it holds is by position).
    fn keepFn(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) !void {
        const self = cast(ptr);
        const t0 = now();
        defer self.stat.keep_ms += now() - t0;
        for (windows, paths) |w, path| {
            for (path, 0..) |r, k| if (r != k) return error.UnsupportedDeepseekTree;
            const cache = try self.cacheOf(w.stream);
            if (path.len == 0 or path.len > cache.last_rows) return error.DeepseekKeepOutOfStep;
            cache.len = cache.last_start + path.len;
            observe(cache, path.len);
            self.syncDflyState(cache, path.len);
            const row = self.scratch.logits.contents() + (cache.last_r0 + path.len - 1) * c.vocab * 2;
            @memcpy(cache.logits.contents()[0 .. c.vocab * 2], row[0 .. c.vocab * 2]);
        }
    }

    /// The head drafts from each stream's last kept row with its pending token, the streams in one batch; `depth` of
    /// a stream's five are held.
    fn draftFn(ptr: *anyopaque, requests: []const be.DraftRequest) !void {
        const self = cast(ptr);
        const dfly = self.hasDfly2();
        var reqs: [max_streams]fwd.DraftSeg = undefined;
        var depths: [max_streams]usize = undefined;
        var n: usize = 0;
        // a lone stream whose last window kept > long_after drafts (or multi-stream batch with >= multi_long% hitting it) gets 7 draft rows
        var each: usize = if (dfly) c.dfly_drafts else c.draft_block;
        var long_hits: usize = 0;
        var long_obs: usize = 0;
        for (requests) |r| {
            if (r.early or r.lanes != null or r.ranks) return error.UnsupportedDeepseekDraft;
            const cache = try self.cacheOf(r.stream);
            cache.held_n = 0;
            if (r.rows) |kept| { // a shared round drafts before its keep: the cache goes back to the kept rows first
                if (r.start != cache.last_start or kept.len == 0 or kept.len > cache.last_rows) return error.DeepseekDraftOutOfStep;
                for (kept, 0..) |row, k| if (row != k) return error.UnsupportedDeepseekTree;
                cache.len = cache.last_start + kept.len;
                observe(cache, kept.len);
                self.syncDflyState(cache, kept.len);
                long_obs += 1;
                if (kept.len > long_after) long_hits += 1;
            }
            if (r.depth == 0) continue;
            if (self.drafts == null) return error.DeepseekCheckpointHasNoDraftHead;
            const token: u32 = if (r.first) |f| switch (f) {
                .value => |v| v,
                .handle => |h| @intCast(h),
            } else if (r.follow.len > 0) r.follow[r.follow.len - 1] else return error.DeepseekDraftOutOfStep;
            if (r.position != cache.len + 1) return error.DeepseekDraftOutOfStep;
            if (n == max_streams) return error.UnsupportedDeepseekDraft;
            reqs[n] = .{ .cache = cache, .token = token, .at = cache.len - 1, .out = &cache.held, .probs = &cache.held_p };
            depths[n] = @min(r.depth, @as(usize, if (dfly) c.dfly_drafts else c.draft_rows));
            n += 1;
        }
        if (n == 0) return;
        if (!dfly and long_drafts and conf_mode != 0) {
            if (requests.len == 1) {
                if (long_hits > 0) each = c.draft_rows;
            } else if (multi_long > 0 and requests.len <= multi_long_max and long_obs > 0 and long_hits * 100 >= long_obs * multi_long) {
                each = c.draft_rows;
            }
        }
        const t0 = now();
        defer self.stat.draft_ms += now() - t0;
        try fwd.draftMany(self.model, &self.drafts.?, reqs[0..n], each);
        for (reqs[0..n], depths[0..n]) |r, d| {
            // a hold past the pass's rows repeats its last draft, without a chance (no window takes it)
            for (r.cache.held[each..]) |*t| t.* = r.cache.held[each - 1];
            for (r.cache.held_p[each..]) |*p| p.* = 0;
            r.cache.drafted = each;
            r.cache.held_n = d;
        }
    }

    fn releaseFn(ptr: *anyopaque, stream: *lanes.Stream) void {
        const self = cast(ptr);
        self.endFill(stream);
        if (self.caches.fetchRemove(stream)) |entry| {
            if (self.scratch.prepared) |p| if (p.cache == entry.value) { // a chunk gathered ahead for this stream
                self.scratch.prepared = null;
            };
            entry.value.deinit();
            self.gpa.destroy(entry.value);
        }
    }
};

/// A draft's chance of landing by the head's probability for it, in bins (the head is surer than it is right, alike
/// at every level): measured over code, prose, JSON and agent prompts (RESULTS.md), then kept current by the windows'
/// own outcomes.
const landing_edges = [_]f32{ 0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995, 0.998, 0.999, 0.9995, 0.9999 };
const landing_start = [landing_edges.len]f64{ 0.031, 0.097, 0.155, 0.235, 0.317, 0.442, 0.464, 0.528, 0.593, 0.681, 0.698, 0.779, 0.812, 0.869, 0.921, 0.951, 0.959, 0.977, 0.986, 0.997, 0.999 };
/// What the measured rates weigh against new outcomes, and the count at which a bin's history halves.
const landing_weight = 128.0;
const landing_most = 4096.0;
var landing_n: [landing_edges.len]f64 = @splat(landing_weight);
var landing_hits: [landing_edges.len]f64 = blk: {
    var out: [landing_edges.len]f64 = undefined;
    for (&out, landing_start) |*o, r| o.* = r * landing_weight;
    break :blk out;
};

fn landingBin(p: f32) usize {
    var b: usize = 0;
    for (landing_edges[1..], 1..) |edge, i| {
        if (p >= edge) b = i;
    }
    return b;
}

fn landing(p: f32) f64 {
    const b = landingBin(p);
    return landing_hits[b] / landing_n[b];
}

fn learn(p: f32, hit: bool) void {
    const b = landingBin(p);
    landing_n[b] += 1;
    landing_hits[b] += @floatFromInt(@intFromBool(hit));
    if (landing_n[b] > landing_most) {
        landing_n[b] /= 2;
        landing_hits[b] /= 2;
    }
}

extern "c" fn fflush(stream: ?*std.c.FILE) c_int;

/// A window's outcome, `kept` of its rows: each tried draft's landing (to the first miss) moves its bin's rate; with
/// TF_DS_PLOG each draft's level, head probability and outcome go to the file, a line each.
fn observe(cache: *st.Cache, kept: usize) void {
    const n = cache.win_n;
    cache.win_n = 0;
    for (cache.win_p[0..n], 0..) |p, j| {
        if (j + 1 > kept) break;
        learn(p, j + 1 < kept);
    }
    const file = plog orelse return;
    var line: [64]u8 = undefined;
    for (cache.win_p[0..n], 0..) |p, j| { // 1 landed, 0 the first miss, -1 past it (unknown)
        const hit: i32 = if (j + 1 < kept) 1 else if (j + 1 == kept) 0 else -1;
        const text = std.fmt.bufPrint(&line, "{d} {d:.6} {d} {d}\n", .{ j, p, hit, n }) catch break;
        _ = std.c.fwrite(text.ptr, 1, text.len, file);
    }
    _ = fflush(file);
}

/// The prompt cache's view of the streams: kept states copied at chunk ends, restored by the prompt pass.
pub const Snaps = struct {
    fn metal(ptr: *anyopaque) *Metal {
        return @ptrCast(@alignCast(ptr));
    }
    pub fn bytes(ptr: *anyopaque, at: u32) u64 {
        const m = metal(ptr);
        return snapshot.bytes(at, m.drafts != null and !m.hasDfly2(), m.loopDepth() - 1);
    }
    pub fn save(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!*anyopaque {
        const self = metal(ptr);
        const cache = try self.cacheOf(@ptrCast(@alignCast(owner orelse return error.NoStream)));
        return @ptrCast(try snapshot.save(self.gpa, cache, at));
    }
    pub fn restore(_: *anyopaque, _: ?*anyopaque, _: *anyopaque) anyerror!void {
        return error.RestoredInPrefill; // the prompt pass restores, before its first chunk
    }
    pub fn drop(ptr: *anyopaque, saved: *anyopaque) void {
        snapshot.drop(metal(ptr).gpa, @ptrCast(@alignCast(saved)));
    }
};

/// `draw`, its greedy unmasked case vectorized (the same token: the first of the largest logits).
fn pick(gpa: std.mem.Allocator, logits: []const u16, settings: ?lanes.Sampling, position: u64, mask: []const u32) !u32 {
    const greedy = if (settings) |x| x.temperature <= 0 else true;
    if (!greedy or mask.len != 0) return draw(gpa, logits, settings, position, mask);
    const W = 32;
    const V = @Vector(W, f32);
    const U = @Vector(W, u32);
    var best: f32 = -std.math.inf(f32);
    var bad: @Vector(W, bool) = @splat(false);
    var i: usize = 0;
    while (i + W <= logits.len) : (i += W) {
        const words: @Vector(W, u16) = logits[i..][0..W].*;
        const bits: U = @as(U, words) << @splat(16);
        bad = bad | ((bits & @as(U, @splat(0x7f800000))) == @as(U, @splat(0x7f800000)));
        best = @max(best, @reduce(.Max, @as(V, @bitCast(bits))));
    }
    if (@reduce(.Or, bad)) return error.NonfiniteLfmLogits;
    for (logits[i..]) |word| {
        const x: f32 = @bitCast(@as(u32, word) << 16);
        if (!std.math.isFinite(x)) return error.NonfiniteLfmLogits;
        best = @max(best, x);
    }
    i = 0;
    while (i + W <= logits.len) : (i += W) {
        const words: @Vector(W, u16) = logits[i..][0..W].*;
        const vals: V = @bitCast(@as(U, words) << @splat(16));
        const hit = vals == @as(V, @splat(best));
        if (@reduce(.Or, hit)) return @intCast(i + std.simd.firstTrue(hit).?);
    }
    for (logits[i..], i..) |word, id| if (@as(f32, @bitCast(@as(u32, word) << 16)) == best) return @intCast(id);
    return error.NoAllowedLfmToken;
}

fn now() f64 {
    var t: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &t);
    return @as(f64, @floatFromInt(t.sec)) * 1e3 + @as(f64, @floatFromInt(t.nsec)) / 1e6;
}
