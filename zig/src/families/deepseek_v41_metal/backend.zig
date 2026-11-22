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

/// `chunk`: a lone stream's prompt rows a call (the scratch); `shared_chunk`: its rows a call beside other streams.
pub const Options = struct { capacity: usize, chunk: usize = 1024, shared_chunk: usize = 1024 };

/// The widest window: the pending row and the head's five drafts.
pub const window_rows = 1 + c.draft_block;
/// Streams a shared forward takes at most.
pub const max_streams = 32;
/// Shared forwards timed at load: streams and their total rows, split evenly over the streams.
/// Prompts of at most this many tokens go several in one pass when they arrive together (TF_DS_NO_BATCH_PROMPTS: off).
const many_rows = 1024;
var batch_prompts = true;
const shared_runs = [_][2]usize{ .{ 4, 8 }, .{ 4, 12 }, .{ 4, 16 }, .{ 4, 24 }, .{ 8, 32 }, .{ 8, 48 }, .{ 16, 64 }, .{ 16, 96 }, .{ 32, 128 }, .{ 32, 192 } };

pub const Metal = struct {
    gpa: std.mem.Allocator,
    model: *Model,
    options: Options,
    scratch: st.Scratch,
    /// The draft head's own scratch (a draft round runs between a window and the next).
    drafts: ?st.Scratch,
    caches: std.AutoHashMapUnmanaged(*lanes.Stream, *st.Cache) = .empty,
    /// Forward ms by window width and one draft round's, timed at load: the lane core weighs depths against them.
    costs: [window_rows]lanes.config.Cost = undefined,
    shared: [shared_runs.len]lanes.config.Cost = undefined,
    draft_ms: f64 = 0,
    /// Prompt passes under way, a chunk a `prefillStepFn` call.
    fills: std.AutoHashMapUnmanaged(*lanes.Stream, Fill) = .empty,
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
        route: [3]u64 = @splat(0),

        fn flush(t: *Stat) void {
            if (!t.on or t.rounds < 50) return;
            const n: f64 = @floatFromInt(t.rounds);
            const wall = now() - t.start;
            const known = t.fwd_ms + t.pick_ms + t.draft_ms + t.keep_ms + t.chunk_ms;
            std.log.info("deepseek_v41 rounds: {d} rounds, {d:.1} streams {d:.1} rows a round; ms a round: {d:.1} in all, forward {d:.1}, picks {d:.1}, drafts {d:.1}, keep {d:.1}, prompt chunks {d:.1}, other {d:.1}", .{ t.rounds, @as(f64, @floatFromInt(t.streams)) / n, @as(f64, @floatFromInt(t.rows)) / n, wall / n, t.fwd_ms / n, t.pick_ms / n, t.draft_ms / n, t.keep_ms / n, t.chunk_ms / n, (wall - known) / n });
            if (t.profile and t.route[0] > 0) std.log.info("deepseek_v41 rounds:   routed slots a layer-round {d:.1}, distinct experts {d:.1} ({d:.0}% of slots), repeats inside a stream's window {d:.0}% of slots", .{ @as(f64, @floatFromInt(t.route[0])) / n / 40, @as(f64, @floatFromInt(t.route[1])) / n / 40, 100.0 * @as(f64, @floatFromInt(t.route[1])) / @as(f64, @floatFromInt(t.route[0])), 100.0 * @as(f64, @floatFromInt(t.route[2])) / @as(f64, @floatFromInt(t.route[0])) });
            if (t.profile) for (t.sections, fwd.sections) |v, name| std.log.info("deepseek_v41 rounds:   {s}: {d:.2} ms", .{ name, v * 1e3 / n });
            t.* = .{ .on = true, .start = now(), .profile = t.profile };
        }
    };

    /// A prompt pass's next row and its images' rows.
    const Fill = struct { at: usize, vis: ?fwd.Vis };

    pub fn init(gpa: std.mem.Allocator, model: *Model, options: Options) !*Metal {
        const out = try gpa.create(Metal);
        errdefer gpa.destroy(out);
        out.* = .{ .gpa = gpa, .model = model, .options = options, .scratch = try st.Scratch.init(gpa, model.device, @min(options.chunk, st.max_rows)), .drafts = null };
        errdefer out.scratch.deinit();
        if (std.c.getenv("TF_DS_GROUP")) |v| {
            fwd.group_experts = true;
            fwd.group_single = if (std.mem.eql(u8, std.mem.span(v), "2")) 1 else if (std.mem.eql(u8, std.mem.span(v), "3")) 2 else 0;
        }
        if (std.c.getenv("TF_DS_LONE")) |v| fwd.lone_few = @min(4, std.fmt.parseInt(u32, std.mem.span(v), 10) catch 0);
        if (std.c.getenv("TF_DS_HYBRID")) |v| fwd.hybrid = @min(4, std.fmt.parseInt(u32, std.mem.span(v), 10) catch 0);
        if (std.c.getenv("TF_DS_NO_BATCH_PROMPTS") != null) batch_prompts = false;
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
        if (model.weights.stages != null) {
            out.drafts = try st.Scratch.initDraft(gpa, model.device, max_streams * c.draft_block);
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
        while (fills.next()) |f| if (f.vis) |v| self.freeVis(v);
        self.fills.deinit(self.gpa);
        if (self.drafts) |*d| d.deinit();
        self.scratch.deinit();
        self.gpa.destroy(self);
    }

    pub fn facts(self: *const Metal) lanes.Model {
        if (self.drafts == null) return .{ .exact_width = 1, .batch_rows = 1, .max_streams = 1, .streams_exact = true, .plain_guard = true };
        // shared forwards: every row on the row kernels, so a stream's rows give its own bits (forward.many)
        return .{
            .exact_width = window_rows,
            .mtp = true,
            .speculate = true, // drafts from a window's kept rows (draftFn), after its keep
            .speculate_early = false,
            .drafts = c.draft_block,
            .window_costs = &self.costs,
            // the head drafts its five in one call: priced a step at a fifth of it
            .mtp_step_ms = self.draft_ms / c.draft_block,
            .plain_guard = true,
            .hidden_rows = true,
            .batch_rows = max_streams * window_rows,
            .max_streams = max_streams,
            .shared_costs = &self.shared,
            .draft_streams = true, // a shared round's streams draft in one batch (forward.draftMany)
            .streams_exact = true,
        };
    }

    /// Each window width's forward ms and a draft round's on a 256-token history (the fastest of three).
    fn time(self: *Metal) !void {
        var cache = try st.Cache.initWith(self.gpa, self.model.device, 512, true);
        defer cache.deinit();
        var ids: [256]u32 = undefined;
        for (&ids, 0..) |*id, i| id.* = @intCast((i * 7919 + 13) % c.vocab);
        try fwd.run(self.model, &self.scratch, &cache, &ids, .last, null);
        const base = cache.len;
        var held: [c.draft_block]u32 = undefined;
        if (std.c.getenv("TF_DS_DUMMY")) |v| fwd.dummy_stages = std.fmt.parseInt(usize, std.mem.span(v), 10) catch 0;
        for (&self.costs, 1..) |*cost, w| {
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
            try fwd.draft(self.model, &self.drafts.?, &cache, ids[0], base - 1, &held);
            best = @min(best, now() - t0);
        }
        self.draft_ms = best;
        var more: [max_streams - 1]st.Cache = undefined;
        var made: usize = 0;
        defer for (more[0..made]) |*m| m.deinit();
        for (&more) |*m| {
            m.* = try st.Cache.initWith(self.gpa, self.model.device, 512, true);
            made += 1;
            try fwd.run(self.model, &self.scratch, m, &ids, .last, null);
        }
        var caches: [max_streams]*st.Cache = undefined;
        caches[0] = &cache;
        for (caches[1..], &more) |*cc, *m| cc.* = m;
        for (&self.shared, shared_runs) |*cost, run| {
            const n = run[0];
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
            cost.* = .{ .width = @intCast(run[1]), .ms = if (went_wide) best * fwd.wide_real else best };
            if (self.stat.on) std.log.info("deepseek_v41: a shared round of {d} streams, {d} rows: {d:.1} ms{s}", .{ n, run[1], best, if (went_wide) " (wide)" else "" });
        }
        { // every stream's draft round in one batch
            var outs: [max_streams][c.draft_block]u32 = undefined;
            var dr: [max_streams]fwd.DraftSeg = undefined;
            for (&dr, caches, &outs) |*d, cc, *o| d.* = .{ .cache = cc, .token = ids[0], .at = base - 1, .out = o };
            for ([_]usize{ 4, 8, 16, max_streams }) |n| {
                best = std.math.floatMax(f64);
                for (0..3) |_| {
                    const t0 = now();
                    try fwd.draftMany(self.model, &self.drafts.?, dr[0..n]);
                    best = @min(best, now() - t0);
                }
                std.log.info("deepseek_v41: a draft round of {d} streams: {d:.1} ms", .{ n, best });
            }
        }
        std.log.info("deepseek_v41: window ms by width 1 {d:.1}, 2 {d:.1}, 4 {d:.1}, 6 {d:.1}; a draft round {d:.1} ms", .{ self.costs[0].ms, self.costs[1].ms, self.costs[3].ms, self.costs[5].ms, self.draft_ms });
        for (self.shared, shared_runs) |cost, run| std.log.info("deepseek_v41: shared forward, {d} streams {d} rows: {d:.1} ms", .{ run[0], run[1], cost.ms });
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
            try fwd.run(self.model, &self.scratch, &cache, ids[0..1], .all, null); // the cache's rows back to real values
            cache.len = base;
        }
        if (std.c.getenv("TF_DS_PROFILE_CHUNK") != null) { // a lone prompt chunk by section, at depth one chunk
            const n = self.scratch.rows;
            var big = try st.Cache.initWith(self.gpa, self.model.device, 3 * n, true);
            defer big.deinit();
            const toks = try self.gpa.alloc(u32, 3 * n);
            defer self.gpa.free(toks);
            for (toks, 0..) |*id, i| id.* = @intCast((i * 7919 + 13) % c.vocab);
            try fwd.run(self.model, &self.scratch, &big, toks[0..n], .none, null);
            var sections: [fwd.sections.len]f64 = @splat(0);
            const t0 = now();
            try fwd.run(self.model, &self.scratch, &big, toks[n .. 2 * n], .none, null);
            const plain = now() - t0;
            fwd.profile = &sections;
            try fwd.run(self.model, &self.scratch, &big, toks[2 * n ..], .none, null);
            fwd.profile = null;
            var total: f64 = 0;
            for (sections) |v| total += v;
            std.log.info("deepseek_v41 profile: a lone chunk of {d} rows: {d:.0} ms ({d:.0} tok/s); by section {d:.0} ms in all", .{ n, plain, @as(f64, @floatFromInt(n)) * 1e3 / plain, total * 1e3 });
            for (sections, fwd.sections) |v, name| std.log.info("deepseek_v41 profile:   {s}: {d:.1} ms", .{ name, v * 1e3 });
        }
        if (std.c.getenv("TF_DS_PROFILE") != null) { // GPU ms by section of shared forwards (each section its own waited buffer)
            for ([_][2]usize{ .{ 1, 1 }, .{ 1, 6 }, .{ 4, 4 }, .{ 16, 16 }, .{ 16, 64 }, .{ 1, 16 }, .{ 1, 32 }, .{ 1, 64 }, .{ 1, 96 } }) |run| {
                const n = run[0];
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

    pub fn backend(self: *Metal) be.Backend {
        return .{ .ptr = self, .vtable = &.{ .prefill = prefillFn, .prefill_step = prefillStepFn, .prefill_many = prefillManyFn, .many_rows = many_rows, .first = firstFn, .first_masked = firstMaskedFn, .queue = queueFn, .read = readFn, .verify = verifyFn, .keep = keepFn, .draft = draftFn, .held = heldFn, .release = releaseFn, .reports_fill = true } };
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
        var total: usize = 0;
        for (ss) |s| {
            const n = s.prompt().len;
            if (n < fwd.nax_rows or n > many_rows or s.images.len > 0 or s.reuse.saved != null or self.caches.contains(s)) return false;
            for (s.reuse.marks) |m| if (m < n) return false; // a state to keep inside the prompt: it goes alone, in chunks
            total += n;
        }
        if (total > self.scratch.rows) return false;
        const t0 = now();
        defer self.stat.chunk_ms += now() - t0;
        var begun: usize = 0;
        errdefer for (ss[0..begun]) |s| releaseFn(self, s);
        for (ss) |s| {
            _ = self.begin(s) catch |e| {
                for (ss[0..begun]) |b| releaseFn(self, b);
                begun = 0;
                if (e == error.LaneMemory) return false;
                return e;
            };
            begun += 1;
        }
        var segs: [max_streams]fwd.Seg = undefined;
        var r0: usize = 0;
        for (ss, segs[0..ss.len]) |s, *g| {
            g.* = .{ .cache = try self.cacheOf(s), .tokens = s.prompt(), .r0 = r0 };
            r0 += s.prompt().len;
        }
        try fwd.manyPrompts(self.model, &self.scratch, segs[0..ss.len]);
        for (ss) |s| {
            s.fill_at.store(@intCast(s.prompt().len), .monotonic);
            self.endFill(s);
        }
        return true;
    }

    /// One chunk of the prompt pass, the other streams' rounds running between calls; true once the prompt is in.
    fn prefillStepFn(ptr: *anyopaque, stream: *lanes.Stream) !bool {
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
        // a lone stream takes the widest chunk; beside other streams (they decode between chunks) the shared one
        const step = if (self.caches.count() == 1) self.scratch.rows else @min(self.scratch.rows, self.options.shared_chunk);
        const end = cut(stream, fill.at, step, step > self.options.shared_chunk);
        const after = cut(stream, end, step, step > self.options.shared_chunk);
        const vis: ?*const fwd.Vis = if (fill.vis) |*v| v else null;
        const next: ?fwd.Next = if (after > end) .{ .tokens = ids[end..after], .vis = vis } else null;
        try fwd.runChunk(self.model, &self.scratch, try self.cacheOf(stream), ids[fill.at..end], if (end == ids.len) .last else .none, vis, next);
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
        const ids = stream.prompt();
        if (ids.len == 0 or ids.len + stream.max_new > self.options.capacity or self.caches.contains(stream)) return error.InvalidDeepseekPrompt;
        const rows = @min(self.options.capacity, ids.len + stream.max_new + window_rows);
        var held: usize = 0;
        var them = self.caches.valueIterator();
        while (them.next()) |other| held += other.*.capacity;
        if (held + rows > self.options.capacity) return error.LaneMemory; // the streams share --context: it waits for room
        const cache = try self.gpa.create(st.Cache);
        errdefer self.gpa.destroy(cache);
        cache.* = try st.Cache.initWith(self.gpa, self.model.device, rows, self.drafts != null);
        errdefer cache.deinit();
        try self.caches.put(self.gpa, stream, cache);
        errdefer _ = self.caches.remove(stream);
        var at: usize = 0;
        stream.cached = 0;
        if (stream.reuse.saved) |saved| { // a kept state of this prompt's prefix: the pass starts there
            const snap: *snapshot.Snap = @ptrCast(@alignCast(saved));
            if (snap.at < ids.len) if (snapshot.restore(cache, snap)) |_| {
                at = snap.at;
            } else |_| {};
            stream.cached = @intCast(at);
            stream.reuse_failed = at == 0;
        }
        const vis: ?fwd.Vis = if (stream.images.len > 0) try self.images(stream, ids.len) else null;
        const got = self.fills.getOrPut(self.gpa, stream) catch |e| {
            if (vis) |v| self.freeVis(v);
            return e;
        };
        got.value_ptr.* = .{ .at = at, .vis = vis };
        return got.value_ptr;
    }

    /// The stream's prompt pass is over: its images' rows are freed.
    fn endFill(self: *Metal, stream: *lanes.Stream) void {
        const entry = self.fills.fetchRemove(stream) orelse return;
        if (entry.value.vis) |v| self.freeVis(v);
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
        return try pick(self.gpa, cache.logits.slice(u16, c.vocab), stream.sampling, position, &.{});
    }

    fn firstMaskedFn(ptr: *anyopaque, stream: *lanes.Stream, position: u64, mask: []const u32) !u64 {
        const self = cast(ptr);
        const cache = try self.cacheOf(stream);
        if (position != cache.len) return error.InvalidDeepseekPosition;
        return try pick(self.gpa, cache.logits.slice(u16, c.vocab), stream.sampling, position, mask);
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

    fn verifyFn(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) !void {
        const self = cast(ptr);
        if (windows.len != out.len or windows.len == 0 or windows.len > max_streams) return error.InvalidDeepseekWindows;
        const mask_words = (c.vocab + 31) / 32;
        var ids: [max_streams][window_rows]u32 = undefined;
        var segs: [max_streams]fwd.Seg = undefined;
        var r0: usize = 0;
        for (windows, out, ids[0..windows.len], segs[0..windows.len]) |w, o, *row_ids, *g| {
            const rows = w.rows();
            if (rows > window_rows or w.parents != null or w.early) return error.UnsupportedDeepseekWindow;
            const cache = try self.cacheOf(w.stream);
            if (w.held > cache.held_n) return error.DeepseekWindowOutOfStep;
            for (w.positions, 0..) |p, r| if (p != cache.len + r + 1) return error.InvalidDeepseekPosition;
            if (w.masks.len != 0 and w.masks.len != rows * mask_words) return error.InvalidDeepseekMasks;
            if (o.sampled.len != rows or o.drafts.len != rows - 1) return error.InvalidDeepseekOutputs;
            row_ids[0] = w.pending;
            @memcpy(row_ids[1..][0..w.held], cache.held[0..w.held]);
            @memcpy(row_ids[1 + w.held ..][0..w.tokens.len], w.tokens);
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
            for (o.sampled, w.positions, 0..) |*t, p, r| {
                const mask = if (w.masks.len > 0) w.masks[r * mask_words ..][0..mask_words] else &.{};
                t.* = try pick(self.gpa, logits[r * c.vocab ..][0..c.vocab], w.stream.sampling, p, mask);
            }
            @memcpy(o.drafts, g.tokens[1..rows]);
            g.cache.held_n = 0;
        }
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
            const row = self.scratch.logits.contents() + (cache.last_r0 + path.len - 1) * c.vocab * 2;
            @memcpy(cache.logits.contents()[0 .. c.vocab * 2], row[0 .. c.vocab * 2]);
        }
    }

    /// The head drafts from each stream's last kept row with its pending token, the streams in one batch; `depth` of
    /// a stream's five are held.
    fn draftFn(ptr: *anyopaque, requests: []const be.DraftRequest) !void {
        const self = cast(ptr);
        var reqs: [max_streams]fwd.DraftSeg = undefined;
        var depths: [max_streams]usize = undefined;
        var n: usize = 0;
        for (requests) |r| {
            if (r.early or r.lanes != null or r.ranks) return error.UnsupportedDeepseekDraft;
            const cache = try self.cacheOf(r.stream);
            cache.held_n = 0;
            if (r.rows) |kept| { // a shared round drafts before its keep: the cache goes back to the kept rows first
                if (r.start != cache.last_start or kept.len == 0 or kept.len > cache.last_rows) return error.DeepseekDraftOutOfStep;
                for (kept, 0..) |row, k| if (row != k) return error.UnsupportedDeepseekTree;
                cache.len = cache.last_start + kept.len;
            }
            if (r.depth == 0) continue;
            if (self.drafts == null) return error.DeepseekCheckpointHasNoDraftHead;
            const token: u32 = if (r.first) |f| switch (f) {
                .value => |v| v,
                .handle => |h| @intCast(h),
            } else if (r.follow.len > 0) r.follow[r.follow.len - 1] else return error.DeepseekDraftOutOfStep;
            if (r.position != cache.len + 1) return error.DeepseekDraftOutOfStep;
            if (n == max_streams) return error.UnsupportedDeepseekDraft;
            reqs[n] = .{ .cache = cache, .token = token, .at = cache.len - 1, .out = &cache.held };
            depths[n] = @min(r.depth, c.draft_block);
            n += 1;
        }
        if (n == 0) return;
        const t0 = now();
        defer self.stat.draft_ms += now() - t0;
        try fwd.draftMany(self.model, &self.drafts.?, reqs[0..n]);
        for (reqs[0..n], depths[0..n]) |r, d| r.cache.held_n = d;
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

/// The prompt cache's view of the streams: kept states copied at chunk ends, restored by the prompt pass.
pub const Snaps = struct {
    fn metal(ptr: *anyopaque) *Metal {
        return @ptrCast(@alignCast(ptr));
    }
    pub fn bytes(ptr: *anyopaque, at: u32) u64 {
        return snapshot.bytes(at, metal(ptr).drafts != null);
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
