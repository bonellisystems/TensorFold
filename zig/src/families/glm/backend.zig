//! GLM-5.3-Flash behind the lane core: a stream a slot, each slot operation sent to the peer Mac before it runs.
const std = @import("std");
const lanes = @import("lanes");
const st = @import("state.zig");
const slots_mod = @import("slots.zig");
const rp = @import("round_prof.zig");
const slot_images = @import("slot_images.zig");
const pool = @import("pool.zig");
const mirror = @import("mirror.zig");
const snapshot = @import("snapshot.zig");
const timing = @import("timing.zig");
const prompt_fill = @import("prefill.zig");
const Engine = @import("engine.zig").Engine;
const be = lanes.backend;
const Stream = lanes.Stream;
const fwd = @import("forward.zig");
const dflash = @import("metal_dflash_rounds.zig");
const draw = @import("../lfm2_moe/backend.zig").draw;

/// One stream's window and a shared forward's rows, ms on one M5 Ultra (a pair times its own at load: timing.zig).
pub const one_mac_window_costs = costTable(13.0, 4.1);
pub const one_mac_prune_costs = costTable(9.5, 2.6);
pub const one_mac_shared_costs = costTable(8.4 + 4.1, 4.1);
/// The acceptance estimates' rate, below the core's 0.15: a stream takes about twice the misses in a row to go plain.
pub const depth_rate = 0.08;
/// m5: the head's drafts a stream at most where wide rounds take them (a row there costs a fraction of a ms).
pub var wide_depth: u32 = 7;
/// m5, TF_GLM_WIDE_PLAIN: a wide round of this many streams or more drafts none (0: every round drafts, which
/// measured best at every count to 256 on an M5 Ultra: 160 streams 539 tok/s against 487 with the cut at 150).
pub var wide_plain: u32 = 0;

/// m5: with wide rounds, 1 to 16 rows on the row kernels as before; past them a round is a row a stream on the prompt
/// chunk's kernels (95 ms + 0.74 ms a row on an M5 Ultra). Drafts never take a round of 16 streams or fewer past 16
/// rows, so those totals are priced out of reach for them (rounds of 17 streams and more draft none: plain_streams).
const wide_costs = blk: {
    @setEvalBranchQuota(10000);
    var c: [@import("wide_round.zig").max_rows]lanes.config.Cost = undefined;
    for (&c, 0..) |*x, i| x.* = .{ .width = i + 1, .ms = if (i < st.max_rows) 8.4 + 4.1 + 4.1 * @as(f64, @floatFromInt(i)) else 1.0e5 };
    break :blk c;
};

/// m5: with drafts in wide rounds, a round past 16 rows on an M5 Ultra: 120 ms + 0.75 ms a row (64 streams: 128
/// rows 226 ms, 192 rows 265; 16 streams: 48 rows about 150), the head's levels beside it. What a round takes also
/// follows how far its streams' texts have parted (the experts they route to), which a table by rows cannot hold.
const wide_draft_costs = blk: {
    @setEvalBranchQuota(20000);
    var c: [@import("wide_round.zig").max_rows]lanes.config.Cost = undefined;
    for (&c, 0..) |*x, i| {
        const r: f64 = @floatFromInt(i + 1);
        x.* = .{ .width = i + 1, .ms = if (i < st.max_rows) 8.4 + 4.1 * r else 120.0 + 0.75 * r };
    }
    break :blk c;
};

/// Fast wide cost table when opt-in OEA rerouting (TF_GLM_REROUTE) reduces active experts per wide round.
const wide_fast_costs = blk: {
    @setEvalBranchQuota(20000);
    var c: [@import("wide_round.zig").max_rows]lanes.config.Cost = undefined;
    for (&c, 0..) |*x, i| {
        const r: f64 = @floatFromInt(i + 1);
        x.* = .{ .width = i + 1, .ms = if (i < st.max_rows) 8.4 + 4.1 * r else 78.0 + 0.55 * r };
    }
    break :blk c;
};

const RelaxCfg = struct { tgap: f32 = 0, norep: usize = 0 };
var relax_init: bool = false;
var relax_cfg: RelaxCfg = .{};

fn getRelax() RelaxCfg {
    if (!relax_init) {
        relax_init = true;
        if (@import("sys").c.getenv("TF_GLM_RELAX")) |v| {
            const s = std.mem.span(v);
            var it = std.mem.splitScalar(u8, s, ',');
            if (it.next()) |a| relax_cfg.tgap = std.fmt.parseFloat(f32, a) catch 0;
            if (it.next()) |nr| relax_cfg.norep = std.fmt.parseInt(usize, nr, 10) catch 0;
            if (relax_cfg.tgap > 0) std.log.info("glm: opt-in relaxed speculative verify enabled (tgap={d:.3}, norep={d})", .{ relax_cfg.tgap, relax_cfg.norep });
        }
    }
    return relax_cfg;
}

fn bf16f32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn costTable(comptime one: f64, comptime row: f64) [st.max_rows]lanes.config.Cost {
    var c: [st.max_rows]lanes.config.Cost = undefined;
    for (&c, 0..) |*x, i| x.* = .{ .width = i + 1, .ms = one + row * @as(f64, @floatFromInt(i)) };
    return c;
}

pub const Backend = struct {
    gpa: std.mem.Allocator,
    sl: *slots_mod.Slots,
    by: std.AutoHashMapUnmanaged(*Stream, u32) = .empty,
    filling: std.AutoHashMapUnmanaged(*Stream, prompt_fill.State) = .empty,
    image_owner: ?*Stream = null,
    words: std.ArrayList(u32) = .empty, // the next command's words
    wins: std.ArrayList(slots_mod.Win) = .empty,
    drafts: std.ArrayList(slots_mod.Draft) = .empty,
    costs: ?timing.Costs = null, // a pair's rank 0: its windows and head step as timed (shared forwards priced the same)
    rounds: ?*dflash.Rounds = null, // --drafter: DFlash2's per-stream rounds (null: the MTP head drafts)

    pub fn deinit(b: *Backend) void {
        if (b.image_owner != null) slot_images.end(b.sl);
        if (b.rounds) |r| r.deinit();
        b.filling.deinit(b.gpa);
        b.by.deinit(b.gpa);
        b.words.deinit(b.gpa);
        b.wins.deinit(b.gpa);
        b.drafts.deinit(b.gpa);
    }

    pub fn backend(b: *Backend) be.Backend {
        return .{ .ptr = b, .vtable = &.{ .prefill = prefill, .prefill_many = prefillMany, .many_rows = 512, .prefill_step = prefillStep, .first = first, .first_masked = firstMasked, .queue = queue, .read = read, .verify = verify, .keep = keep, .draft = draft, .held = held, .draft_capacity = draftCapacity, .probabilities = chances, .tree = heldRows, .release = release, .reports_fill = true } };
    }

    /// Windows of up to 16 rows (drafted == plain at every width), the MTP head's chains, every stream in one forward.
    pub fn facts(b: *const Backend) lanes.Model {
        if (b.sl.e.dflash != null) return dflash.facts(b);
        return b.headFacts();
    }

    /// The facts without the drafter: the MTP head's own, also what prices its rounds beside DFlash2.
    pub fn headFacts(b: *const Backend) lanes.Model {
        return .{
            .learn_row_costs = b.sl.e.ep == null and !b.sl.e.device.tensorUnits(), // the table is an M5 Ultra's: others pay more
            .allocate_shared_drafts = b.sl.e.hasMtp(),
            .limit_shared_drafts = b.sl.e.hasMtp(),
            .exact_width = st.max_rows,
            .first_copy_rows = 4,
            .mtp = b.sl.e.hasMtp(),
            .speculate = true,
            .gpu_tokens = b.sl.e.ep == null, // one-token rounds queued ahead, each reading the one before's pick on the GPU
            .speculate_early = false,
            .plain_guard = if (@import("sys").c.getenv("TF_GLM_PLAIN_GUARD")) |v| v[0] != '0' else true, // a shared round's draft row costs about what a plain row does: draft where it wins
            .drafts = if (b.sl.wide) |w| (if (w.drafts) wide_depth else 4) else 4,
            .window_costs = if (b.costs) |*c| &c.window else if (b.sl.e.ep == null) (if (@import("moe.zig").pruneCfg().tau > 0) &one_mac_prune_costs else &one_mac_window_costs) else &.{},
            .mtp_step_ms = if (b.costs) |c| c.head_ms else 1.3,
            .depth_rate = depth_rate,
            .streams_exact = true,
            .hidden_rows = true,
            .batch_rows = if (b.sl.wide) |w| (if (w.drafts) w.rows else w.streams) else st.max_rows,
            .max_streams = @intCast(b.sl.slots.len),
            .shared_costs = if (b.sl.wide) |w| (if (w.drafts) (if (@import("prompt.zig").rerouteCfg().keep > 0 or @import("prompt.zig").pruneWideCfg().tau > 0) wide_fast_costs[0..w.rows] else wide_draft_costs[0..w.rows]) else wide_costs[0..w.streams]) else if (b.sl.e.ep == null) &one_mac_shared_costs else &.{},
            .draft_streams = true,
            // m5: without wide drafts a wide round is a row a stream; with them, from `wide_plain` streams on
            .plain_streams = if (b.sl.wide) |w| (if (w.drafts) wide_plain else st.max_rows + 1) else 0,
        };
    }

    /// The cache tokens a stream of `prompt` and `max_new` tokens can reach: its prompt, its reply, a last window.
    fn need(prompt: usize, max_new: usize) u32 {
        return @intCast(@min(prompt + max_new + st.max_rows + 1, std.math.maxInt(u32)));
    }

    /// The lane host's admission check: whether a request's caches fit in the pool beside the running streams'.
    pub fn fits(ptr: *anyopaque, prompt: u32, max_new: u32) bool {
        const b = self(ptr);
        return pool.fits(b.sl, need(prompt, max_new));
    }

    fn self(ptr: *anyopaque) *Backend {
        return @ptrCast(@alignCast(ptr));
    }

    pub fn slotOf(b: *Backend, s: *Stream) !u32 {
        return b.by.get(s) orelse error.UnknownStream;
    }

    fn prefill(ptr: *anyopaque, s: *Stream) anyerror!void {
        while (!try prefillStep(ptr, s, 0)) {}
    }
    fn prefillMany(ptr: *anyopaque, ss: []const *Stream) anyerror!bool {
        const b = self(ptr);
        const e = b.sl.e;
        const w = if (b.sl.wide) |*wb| wb else return false;
        if (e.ep != null or e.followsPeer() or e.pr == null) return false;
        if (ss.len < 2 or ss.len > w.streams) return false;
        for (ss) |s| {
            const p = s.prompt();
            if (p.len == 0 or p.len > w.rows or p.len + s.max_new + st.max_rows + 1 > pool.capacity(b.sl)) return false;
            if (s.images.len > 0 or s.reuse.marks.len > 0 or s.prompt_logprobs != null or s.grammar != null or s.isCancelled()) return false;
            if (s.reuse.saved != null and s.reuse.at >= 32) return false;
        }
        var free_n: usize = 0;
        for (b.sl.slots) |sl| free_n += @intFromBool(!sl.used);
        if (free_n < ss.len) return false;
        var slot_ids: [@import("wide_round.zig").max_streams]u32 = undefined;
        var prompts: [@import("wide_round.zig").max_streams][]const u32 = undefined;
        var rules: [@import("wide_round.zig").max_streams]fwd.Rule = undefined;
        var sampled = false;
        var opened_n: usize = 0;
        errdefer for (ss[0..opened_n]) |s| release(b, s);
        for (ss, 0..) |s, k| {
            const p = s.prompt();
            const i = b.sl.pick(null) orelse return false;
            try b.by.put(b.gpa, s, i);
            opened_n += 1;
            pool.reserve(b.sl, i, need(p.len, s.max_new), null) catch |err| {
                for (ss[0..opened_n]) |os| release(b, os);
                opened_n = 0;
                if (err == error.PoolFull) return false;
                return err;
            };
            try b.sl.begin(i, p, s.drafts);
            if (b.rounds) |r| _ = r.begin(i, 0, b.by.count(), s.sampling != null);
            s.cached = 0;
            s.fill_at.store(0, .monotonic);
            slot_ids[k] = i;
            prompts[k] = p;
            const greedy = fwd.Rule.greedy(e.c.vocab);
            rules[k] = if (s.sampling) |sp| if (sp.temperature > 0) fwd.ruleOf(sp, @intCast(p.len), e.c.vocab) else greedy else greedy;
            sampled = sampled or !rules[k].isGreedy();
        }
        try b.sl.prefillMany(slot_ids[0..ss.len], prompts[0..ss.len], if (sampled) rules[0..ss.len] else &.{});
        for (ss, 0..) |s, k| {
            const plen: u32 = @intCast(s.prompt().len);
            if (b.rounds) |r| if (r.get(slot_ids[k])) |x| {
                x.ctx.committed_end = plen;
            };
            lanes.prefill_widths.completed(b.gpa, s, plen);
            s.fill_at.store(plen, .monotonic);
        }
        return true;
    }
    fn prefillStep(ptr: *anyopaque, s: *Stream, _: u32) anyerror!bool {
        return prompt_fill.step(self(ptr), s, 0);
    }

    pub fn beginPrompt(b: *Backend, s: *Stream) !prompt_fill.State {
        const e = b.sl.e;
        if (e.followsPeer()) return error.FollowsPeer;
        if (e.ep != null and s.sampling != null and s.sampling.?.temperature > 0) return error.SampledPeerUnsupported;
        const prompt = s.prompt();
        if (prompt.len == 0) return error.EmptyPrompt;
        if (prompt.len + s.max_new + st.max_rows + 1 > pool.capacity(b.sl)) return error.ContextFull;
        const reuse: ?*const snapshot.Snap = if (s.reuse.saved) |saved| @ptrCast(@alignCast(saved)) else null;
        const i = b.sl.pick(reuse) orelse return error.NoFreeSlot;
        try b.by.put(b.gpa, s, i);
        errdefer release(b, s);
        // Admission can precede other fills' reservations; temporary exhaustion waits for a lane to finish.
        pool.reserve(b.sl, i, need(prompt.len, s.max_new), reuse) catch |err| return switch (err) {
            error.PoolFull => error.LaneMemory,
            else => err,
        };
        b.words.clearRetainingCapacity();
        try b.words.appendSlice(b.gpa, &.{ i, @intFromBool(s.drafts) });
        try b.words.appendSlice(b.gpa, prompt);
        try mirror.send(e, .begin, b.words.items);
        try b.sl.begin(i, prompt, s.drafts);
        s.cached = 0;
        if (s.images.len > 0 and e.ep != null) return error.VisionOnPair;
        var at: u32 = 0;
        if (s.reuse.saved) |saved| { // a kept state of this prompt's prefix: the pass starts there
            const snap: *snapshot.Snap = @ptrCast(@alignCast(saved));
            if (snap.at < prompt.len and b.sl.usable(snap)) {
                b.restore(i, snap) catch |err| {
                    s.reuse_failed = true;
                    s.reuse_error = err;
                    return err;
                };
                at = snap.at;
                s.cached = at;
            } else {
                s.reuse_failed = true;
                s.reuse_error = if (snap.at >= prompt.len) error.SnapshotNotPrefix else if (snap.stale) error.SnapshotStale else error.SnapshotMissing;
            }
        }
        // the images the restored state does not hold through the tower: the chunks inject their rows
        if (s.images.len > 0) try @import("prompt_images.zig").prepare(b, s, i, s.cached);
        if (b.rounds) |r| _ = r.begin(i, at, b.by.count(), s.sampling != null); // after restore: drafter starts here
        s.fill_at.store(at, .monotonic);
        return .{ .stream = s, .slot = i, .at = at };
    }
    pub fn decoding(b: *const Backend) bool {
        return b.by.count() > b.filling.count();
    }
    pub fn promptRows(b: *const Backend, at: u32, end: u32) u32 {
        return b.sl.chunkRows(at, end);
    }
    pub fn chunkPrompt(b: *Backend, s: *Stream, i: u32, at: u32, n: u32) !void {
        const e = b.sl.e;
        try @import("prompt_images.zig").prepare(b, s, i, at); // the chunk's rows read no image ending by `at`
        try b.copyOut(i, at);
        try mirror.send(e, .chunk, &.{ i, at, n });
        const draws = @import("draw_rule.zig").promptDraws(s.sampling, @intCast(s.prompt_len), e.c.vocab);
        const chunk_draws: ?*const fwd.Draws = if (draws.n > 0 and at + n == s.prompt_len) &draws else null;
        try b.sl.chunk(i, at, n, chunk_draws);
        if (b.rounds) |r| if (r.get(i)) |x| { // the chunk's tap rows are in the stream's own ring now
            x.ctx.committed_end = at + n;
        };
    }
    pub fn encodeImages(b: *Backend, i: u32, images: []const lanes.stream.Image) !void {
        try slot_images.encode(b.sl, i, images);
    }
    pub fn endImages(b: *Backend) void {
        slot_images.end(b.sl);
    }
    pub fn finishPrompt(b: *Backend, s: *Stream) !void {
        if (b.image_owner == s) {
            slot_images.end(b.sl);
            b.image_owner = null;
        }
    }
    pub fn abortPrompt(b: *Backend, s: *Stream) void {
        release(b, s);
    }

    fn restore(b: *Backend, i: u32, snap: *const snapshot.Snap) !void {
        if (snap.home != i) try b.copyOut(i, 0);
        try mirror.send(b.sl.e, .restore, &.{ i, snap.id });
        try b.sl.restore(i, snap.id);
    }

    /// Before slot `i` writes: resident states past `at` made whole as budget allows; pair rank 1 copies the same ids.
    fn copyOut(b: *Backend, i: u32, at: u32) !void {
        b.words.clearRetainingCapacity();
        try b.words.append(b.gpa, i);
        const done = b.sl.copyOut(i, at, &b.words, b.gpa);
        if (b.words.items.len > 1) try mirror.send(b.sl.e, .copy_out, b.words.items); // the copies made, even if a later one failed
        return done;
    }

    /// The prompt cache's Snapshots functions: a stream's prompt state, mirrored to the peer by id.
    pub fn snapBytes(ptr: *anyopaque, at: u32) u64 {
        const b = self(ptr);
        return snapshot.bytes(&b.sl.e.c, at, b.sl.resident());
    }

    /// A disk read allocates a whole image, even when ordinary saves share the live MLA pool.
    pub fn snapReadBytes(ptr: *anyopaque, at: u32) u64 {
        return snapshot.bytes(&self(ptr).sl.e.c, at, false);
    }

    pub fn snapCharged(_: *anyopaque, saved: *anyopaque) u64 {
        const snap: *snapshot.Snap = @ptrCast(@alignCast(saved));
        return snap.bytes;
    }

    pub fn snapSave(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!*anyopaque {
        const b = self(ptr);
        const i = try b.slotOf(@ptrCast(@alignCast(owner orelse return error.NoStream)));
        const id = b.sl.next_snap;
        if (at != b.sl.slots[i].s.pos or b.sl.slots[i].rows != 0) return error.SnapshotOutOfStep;
        try mirror.send(b.sl.e, .save, &.{ id, i, at });
        return try b.sl.save(i, at, id, b.sl.resident());
    }

    pub fn snapReclaim(_: *anyopaque, dir: [:0]const u8, key: u64) !u64 {
        var buf: [1100]u8 = undefined;
        return lanes.learned_dirs.fileBytes(try snapshot.path(&buf, dir, key, 0));
    }
    pub fn peerOtherUsed(ptr: *anyopaque, id: u64) !u64 {
        const b = self(ptr);
        if (b.sl.e.ep == null) return 0;
        try mirror.send(b.sl.e, .disk_other_used, &.{ @truncate(id), @truncate(id >> 32) });
        const value = try b.sl.e.ep.?.ctl.waitReplyValue();
        if (value == std.math.maxInt(u64)) return error.PeerDiskRead;
        return value;
    }
    pub fn peerOtherNext(ptr: *anyopaque, after: ?u64) !?u64 {
        const b = self(ptr);
        if (b.sl.e.ep == null) return null;
        const value = after orelse 0;
        try mirror.send(b.sl.e, .disk_other_next, &.{ @truncate(value), @truncate(value >> 32), @intFromBool(after != null) });
        const found = (try b.sl.e.ep.?.ctl.waitReplyOptional()) orelse return null;
        if (found == std.math.maxInt(u64)) return error.PeerDiskRead;
        return found;
    }
    pub fn peerOtherBytes(ptr: *anyopaque, id: u64) !u64 {
        const b = self(ptr);
        if (b.sl.e.ep == null) return 0;
        try mirror.send(b.sl.e, .disk_other_bytes, &.{ @truncate(id), @truncate(id >> 32) });
        const count = try b.sl.e.ep.?.ctl.waitReplyValue();
        if (count == std.math.maxInt(u64)) return error.PeerDiskRead;
        return count;
    }
    pub fn peerOtherRemove(ptr: *anyopaque, id: u64) !void {
        const b = self(ptr);
        if (b.sl.e.ep == null) return;
        try mirror.send(b.sl.e, .disk_other_remove, &.{ @truncate(id), @truncate(id >> 32) });
        if (!try b.sl.e.ep.?.ctl.waitReply()) return error.PeerLearnDelete;
    }
    pub fn peerNeed(ptr: *anyopaque, saved: *anyopaque, extra: u64) !u64 {
        const b = self(ptr);
        if (b.sl.e.ep == null) return 0;
        const snap: *snapshot.Snap = @ptrCast(@alignCast(saved));
        try mirror.send(b.sl.e, .disk_need, &.{ snap.id, @truncate(extra), @truncate(extra >> 32) });
        return b.sl.e.ep.?.ctl.waitReplyValue();
    }
    pub fn peerReclaim(ptr: *anyopaque, key: u64) !u64 {
        const b = self(ptr);
        if (b.sl.e.ep == null) return 0;
        try mirror.send(b.sl.e, .disk_reclaim, &.{ @truncate(key), @truncate(key >> 32) });
        return b.sl.e.ep.?.ctl.waitReplyValue();
    }
    pub fn peerReserve(ptr: *anyopaque, saved: *anyopaque, key: u64, extra: u64) !void {
        const b = self(ptr);
        if (b.sl.e.ep == null) return;
        const snap: *snapshot.Snap = @ptrCast(@alignCast(saved));
        try mirror.send(b.sl.e, .disk_reserve, &.{ snap.id, @truncate(key), @truncate(key >> 32), @truncate(extra), @truncate(extra >> 32) });
        if (!try b.sl.e.ep.?.ctl.waitReply()) return error.PeerDiskFull;
    }
    pub fn peerFinish(ptr: *anyopaque, key: u64, success: bool) !void {
        const b = self(ptr);
        if (b.sl.e.ep == null) return;
        try mirror.send(b.sl.e, .disk_finish, &.{ @truncate(key), @truncate(key >> 32), @intFromBool(success) });
        if (!try b.sl.e.ep.?.ctl.waitReply()) return error.PeerDiskOutOfStep;
    }

    /// --learn: a kept state to its file here and, on a pair, rank 1's half there; an error unless both are written.
    pub fn snapWrite(ptr: *anyopaque, saved: *anyopaque, dir: [:0]const u8, key: u64) anyerror!void {
        const b = self(ptr);
        const snap: *snapshot.Snap = @ptrCast(@alignCast(saved));
        var buf: [1100]u8 = undefined;
        const file = try snapshot.path(&buf, dir, key, 0);
        try mirror.send(b.sl.e, .persist, &.{ snap.id, @truncate(key), @truncate(key >> 32) });
        const own = b.sl.writeSnap(snap.id, file);
        if (b.sl.e.ep) |ep| if (!try ep.ctl.waitReply()) return error.PeerLearnFailed;
        return own;
    }

    /// --learn: learned state `key` read back here and, on a pair, rank 1's half there; an error unless both are.
    pub fn snapRead(ptr: *anyopaque, dir: [:0]const u8, key: u64, at: u32) anyerror!*anyopaque {
        const b = self(ptr);
        var buf: [1100]u8 = undefined;
        const file = try snapshot.path(&buf, dir, key, 0);
        const id = b.sl.next_snap;
        try mirror.send(b.sl.e, .load, &.{ id, @truncate(key), @truncate(key >> 32), at });
        const own = b.sl.readSnap(id, at, file);
        const peer = if (b.sl.e.ep) |ep| try ep.ctl.waitReply() else true;
        const snap = own catch |err| {
            if (b.sl.e.ep != null and peer) try mirror.send(b.sl.e, .drop, &.{id}); // rank 1's half goes too
            return err;
        };
        if (!peer) {
            b.sl.drop(id);
            return error.PeerLearnFailed;
        }
        return snap;
    }

    /// --learn: learned state `key`'s file here and, on a pair, rank 1's half removed.
    pub fn snapForget(ptr: *anyopaque, dir: [:0]const u8, key: u64) void {
        snapForgetChecked(ptr, dir, key) catch |err| std.log.err("glm: learned deletion failed: {s}", .{@errorName(err)});
    }
    pub fn snapForgetChecked(ptr: *anyopaque, dir: [:0]const u8, key: u64) !void {
        const b = self(ptr);
        try mirror.send(b.sl.e, .forget, &.{ @truncate(key), @truncate(key >> 32) });
        if (b.sl.e.ep) |ep| if (!try ep.ctl.waitReply()) return error.PeerLearnDelete;
        var buf: [1100]u8 = undefined;
        try lanes.learned_dirs.unlink(try snapshot.path(&buf, dir, key, 0));
    }

    pub fn snapRestore(_: *anyopaque, _: ?*anyopaque, _: *anyopaque) anyerror!void {
        return error.BackendRestores; // the prompt pass restores, before its first chunk
    }

    pub fn snapDrop(ptr: *anyopaque, saved: *anyopaque) void {
        const b = self(ptr);
        const snap: *snapshot.Snap = @ptrCast(@alignCast(saved));
        mirror.send(b.sl.e, .drop, &.{snap.id}) catch |err| std.log.err("glm: the peer kept a dropped state: {s}", .{@errorName(err)});
        b.sl.drop(snap.id);
    }

    fn first(ptr: *anyopaque, s: *Stream, position: u64) anyerror!u64 {
        const b = self(ptr);
        const i = try b.slotOf(s);
        if (position != b.sl.length(i)) return error.PositionMismatch;
        if (b.sl.slots[i].first_pick) |tok| {
            b.sl.slots[i].first_pick = null;
            return b.sl.ringPut(tok);
        }
        return b.sl.ringPut(Engine.u32s(b.sl.e.sc.picks, 1)[0]);
    }

    fn firstMasked(ptr: *anyopaque, s: *Stream, position: u64, mask: []const u32) anyerror!u64 {
        const b = self(ptr);
        const i = try b.slotOf(s);
        if (position != b.sl.length(i)) return error.PositionMismatch;
        const vocab: usize = b.sl.e.c.vocab;
        const words: [*]const u16 = @ptrCast(@alignCast(b.sl.e.sc.logits.addr()));
        const tok = try draw(b.gpa, words[0..vocab], s.sampling, position, mask);
        b.sl.slots[i].first_pick = null;
        return b.sl.ringPut(tok);
    }

    fn held(ptr: *anyopaque, s: *Stream, out: []u32) anyerror!void {
        const b = self(ptr);
        const i = try b.slotOf(s);
        try b.sl.flush();
        if (out.len > b.sl.slots[i].held_n) return error.WindowOutOfStep;
        @memcpy(out, Engine.u32s(b.sl.slots[i].held, out.len));
    }

    /// The next one-token round queued ahead: its token the handle's (read on GPU) or the host's, its pick a handle.
    fn queue(ptr: *anyopaque, s: *Stream, feed: be.Feed, position: u64) anyerror!u64 {
        const b = self(ptr);
        const i = try b.slotOf(s);
        if (b.sl.e.ep != null) return error.Unsupported; // a pair's ranks run windows in step
        if (position != b.sl.length(i) + 1) return error.PositionMismatch;
        const from = switch (feed) {
            .handle => |h| @as(u32, @intCast(h)),
            .value => |v| b.sl.ringPut(v),
        };
        // The stream's sampling arms the queued round's keyed draw (a positive temperature); greedy streams stay plain.
        return try b.sl.queueRound(i, from, s.sampling);
    }

    /// Each held draft's chance of landing, DFlash2's chained (false: none, so the per-depth rates stand).
    fn chances(ptr: *anyopaque, s: *Stream, out: []f64) anyerror!bool {
        const b = self(ptr);
        const r = b.rounds orelse return false;
        return dflash.chancesFor(r, b.by.get(s) orelse return false, out);
    }

    /// The rows the next round verifies: DFlash2's held chain, cut to its priced prefix (null: the head's own).
    fn heldRows(ptr: *anyopaque, s: *Stream, _: std.mem.Allocator) anyerror!?lanes.stream.Held {
        const b = self(ptr);
        const r = b.rounds orelse return null;
        return r.heldRows(b.by.get(s) orelse return null);
    }

    fn read(ptr: *anyopaque, handle: u64) anyerror!u32 {
        return self(ptr).sl.ringGet(@intCast(handle));
    }

    fn verify(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
        const b = self(ptr);
        b.wins.clearRetainingCapacity();
        const vocab: usize = b.sl.e.c.vocab;
        const mask_words = (vocab + 31) / 32;
        var has_masks = false;
        var total: usize = 0;
        for (windows) |w| {
            if (w.parents != null or w.early) return error.TreeWindowsUnsupported;
            const i = try b.slotOf(w.stream);
            const at = b.sl.length(i);
            for (w.positions, 0..) |p, r| if (p != at + r + 1) return error.PositionMismatch;
            if (w.masks.len != 0 and w.masks.len != w.rows() * mask_words) return error.InvalidMasks;
            has_masks = has_masks or w.masks.len > 0;
            if (w.held > b.sl.slots[i].held_n or at + w.rows() + 1 > b.sl.slots[i].s.cap) {
                std.log.warn("glm verify: slot {d} window held {d} of {d} held, rows {d}, at {d} of cap {d}, mtp {}, {d} windows", .{ i, w.held, b.sl.slots[i].held_n, w.rows(), at, b.sl.slots[i].s.cap, b.sl.slots[i].mtp, windows.len });
                return error.WindowOutOfStep;
            }
            total += w.rows();
            try b.wins.append(b.gpa, .{ .slot = i, .pending = w.pending, .held = w.held, .tokens = w.tokens });
        }
        const wd = if (b.sl.wide) |w| w.drafts else false;
        // m5: more streams than a window's rows, or (with wide drafts) more rows: the chunk's kernels
        const wide_round = windows.len > st.max_rows or (wd and total > st.max_rows);
        if ((!wide_round and total > st.max_rows) or (wide_round and (b.sl.wide == null or total > b.sl.wide.?.rows or windows.len > b.sl.wide.?.streams or (!wd and total != windows.len)))) {
            std.log.warn("glm verify: {d} windows of {d} rows in all fit neither a window (16 rows) nor a wide round", .{ windows.len, total });
            return error.WindowOutOfStep;
        }
        if (wide_round) {
            var rules: [@import("wide_round.zig").max_rows]fwd.Rule = undefined;
            var sampled = false;
            var r: usize = 0;
            for (windows) |w| {
                if (!wd) w.stream.drafts = false; // its head follows no more: the lane core asks it for no drafts from here on
                for (w.positions) |at| {
                    const greedy = fwd.Rule.greedy(b.sl.e.c.vocab);
                    rules[r] = if (w.stream.sampling) |p| if (p.temperature > 0) fwd.ruleOf(p, @intCast(at), b.sl.e.c.vocab) else greedy else greedy;
                    sampled = sampled or !rules[r].isGreedy();
                    r += 1;
                }
            }
            try b.sl.windowWide(b.wins.items, if (sampled) rules[0..total] else &.{});
        } else {
            const draws = @import("draw_rule.zig").windowDraws(windows, b.sl.e.c.vocab);
            try mirror.windowWords(&b.words, b.gpa, b.sl.digest, b.wins.items);
            try mirror.send(b.sl.e, .window, b.words.items);
            try b.sl.window(b.wins.items, &draws);
        }
        const t_picks = rp.tick(b.sl.prof);
        const picks = Engine.u32s(if (wide_round) b.sl.wide.?.picks else b.sl.e.sc.picks, total);
        const relax = getRelax();
        const logit_words: ?[*]const u16 = if (relax.tgap > 0 or has_masks) @ptrCast(@alignCast((if (wide_round) b.sl.wide.?.logits else b.sl.e.sc.logits).addr())) else null;
        var row: usize = 0;
        for (windows, out, b.wins.items) |w, o, win| {
            if (w.masks.len > 0) {
                const words = logit_words.?;
                for (o.sampled, w.positions, 0..) |*t, p, r| {
                    t.* = try draw(b.gpa, (words + (row + r) * vocab)[0..vocab], w.stream.sampling, p, w.masks[r * mask_words ..][0..mask_words]);
                }
            } else {
                @memcpy(o.sampled, picks[row..][0..w.rows()]);
            }
            @memcpy(o.drafts[0..w.held], Engine.u32s(b.sl.slots[win.slot].held, w.held));
            @memcpy(o.drafts[w.held..], w.tokens);
            if (logit_words) |words| if (relax.tgap > 0 and w.masks.len == 0 and w.rows() > 1 and w.stream.sampling == null) {
                const ctx = w.stream.context.items;
                var r: usize = 0;
                while (r + 1 < w.rows()) : (r += 1) {
                    const best = o.sampled[r];
                    const cand = o.drafts[r];
                    if (cand == best) continue;
                    if (cand >= vocab or best >= vocab) break;
                    const rw = words + (row + r) * vocab;
                    if (bf16f32(rw[cand]) < bf16f32(rw[best]) - relax.tgap) break;
                    if (relax.norep > 0 and ctx.len >= 3) {
                        var hist: [st.max_rows + 3]u32 = undefined;
                        var hlen: usize = 0;
                        const keep_ctx = @min(ctx.len, 3);
                        for (ctx[ctx.len - keep_ctx ..]) |t| {
                            hist[hlen] = t;
                            hlen += 1;
                        }
                        for (o.drafts[0..r]) |t| {
                            hist[hlen] = t;
                            hlen += 1;
                        }
                        if (hlen >= 3) {
                            const a0 = hist[hlen - 3];
                            const a1 = hist[hlen - 2];
                            const a2 = hist[hlen - 1];
                            const start_i = ctx.len -| relax.norep;
                            var rep = false;
                            var k = start_i;
                            while (k + 3 < ctx.len) : (k += 1) {
                                if (ctx[k] == a0 and ctx[k + 1] == a1 and ctx[k + 2] == a2 and ctx[k + 3] == cand) {
                                    rep = true;
                                    break;
                                }
                            }
                            if (rep) break;
                        }
                    }
                    o.sampled[r] = cand;
                }
            };
            if (b.rounds) |r| r.sawWindow(win.slot, @intCast(w.held + w.tokens.len));
            row += w.rows();
        }
        rp.since(b.sl.prof, .picks, t_picks);
        rp.verified(b.sl.prof);
    }

    fn keep(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) anyerror!void {
        const b = self(ptr);
        rp.laneEnd(b.sl.prof);
        const t_keeps = rp.tick(b.sl.prof);
        defer rp.since(b.sl.prof, .keeps, t_keeps);
        for (windows, paths) |w, path| {
            for (path, 0..) |r, k| if (r != k) return error.TreeWindowsUnsupported;
            const i = try b.slotOf(w.stream);
            const kept: u32 = @intCast(path.len);
            if (kept == 0 or kept > b.sl.slots[i].rows) return error.KeepOutOfStep;
            try mirror.send(b.sl.e, .keep, &.{ i, kept });
            try b.sl.keep(i, kept);
        }
        b.sl.replayNoted(); // m5: a wide round's missed drafts, every such stream in one launch a layer
    }

    fn draft(ptr: *anyopaque, requests: []const be.DraftRequest) anyerror!void {
        const b = self(ptr);
        rp.laneEnd(b.sl.prof);
        const t_drafts = rp.tick(b.sl.prof);
        defer rp.since(b.sl.prof, .drafts, t_drafts);
        if (b.rounds) |r| return dflash.draft(b, r, requests);
        var ones: [@import("wide_round.zig").max_streams]u32 = undefined; // a prompt's first token, the one its head absorbs with
        b.drafts.clearRetainingCapacity();
        if (requests.len > ones.len) return error.DraftOutOfStep;
        for (requests, 0..) |r, k| {
            if (r.early or r.lanes != null or r.ranks) return error.TreeDraftsUnsupported;
            if (r.rows) |path| {
                if (path.len != r.follow.len) return error.DraftOutOfStep;
                for (path, 0..) |x, j| if (x != j) return error.TreeDraftsUnsupported;
            }
            const follow: []const u32 = if (r.first) |f| blk: {
                ones[k] = switch (f) {
                    .handle => |h| try b.sl.ringGet(@intCast(h)),
                    .value => |v| v,
                };
                break :blk ones[k .. k + 1];
            } else r.follow;
            const slot_i = try b.slotOf(r.stream);
            if (b.sl.wide != null and !b.sl.slots[slot_i].mtp) continue; // m5: a stream that ran wide: its head follows no more
            try b.drafts.append(b.gpa, .{ .slot = slot_i, .prompt = r.rows == null, .follow = follow, .depth = r.depth });
            if (b.sl.log) std.log.info("glm round: slot {d} source mtp gained {d} drafts {d}", .{ b.drafts.items[b.drafts.items.len - 1].slot, r.follow.len, r.depth });
        }
        if (b.drafts.items.len == 0) return;
        try b.sl.checkDrafts(b.drafts.items); // before rank 1 hears of them: it must never fail where rank 0 did not
        try mirror.draftWords(&b.words, b.gpa, b.drafts.items);
        try mirror.send(b.sl.e, .draft, b.words.items);
        try b.sl.draftAll(b.drafts.items);
    }

    /// m5: the head drafts a stream may hold: none once it ran in a wide round (its head stopped following).
    fn draftCapacity(ptr: *anyopaque, s: *Stream) u32 {
        const b = self(ptr);
        const i = b.by.get(s) orelse return 0;
        return if (b.sl.wide != null and !b.sl.slots[i].mtp) 0 else st.max_rows - 1;
    }

    fn release(ptr: *anyopaque, s: *Stream) void {
        const b = self(ptr);
        _ = b.filling.remove(s);
        b.finishPrompt(s) catch {};
        const kv = b.by.fetchRemove(s) orelse return;
        mirror.send(b.sl.e, .release, &.{kv.value}) catch |err| std.log.err("glm: the peer missed a release: {s}", .{@errorName(err)});
        if (b.rounds) |r| r.release(kv.value); // the stream's drafter context and tap route go with it
        b.sl.release(kv.value);
    }
};

test "zero grant: GLM Metal MTP resumes after a long priced skip" {
    var w: @import("weights.zig").Weights = undefined;
    w.mtp = @as(@import("weights.zig").Mtp, undefined);
    var e: Engine = undefined;
    e.w = &w;
    e.ep = null;
    e.dflash = null;
    const objc = @import("metal").objc;
    const no_arch = objc.msg(objc.Id, objc.class("NSObject"), "new", .{}); // facts() asks it for tensor units, no GPU
    defer objc.release(no_arch);
    e.device = .{ .id = no_arch };
    var slots: [16]slots_mod.Slot = undefined;
    var sl: slots_mod.Slots = undefined;
    sl.e = &e;
    sl.slots = &slots;
    var b: Backend = undefined;
    b.sl = &sl;
    b.costs = null;
    try lanes.shared_draft_check.check(b.facts(), false);
}

test "shared head costs: GLM Metal MTP retains costed copy grants" {
    var w: @import("weights.zig").Weights = undefined;
    w.mtp = @as(@import("weights.zig").Mtp, undefined);
    var e: Engine = undefined;
    e.w = &w;
    e.ep = null;
    e.dflash = null;
    const objc = @import("metal").objc;
    const no_arch = objc.msg(objc.Id, objc.class("NSObject"), "new", .{}); // facts() asks it for tensor units, no GPU
    defer objc.release(no_arch);
    e.device = .{ .id = no_arch };
    var slots: [16]slots_mod.Slot = undefined;
    var sl: slots_mod.Slots = undefined;
    sl.e = &e;
    sl.slots = &slots;
    var b: Backend = undefined;
    b.sl = &sl;
    b.costs = null;
    try lanes.shared_head_cost_check.check(b.facts());
}

test "GLM disk charge: a whole read is larger than a resident save and charged at its actual size" {
    var e: Engine = undefined;
    e.c = .{};
    var sl: slots_mod.Slots = undefined;
    sl.e = &e;
    sl.learned = null;
    var b: Backend = undefined;
    b.sl = &sl;
    const resident = Backend.snapBytes(&b, 130000);
    const whole = Backend.snapReadBytes(&b, 130000);
    try std.testing.expectEqual(@as(u64, snapshot.bytes(&e.c, 130000, false)), whole);
    try std.testing.expect(whole > resident + (2 << 30));
    var snap: snapshot.Snap = .{ .id = 1, .at = 130000, .buf = undefined, .bytes = whole };
    try std.testing.expectEqual(whole, Backend.snapCharged(&b, &snap));
    snap.bytes = @intCast(resident);
    try std.testing.expectEqual(resident, Backend.snapCharged(&b, &snap));
    try std.testing.expectEqual([2]u64{ 147619840, 2643622912 }, [2]u64{ resident, whole });
}
