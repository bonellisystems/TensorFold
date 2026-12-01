//! The 27B lane backend's drafts: each drafting slot's tree, up to eight in one drafter pass, and the held trees.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const q = tf.qwen27;
const lanes = tf.lanes;
const be = lanes.backend;
const lb = @import("qwen27_lanes.zig");
const draft_block = @import("qwen27_draft_block.zig");
const Metal = lb.Metal;
const Tree = q.dflash.selector.Tree;
const Proposal = q.dflash.runtime_model.Model.Proposal;

/// The target draw's keyed Gumbel noise for a token at a position (lanes.sampling.sample), finite for the selector.
pub const Draw = struct {
    seed: u64,
    pub fn noise(d: *Draw) q.dflash.selector.Noise {
        return .{ .ptr = d, .draw = draw };
    }
    fn draw(ptr: *anyopaque, position: u64, token: u32) anyerror!f64 {
        const d: *const Draw = @ptrCast(@alignCast(ptr));
        return -@log(-@log(@min(lanes.sampling.uniform(d.seed, position, token), 1.0 - 0x1p-53)));
    }
};

/// A shared round reads each node's chance from its tree's scores, so only a lone stream's tree takes the noise.
pub fn followsDraw(lone: bool, s: *const lanes.Stream) bool {
    return lone and s.sampling != null;
}

/// Only slots that currently draft compete for rows in the next shared allocation.
fn live(b: *const Metal) usize {
    var n: usize = 0;
    for (b.owners[0..b.runner.slots]) |owner| n += @intFromBool(owner != null);
    return n;
}

pub fn capacityFn(ptr: *anyopaque, s: *lanes.Stream) u32 {
    const b = Metal.self(ptr);
    const slot = b.slotOf(s) orelse return 0;
    return if (b.draftsOwn(slot)) @import("qwen27_window.zig").proposal(b.window, b.copies, b.nodes, b.window + 1, live(b) == 1) else 0;
}

/// Each drafting slot proposes its next tree, grouped by depth into row-capped drafter passes; a shared round's kept taps gathered once.
pub fn draftFn(ptr: *anyopaque, requests: []const be.DraftRequest) anyerror!void {
    const b = Metal.self(ptr);
    errdefer mtl.pass_metrics.end();
    @import("qwen27_slots.zig").promoteDue(b); // a stream moves into a freed slot 0 before it drafts
    const max_collect = q.dflash.execution.max_batch;
    var batch: [max_collect]Proposal = undefined;
    var owners: [max_collect]u32 = undefined;
    var draws: [max_collect]Draw = undefined;
    var n: usize = 0;
    const lone = live(b) == 1;
    var costs: [lb.max_rows]f64 = undefined;
    if (lone) {
        if (b.timed < b.window) return error.UntimedDraftWindow;
        for (costs[0..b.window], b.costs[0..b.window]) |*ms, cost| ms.* = cost.ms;
    }
    if (b.count > 1) {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        try absorbEarlyBatch(b, requests);
    }
    for (requests) |r| {
        const slot = try b.slotFor(r.stream);
        if (!b.draftsOwn(slot)) continue;
        if (r.depth == 0) {
            b.dropTreeOf(slot);
            continue;
        }
        const g = &b.draft.?.generation;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        if (b.count <= 1) try b.settleRound();
        if (requests.len == 1) mtl.pass_metrics.begin(b.pass_profile, "lanes", b.window, mtl.clock.seconds);
        b.dropTreeOf(slot);
        const stands = b.runner.offsets[slot] + b.early[slot];
        if ((if (slot == 0) g.draft.committed_end else b.contexts[slot].?.committed_end) != stands) return error.BadDraftPosition;
        const room = b.runner.capacity - stands;
        if (r.depth == 0 or room < 2) continue;
        const pending = if (r.rows != null) r.follow[r.follow.len - 1] else try b.value(r.first orelse return error.NoFirstToken);
        const nodes = @import("qwen27_window.zig").proposal(b.window, b.copies, r.depth, @intCast(room), lone);
        if (b.draft_block.enabled) try g.draft.setTreeBlock(if (lone and slot == 0) b.draft_block.rows(@intFromPtr(r.stream)) else draft_block.wide);
        if (slot == 0) if (g.proposer) |p| {
            b.trees[0] = try p.call(p.ptr, pending, nodes);
            continue;
        };
        batch[n] = .{ .context = if (slot == 0) null else b.contexts[slot].?, .pending = pending, .nodes = nodes, .costs = if (lone) costs[0..b.window] else &.{}, .overhead_ms = if (lone) @max(0, r.stream.tree_over orelse r.stream.round_over orelse 0) else 0, .defer_price = lone };
        // a lone sampled stream's tree ranks its candidates as the target's keyed race will draw them
        if (r.position == stands + 1 and followsDraw(lone, r.stream)) {
            const x = r.stream.sampling.?;
            draws[n] = .{ .seed = x.seed };
            batch[n].noise = draws[n].noise();
            batch[n].temperature = x.temperature;
        }
        owners[n] = slot;
        n += 1;
        if (n == batch.len) {
            try proposeGrouped(b, batch[0..n], owners[0..n]);
            n = 0;
        }
    }
    if (n > 0) try proposeGrouped(b, batch[0..n], owners[0..n]);
    for (requests) |r| {
        const slot = b.slotOf(r.stream) orelse continue;
        if (b.trees[slot]) |*t| {
            const opening = if (r.rows == null) try b.value(r.first orelse return error.NoFirstToken) else null;
            try @import("qwen27_masks.zig").prune(b.gpa, r.stream.grammar, opening, t);
        }
    }
}

/// Group proposals by requested depth so shallow streams never get padded up to a deep stream's block,
/// while keeping every drafter pass within 32 streams and 256 total draft rows (100% bit-exact).
fn proposeGrouped(b: *Metal, batch: []const Proposal, owners: []const u32) !void {
    if (batch.len <= 1) return proposeAll(b, batch, owners);
    const max_collect = q.dflash.execution.max_batch;
    const max_pass_streams: usize = max_collect;
    const max_pass_rows: usize = 256;
    const tree_block = b.draft.?.generation.draft.tree_block;
    var order: [max_collect]usize = undefined;
    for (0..batch.len) |i| order[i] = i;
    // Insertion sort indices by requested nodes ascending (small n <= 64, preserves Draws pointer stability)
    var i: usize = 1;
    while (i < batch.len) : (i += 1) {
        const idx = order[i];
        const key = batch[idx].nodes;
        var j = i;
        while (j > 0 and batch[order[j - 1]].nodes > key) : (j -= 1) {
            order[j] = order[j - 1];
        }
        order[j] = idx;
    }
    var sorted_batch: [max_collect]Proposal = undefined;
    var sorted_owners: [max_collect]u32 = undefined;
    for (0..batch.len) |k| {
        sorted_batch[k] = batch[order[k]];
        sorted_owners[k] = owners[order[k]];
    }
    var start: usize = 0;
    while (start < batch.len) {
        var end = start + 1;
        var cur_block: usize = @min(tree_block, sorted_batch[start].nodes + 1);
        while (end < batch.len) {
            const count = end - start;
            if (count >= max_pass_streams) break;
            const next_block: usize = @min(tree_block, sorted_batch[end].nodes + 1);
            if ((count + 1) * next_block > max_pass_rows) break;
            if (count >= 4 and next_block >= cur_block * 2 and count * (next_block - cur_block) >= 64) break;
            cur_block = next_block;
            end += 1;
        }
        try proposeAll(b, sorted_batch[start..end], sorted_owners[start..end]);
        start = end;
    }
}

/// The batch's trees: a stream alone takes its own pass (slot 0's fused absorb and block); several share one.
fn proposeAll(b: *Metal, batch: []const Proposal, owners: []const u32) !void {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const m = b.draft.?.generation.draft;
    if (batch.len == 1) {
        const p = batch[0];
        const x = p.context orelse {
            b.trees[owners[0]] = try m.proposeOptions(p.pending, q.dflash.runtime_model.Model.selection(p));
            return;
        };
        // the shared drafter takes the slot's context for one proposal, then hands it back
        try m.swap(x);
        const tree = m.proposeOptions(p.pending, q.dflash.runtime_model.Model.selection(p));
        m.swap(x) catch {
            m.backend.failed = true; // slot 0's context is parked in this slot's: recovery resets both
            return error.DraftContextSwap;
        };
        b.trees[owners[0]] = try tree;
        return;
    }
    var trees: [q.dflash.execution.max_batch]Tree = undefined;
    try m.proposeBatch(batch, trees[0..batch.len]);
    for (owners, trees[0..batch.len]) |slot, t| b.trees[slot] = t;
}

/// All drafting slots' kept rows of a shared round's verify, gathered in one GPU commit before the keep.
fn absorbEarlyBatch(b: *Metal, requests: []const be.DraftRequest) !void {
    const Span = struct { slot: u32, first: usize, count: usize };
    var spans: [lb.max_streams]Span = undefined;
    var n_spans: usize = 0;
    var total: usize = 0;
    const kept = b.kept.slice(u32, lb.batch_rows);
    for (requests) |r| {
        const slot = try b.slotFor(r.stream);
        if (!b.draftsOwn(slot) or r.depth == 0) continue;
        if (b.early[slot] > 0) return error.AbsorbedTwice;
        const path = r.rows orelse return error.NoKeptRows;
        const w = std.mem.indexOfScalar(u32, b.windows[0..b.count], slot) orelse return error.UnknownStream;
        const first = b.round.?.firsts[w];
        if (total + path.len > lb.batch_rows) return error.BadTapGather;
        for (kept[total..][0..path.len], path) |*x, row| x.* = first + row;
        spans[n_spans] = .{ .slot = slot, .first = total, .count = path.len };
        n_spans += 1;
        total += path.len;
    }
    if (total == 0) return;
    const r = b.runner;
    const cb = r.model.queue.commandBuffer();
    const e = cb.compute(.serial);
    try r.taps.accepted(r.model.glue, e, kept[0..total], .{ .buffer = b.kept }, .{ .buffer = b.gathered_taps.? });
    e.end();
    cb.commit();
    cb.wait();
    if (q.decode_round.gpuFailed(cb, "a taps gather")) return error.DraftTapGpuFailure;
    const stride = b.draft.?.model.ring().stride;
    for (spans[0..n_spans]) |sp| {
        if (sp.count > 0) try b.ringOf(sp.slot).?.absorb(b.gathered_taps.?, sp.first * stride, @intCast(sp.count));
        b.early[sp.slot] = sp.count;
    }
}

/// Each held node's chance of landing: its own given its parent (e^own as the prior) times its parent's.
pub fn probabilitiesFn(ptr: *anyopaque, s: *lanes.Stream, out: []f64) anyerror!bool {
    const b = Metal.self(ptr);
    const slot = b.slotOf(s) orelse return false;
    const t = b.trees[slot] orelse return false;
    if (out.len > t.scores.len) return false;
    for (out, t.parents[0..out.len], 0..) |*p, parent, i| {
        p.* = b.landing.chanceFor(s.shared_round, s.sampling != null, Metal.local(t, i)) * (if (parent >= 0) out[@intCast(parent)] else 1);
    }
    return true;
}

/// A slot's held tree as host tokens; a slot that does not draft holds none (its windows verify copies or one row).
pub fn treeFn(ptr: *anyopaque, s: *lanes.Stream, gpa: std.mem.Allocator) anyerror!?lanes.stream.Held {
    const b = Metal.self(ptr);
    const slot = b.slotOf(s) orelse return null;
    const t = b.trees[slot] orelse return .{ .count = 0, .tokens = try gpa.alloc(u32, 0) };
    const tokens = try gpa.dupe(u32, t.tokens);
    errdefer gpa.free(tokens);
    return .{ .count = @intCast(t.tokens.len), .tokens = tokens, .parents = try gpa.dupe(i32, t.parents) };
}

/// Streams that draft their own trees in shared rounds, while no more are live (TF_Q27_DRAFT_SLOTS; default 32).
pub fn draftSlots() !u32 {
    return std.math.clamp(try @import("sys").environment.read(u32, "TF_Q27_DRAFT_SLOTS", 32), 1, q.attention_plan.max_streams);
}
