//! DeepSeek-V4.1-Flash's DSpark draft head: three window-only MoE stages and a Markov-biased greedy chain.
const std = @import("std");
const mtl = @import("metal");
const Model = @import("model.zig").Model;
const st = @import("state.zig");
const wts = @import("weights.zig");
const c = @import("config.zig");
const fwd = @import("forward.zig");
const Enc = fwd.Enc;
const Buffer = mtl.Buffer;
const moe = @import("moe.zig");

const MarkovArgs = extern struct { vocab: i32, rank: i32, step: i32 };
const MarkovBatchArgs = extern struct { vocab: i32, rank: i32, step: i32, streams: i32, n_rows: i32, groups: i32 };
const StageSeg = extern struct { ring: u64, at: i32, chunks: i32 };
const StageBatchArgs = extern struct { ring: i32, window: i32, picks: i32, scale: f32, each: i32, split_chunks: i32 };
/// The draft block's filler after its first token (dspark_noise_token_id).
const noise_token: u32 = 128799;

/// The draft head's view of the rows: main_norm(main_proj(target means)), each stage's window keys to its ring.
pub fn condition(x: Enc) void {
    const s = x.s;
    const stages = &x.m.weights.stages.?;
    x.linear(stages[0].main_proj.?, s.mh, 0, s.mainx, 0, x.rows);
    x.rms(s.mainx, 0, stages[0].main_norm.?, s.mainx, 0, x.rows, c.hidden);
    for (stages, 0..) |*stage, k| {
        const a = &stage.block.attn;
        x.linear(a.wkv, s.mainx, 0, s.kv, 0, x.rows);
        if (x.segs.len > 1 and x.segs.len <= fwd.max_segs) {
            x.kvFinishBatch(s.kv, a.kv_norm, x.m.freq(c.layers + k), 0, k);
        } else for (x.segs, 0..) |g, i| { // each stream's keys to its own ring: side by side
            if (i > 0) x.with();
            x.of(g).kvFinish(s.kv, a.kv_norm, x.m.freq(c.layers + k), g.cache.stage_rings.?[k]);
        }
    }
}

/// One DSpark round from `at`: `token` and four noise rows through three stages, five Markov-biased picks to `out`.
pub fn draft(m: *Model, ds: *st.Scratch, cache: *st.Cache, token: u32, at: usize, out: *[c.draft_rows]u32, n: usize) !void {
    return draftMany(m, ds, &.{.{ .cache = cache, .token = token, .at = at, .out = out }}, n);
}

/// A stream's DSpark round: its cache (the stage rings), its pending token, the position before it, its five picks.
pub const DraftSeg = struct { cache: *st.Cache, token: u32, at: usize, out: *[c.draft_rows]u32, probs: ?*[c.draft_rows]f32 = null };

/// The streams' DSpark rounds in one command buffer: five rows a stream through the stages together (each stream's
/// stage attention on its own ring and rows), then each stream's Markov chain.
/// `n` rows a stream: the checkpoint's block of five, or `c.draft_rows` (its picks fill `out`'s first n).
pub fn draftMany(m: *Model, ds: *st.Scratch, reqs: []const DraftSeg, n: usize) !void {
    const rows = n * reqs.len;
    if (reqs.len == 0 or rows > ds.rows or (n != c.draft_block and n != c.draft_rows)) return error.DeepseekRowsExceeded;
    const stages = &(m.weights.stages orelse return error.NoDraftHead);
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const ids = ds.ids.slice(u32, rows);
    const pos = ds.pos.slice(i32, rows);
    const chain = ds.draft_ids.slice(u32, reqs.len * (n + 1));
    const row_seg = ds.row_seg.slice(u8, rows);
    for (reqs, 0..) |r, i| {
        @memset(row_seg[i * n ..][0..n], @intCast(i));
        ids[i * n] = r.token;
        for (ids[i * n + 1 ..][0 .. n - 1]) |*v| v.* = noise_token;
        for (pos[i * n ..][0..n], 0..) |*p, k| p.* = @intCast(r.at + 1 + k);
        chain[i * (n + 1)] = r.token;
    }
    for (ds.pre[0].slice(f32, rows * c.hc), 0..) |*v, i| v.* = if (i % c.hc == 0) 1 else 0;
    @memset(ds.img.slice(i32, rows), 0); // drafts are text

    var cb = m.queue.commandBuffer();
    var e = cb.compute(.concurrent);
    fwd.pending_expand = false;
    fwd.pending_topk = 0;
    fwd.clearMixes();
    // many streams' rounds in a wide engine: the stages' projections and experts on the tensor units
    const units = fwd.wide and rows >= fwd.wide_draft_rows;
    const x: Enc = .{ .ep = &e, .cbp = &cb, .m = m, .s = ds, .rows = rows, .base = reqs[0].at + 1, .units = units, .split = units and fwd.split_depth, .draft_head8 = true };
    x.pipe("ds_embed");
    x.buf(ds.ids, 0, 0);
    x.tensor(m.weights.embed, 1);
    x.buf(ds.x, 0, 2);
    x.threads(.{ c.hidden, rows, 1 }, .{ 256, 1, 1 });
    for (stages, 0..) |*stage, k| {
        const l = &stage.block;
        x.boundary(l.hc_attn, ds.pre[0], ds.pre[1], l.attn_norm);
        stageAttention(x, l, reqs, k, n);
        x.expand();
        x.boundary(l.hc_ffn, ds.pre[1], ds.pre[0], l.ffn_norm);
        try moe.moe(x, &l.moe, c.draft_topk, c.draft_experts);
        x.expand();
    }
    x.boundary(null, ds.pre[0], ds.pre[1], stages[c.stages - 1].norm.?);
    x.linear(m.weights.head, ds.normed, 0, ds.logits, 0, rows);
    // forward_head's chain: each row's logits plus the Markov bias of the token before, its argmax the next token
    const groups = (c.vocab + 255) / 256;
    if (reqs.len >= 2) {
        for (0..n) |k| {
            const ma = MarkovBatchArgs{ .vocab = c.vocab, .rank = c.markov_rank, .step = @intCast(k), .streams = @intCast(reqs.len), .n_rows = @intCast(n), .groups = @intCast(groups) };
            x.pipe("ds_markov_batch");
            x.buf(ds.logits, 0, 0);
            x.tensor(stages[c.stages - 1].markov_embed.?, 1);
            x.tensor(stages[c.stages - 1].markov_head.?, 2);
            x.buf(ds.draft_ids, 0, 3);
            x.buf(ds.markov_part, 0, 4);
            x.args(ma, 5);
            x.buf(ds.markov_sum, 0, 6);
            x.groups(.{ groups, (reqs.len + 15) / 16, 1 }, .{ 256, 1, 1 });
            x.pipe("ds_markov_pick_batch");
            x.buf(ds.markov_part, 0, 0);
            x.buf(ds.draft_ids, 0, 1);
            x.args(ma, 2);
            x.buf(ds.markov_sum, 0, 3);
            x.buf(ds.draft_probs, 0, 4);
            x.groups(.{ 1, reqs.len, 1 }, .{ 32, 1, 1 });
        }
    } else {
        for (0..n) |k| {
            x.pipe("ds_markov");
            x.buf(ds.logits, 0, 0);
            x.tensor(stages[c.stages - 1].markov_embed.?, 1);
            x.tensor(stages[c.stages - 1].markov_head.?, 2);
            x.buf(ds.draft_ids, 0, 3);
            x.buf(ds.markov_part, 0, 4);
            x.args(MarkovArgs{ .vocab = c.vocab, .rank = c.markov_rank, .step = @intCast(k) }, 5);
            x.buf(ds.markov_sum, 0, 6);
            x.groups(.{ groups, 1, 1 }, .{ 256, 1, 1 });
            x.pipe("ds_markov_pick");
            x.buf(ds.markov_part, 0, 0);
            x.buf(ds.draft_ids, 0, 1);
            x.args([2]i32{ @intCast(groups), @intCast(k) }, 2);
            x.buf(ds.markov_sum, 0, 3);
            x.buf(ds.draft_probs, 0, 4);
            x.threads(.{ 32, 1, 1 }, .{ 32, 1, 1 });
        }
    }
    e.end();
    cb.commit();
    cb.wait();
    if (cb.status() != .completed) return error.DeepseekGpuFailed;
    for (reqs, 0..) |r, i| {
        @memcpy(r.out[0..n], chain[i * (n + 1) + 1 ..][0..n]);
        if (r.probs) |p| @memcpy(p[0..n], ds.draft_probs.slice(f32, (i + 1) * 8)[i * 8 ..][0..n]);
    }
}

/// A draft stage's attention: each stream's five rows over its stage ring's window ending at its `at` and their own keys.
pub fn stageAttention(x: Enc, l: *const wts.Layer, reqs: []const DraftSeg, stage: usize, each: usize) void {
    const s = x.s;
    const a = &l.attn;
    const n = x.rows;
    const picks = if (each == c.draft_rows) s.draft_picks else s.draft_picks5; // each row's own keys: 0 .. each - 1
    const freq = x.m.freq(c.layers + stage);
    x.linearPair(a.wq_a, a.wkv, s.normed, 0, s.qr, s.kv, n);
    x.mixNow();
    x.rms(s.qr, 0, a.q_norm, s.qr, 0, n, c.q_rank);
    x.with();
    x.kvFinish(s.kv, a.kv_norm, freq, null);
    x.splitNow();
    x.linear(a.wq_b, s.qr, 0, s.q, 0, n);
    const fuse_mode = x.woAFuseMode(a.wo_a, n);
    var wo_prepped = false;
    if (x.units and reqs.len >= 2 and x.attendStageBatch(s.q, s.kv, picks, each, a.sink, s.o, freq, reqs, stage, fuse_mode)) {
        // batched NAX stage attention + fused inverse RoPE + FP8 (+ woA quant/sums)
        wo_prepped = fuse_mode >= 2;
    } else if (reqs.len >= 2 and reqs.len <= fwd.max_segs and n <= st.split_cap) {
        var segs_desc: [fwd.max_segs]StageSeg = undefined;
        var res_ids: [fwd.max_segs]mtl.objc.Id = undefined;
        var max_chunks: usize = 1;
        for (reqs, 0..) |r, i| {
            var v = x;
            v.rows = each;
            v.base = r.at + 1;
            const chunks = v.attnChunks(each, 0, @intCast(r.at));
            if (chunks > max_chunks) max_chunks = chunks;
            const ring_buf = r.cache.stage_rings.?[stage];
            segs_desc[i] = .{ .ring = ring_buf.gpuAddress(), .at = @intCast(r.at), .chunks = @intCast(chunks) };
            res_ids[i] = ring_buf.id;
        }
        const sa = StageBatchArgs{ .ring = st.ring, .window = c.window, .picks = @intCast(each), .scale = 1.0 / @sqrt(@as(f32, c.head_dim)), .each = @intCast(each), .split_chunks = st.split_chunks };
        x.ep.*.useResources(res_ids[0..reqs.len], mtl.ResourceUsage.read);
        x.pipe("ds_attend_split_batch");
        x.buf(s.q, 0, 0);
        x.buf(s.kv, 0, 1);
        x.buf(picks, 0, 2);
        x.buf(s.attn_po, 0, 3);
        x.buf(s.attn_ml, 0, 4);
        x.args(sa, 5);
        x.buf(s.pos, 0, 6);
        x.buf(freq, 0, 7);
        x.ep.*.setBytes(std.mem.sliceAsBytes(segs_desc[0..reqs.len]), 8);
        x.groups(.{ c.heads / 16, max_chunks, n }, .{ 16 * 32, 1, 1 });
        x.pipe("ds_attend_merge_batch");
        x.buf(s.attn_po, 0, 0);
        x.buf(s.attn_ml, 0, 1);
        x.tensor(a.sink, 2);
        x.buf(s.o, 0, 3);
        x.args(sa, 4);
        x.buf(s.pos, 0, 5);
        x.buf(freq, 0, 6);
        x.ep.*.setBytes(std.mem.sliceAsBytes(segs_desc[0..reqs.len]), 7);
        x.groups(.{ c.heads, n, 1 }, .{ c.head_dim, 1, 1 });
    } else for ([_]bool{ true, false }) |first| for (reqs, 0..) |r, i| {
        var v = x;
        v.rows = each;
        v.base = r.at + 1;
        v.r0 = i * each;
        v.comp_off = v.r0 * c.head_dim * 2;
        if (i > 0) x.with(); // the streams' halves side by side
        const chunks = v.attnChunks(each, 0, @intCast(r.at));
        if (first) v.attendSplit(s.q, r.cache.stage_rings.?[stage], s.kv, picks, each, chunks, @intCast(r.at), freq, true) else v.attendMerge(chunks, a.sink, s.o, freq, true);
    };
    x.woAWith(a.wo_a, n, wo_prepped);
    x.linear(a.wo_b, s.oa, 0, s.branch, 0, n);
}
