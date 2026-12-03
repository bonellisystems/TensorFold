//! A DeepSeek-V4.1 block over a forward's rows: engram, attention (each stream's on its own rows), then the MoE.
const std = @import("std");
const st = @import("state.zig");
const wts = @import("weights.zig");
const c = @import("config.zig");
const idx = @import("index.zig");
const ffn = @import("moe.zig");
const loop = @import("loop.zig");
const Enc = @import("forward.zig").Enc;

const EngramArgs = extern struct { eps: f32 };

/// One block: the engram lookup (layers 1 and 14), attention and the MoE, each between its boundaries.
pub fn block(x: Enc, i: usize, l: *const wts.Layer) !void {
    const s = x.s;
    if (@import("forward.zig").capture) |cap| cap.layer = i;
    if (l.engram) |eg| {
        x.flush();
        x.linear(eg.wkv, s.engram_rows[s.engram_set][c.engramIndex(i).?], 0, s.engram_kv, 0, x.rows);
        x.pipe("ds_engram");
        x.buf(s.x, 0, 0);
        x.buf(s.engram_kv, 0, 1);
        x.tensor(eg.q_weight, 2);
        x.tensor(eg.k_weight, 3);
        x.args(EngramArgs{ .eps = c.norm_eps }, 4);
        x.buf(s.img, 0, 5);
        x.groups(.{ c.hc, x.rows, 1 }, .{ 256, 1, 1 });
        try x.cut(8);
    }
    x.boundary(l.hc_attn, s.pre[0], s.pre[1], l.attn_norm);
    try x.cut(0);
    try attention(x, i, l);
    x.expand();
    x.boundary(l.hc_ffn, s.pre[1], s.pre[0], l.ffn_norm);
    try x.cut(0);
    try ffn.moe(x, &l.moe, c.topk, c.experts);
    x.expand();
}

fn attention(x: Enc, layer: usize, l: *const wts.Layer) !void {
    const s = x.s;
    const m = x.m;
    const rows = x.rows;
    const a = &l.attn;
    const freq = m.freq(layer);
    const big_win = x.segs.len == 1 and rows > st.max_rows;
    const win_ring: usize = if (big_win) st.prefill_ring else st.ring;
    // q = wq_b(q_norm(wq_a(x))) and the window key kv_norm(wkv(x)) into the ring, the two chains side by side
    x.linearPair(a.wq_a, a.wkv, s.normed, 0, s.qr, s.kv, rows);
    x.mixNow(); // the boundary's mixes beside the projections, their split beside the norms
    if (big_win and x.segs[0].cache.len > 0) {
        const g = x.segs[0];
        const prev = @min(g.cache.len, c.window);
        x.with();
        x.copyRing(g.cache.windowFor(layer, x.loop_pass), s.prefill_win, g.cache.len - prev, prev, st.ring, st.prefill_ring);
    }
    if (x.lora) |lr| {
        x.with();
        loop.loraA(x, lr.wq_a, s.normed, 0, rows, c.hidden, c.q_rank, 1);
        x.with();
        loop.loraA(x, lr.wkv, s.normed, 1, rows, c.hidden, c.head_dim, 1);
        loop.loraBAdd(x, lr.wq_a, 0, s.qr, rows, c.hidden, c.q_rank, 1, x.lora_scale);
        x.with();
        loop.loraBAdd(x, lr.wkv, 1, s.kv, rows, c.hidden, c.head_dim, 1, x.lora_scale);
    }
    x.rms(s.qr, 0, a.q_norm, s.qr, 0, rows, c.q_rank);
    if (x.segs.len > 1 and x.segs.len <= @import("forward.zig").max_segs) {
        x.with();
        x.kvFinishBatch(s.kv, a.kv_norm, freq, layer, null);
    } else for (x.segs) |g| { // each stream's keys to its own ring: side by side
        x.with();
        const win_buf = if (big_win) s.prefill_win else g.cache.windowFor(layer, x.loop_pass);
        x.of(g).kvFinishRing(s.kv, a.kv_norm, freq, win_buf, win_ring);
    }
    x.splitNow();
    x.linear(a.wq_b, s.qr, 0, s.q, 0, rows);
    if (x.lora) |lr| {
        x.with();
        loop.loraA(x, lr.wq_b, s.qr, 0, rows, c.q_rank, c.heads * c.head_dim, 1);
        loop.loraBAdd(x, lr.wq_b, 0, s.q, rows, c.q_rank, c.heads * c.head_dim, 1, x.lora_scale);
    }
    if (big_win) {
        const g = x.segs[0];
        const save_n = @min(rows, c.window);
        x.with();
        x.copyRing(s.prefill_win, g.cache.windowFor(layer, x.loop_pass), g.cache.len + rows - save_n, save_n, st.prefill_ring, st.ring);
    }
    try x.cut(1);

    const ratio: usize = c.ratios[layer];
    const si: ?usize = if (ratio == 0) null else std.mem.indexOfScalar(usize, &c.kv_sources, c.kvSource(layer).?).?;
    if (si) |k| {
        if (a.compressor) |cp| try idx.compress(x, k, ratio, cp, a.indexer.?, freq);
        if (a.indexer) |ix| try idx.index(x, k, layer, ratio, ix, freq);
        if (m.weights.dfly2 != null and x.capture_dfly_picks) if (c.dflyTargetIndex(layer)) |di| {
            // Capture target layer [28, 32, 36] sparse top-512 picks for DFly2-B6 (zero extra indexing!).
            if (x.capture_last_only) {
                var row_ids: [@import("forward.zig").max_segs]i32 = undefined;
                for (x.segs, 0..) |g, seg_i| row_ids[seg_i] = @intCast(g.r0 + g.tokens.len - 1);
                x.pipe("ds_dfly_save_picks");
                x.buf(s.picks, 0, 0);
                x.ep.*.setBytes(std.mem.sliceAsBytes(row_ids[0..x.segs.len]), 1);
                x.buf(s.dfly_picks_win[di], 0, 2);
                x.threads(.{ st.picks, x.segs.len, 1 }, .{ 256, 1, 1 });
            } else if (rows <= s.logit_rows) {
                x.pipe("ds_copy_rows");
                x.buf(s.picks, 0, 0);
                x.buf(s.dfly_picks_win[di], 0, 1);
                x.args(@as(i32, st.picks * 2), 2);
                x.threads(.{ st.picks * 2, rows, 1 }, .{ 256, 1, 1 });
            }
        };
    }
    try x.cut(2);
    // sparse attention over each stream's window and picks, then the output's RoPE taken back
    const picks: usize = if (si != null) st.picks else 0;
    const apart = x.segs.len > 1 and for (x.segs) |g| {
        if (!x.of(g).splitApart()) break false;
    } else true;
    const fuse_mode = x.woAFuseMode(a.wo_a, rows);
    var wo_prepped = false;
    if (x.units and x.segs.len > 1) {
        // a wide shared forward: all streams in one batched NAX dispatch with fused fwd Q-RoPE + inv O-RoPE + FP8 (+ woA quant/sums)
        if (x.attendTensorBatch(s.q, s.picks, picks, a.sink, s.o, freq, layer, si, @max(fuse_mode, 1))) {
            wo_prepped = fuse_mode >= 2;
        } else {
            x.rope(s.q, rows, c.heads, c.head_dim, s.pos, freq, false);
            for (x.segs, 0..) |g, i| {
                const win_buf = g.cache.windowFor(layer, x.loop_pass);
                const comp = if (si) |k| g.cache.sources[k].latents else win_buf;
                if (i > 0) x.with();
                x.of(g).attendTensor(s.q, win_buf, comp, s.picks, picks, a.sink, s.o, freq);
            }
            x.rope(s.o, rows, c.heads, c.head_dim, s.pos, freq, true);
            x.fp8(s.o, rows, c.heads * c.head_dim);
        }
    } else if (apart) {
        // several streams: their halves side by side, each stream's partials at its own scratch rows
        for (x.segs, 0..) |g, i| {
            const win_buf = g.cache.windowFor(layer, x.loop_pass);
            const comp = if (si) |k| g.cache.sources[k].latents else win_buf;
            if (i > 0) x.with();
            x.of(g).attendSplit(s.q, win_buf, comp, s.picks, picks, x.of(g).attnChunks(picks, ratio, -1), -1, freq, true);
        }
        for (x.segs, 0..) |g, i| {
            if (i > 0) x.with();
            x.of(g).attendMerge(x.of(g).attnChunks(picks, ratio, -1), a.sink, s.o, freq, true);
        }
    } else for (x.segs) |g| {
        const win_buf = if (big_win) s.prefill_win else g.cache.windowFor(layer, x.loop_pass);
        const comp = if (si) |k| g.cache.sources[k].latents else win_buf; // unread without picks
        const fm: u8 = if (x.segs.len == 1) fuse_mode else 1;
        if (x.of(g).attendRing(s.q, win_buf, win_ring, comp, s.picks, picks, ratio, a.sink, s.o, -1, freq, fm)) wo_prepped = true;
    }
    try x.cut(3);
    // the grouped low-rank output: block-diagonal wo_a, wo_b
    x.woAWith(a.wo_a, rows, wo_prepped);
    if (x.lora) |lr| {
        x.with();
        loop.loraA(x, lr.wo_a, s.o, 0, rows, c.group_in, c.o_rank, c.o_groups);
        loop.loraBAdd(x, lr.wo_a, 0, s.oa, rows, c.group_in, c.o_rank, c.o_groups, x.lora_scale);
    }
    x.linear(a.wo_b, s.oa, 0, s.branch, 0, rows);
    if (x.lora) |lr| {
        x.with();
        loop.loraA(x, lr.wo_b, s.oa, 0, rows, c.o_groups * c.o_rank, c.hidden, 1);
        loop.loraBAdd(x, lr.wo_b, 0, s.branch, rows, c.o_groups * c.o_rank, c.hidden, 1, x.lora_scale);
    }
    try x.cut(4);
}
