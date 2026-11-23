//! DeepSeek-V4.1-Flash's compressors and indexers: the KV sources' compressed latents and each row's picks.
const std = @import("std");
const mtl = @import("metal");
const Model = @import("model.zig").Model;
const st = @import("state.zig");
const wts = @import("weights.zig");
const c = @import("config.zig");
const fwd = @import("forward.zig");
const Enc = fwd.Enc;
const Buffer = mtl.Buffer;

const PoolArgs = extern struct { first: i32, ring: i32 };
const ScoreArgs = extern struct { rows: i32, groups: i32, ratio: i32, first_pos: i32, stride: i32 };
const KeptArgs = extern struct { rows: i32, groups: i32, ratio: i32, first_pos: i32, block: i32, kept: i32 };
const BlockArgs = extern struct { rows: i32, groups: i32, block: i32, first_pos: i32, ratio: i32, stride: i32 };
const TopkArgs = extern struct { n: i32, k: i32, stride: i32 };

/// The next dispatch of a stage: beside the stage's earlier ones (`with`), the first behind a barrier.
fn join(x: Enc, first: *bool) void {
    if (first.*) first.* = false else x.with();
}

/// A KV source's compressor: completed groups pooled or projected, normed, index keys, RoPE'd, fp4 into each cache.
/// Each step runs for every stream side by side (a stream's rows, groups and caches are its own).
pub fn compress(x: Enc, si: usize, ratio: usize, cp: wts.Compressor, ix: wts.Indexer, freq: Buffer) !void {
    const s = x.s;
    const rows = x.rows;
    if (ratio > 1) {
        x.gemv(true, cp.wkv, s.normed, 0, c.hidden, s.cproj, 0, rows, c.head_dim, c.hidden, c.head_dim);
        x.with();
        x.gemv(true, cp.wgate.?, s.normed, 0, c.hidden, s.cscore, 0, rows, c.head_dim, c.hidden, c.head_dim);
    } else {
        x.gemv(false, cp.wkv, s.normed, 0, c.hidden, s.latent, 0, rows, c.head_dim, c.hidden, c.head_dim);
    }
    const hd = c.head_dim * 2;
    const kd = c.index_dim * 2;
    // each stream's completed groups: [first, end), their positions and indices for the kernels
    var spans: [fwd.max_segs][2]usize = undefined;
    for (x.segs, spans[0..x.segs.len]) |g, *span| {
        const v = x.of(g);
        span.* = fwd.completed(v.base, v.rows, ratio);
        if (span[1] > g.cache.sources[si].groups) return error.DeepseekCacheFull;
        const n = span[1] - span[0];
        for (s.gpos[si].slice(i32, v.r0 + n)[v.r0..], s.gidx[si].slice(i32, v.r0 + n)[v.r0..], 0..) |*p, *gi, j| {
            gi.* = @intCast(span[0] + j);
            p.* = @intCast((span[0] + j) * ratio);
        }
    }
    var first = true;
    if (ratio > 1) {
        for (x.segs) |g| {
            const v = x.of(g);
            join(x, &first);
            v.putF32(s.cproj, s.pos, g.cache.proj_kv[si].?, v.rows, c.head_dim, st.ring);
            x.with();
            v.putF32(s.cscore, s.pos, g.cache.proj_score[si].?, v.rows, c.head_dim, st.ring);
        }
        first = true;
        for (x.segs, spans[0..x.segs.len]) |g, span| {
            const n = span[1] - span[0];
            if (n == 0) continue;
            const v = x.of(g);
            v.pipe("ds_pool2");
            v.buf(g.cache.proj_kv[si].?, 0, 0);
            v.buf(g.cache.proj_score[si].?, 0, 1);
            v.at(s.latent, hd, 2);
            v.args(PoolArgs{ .first = @intCast(span[0]), .ring = st.ring }, 3);
            join(x, &first);
            v.threads(.{ c.head_dim, n, 1 }, .{ 256, 1, 1 });
        }
    }
    // a step for every stream with groups to finish, side by side: `step` 0 .. 5
    for (0..6) |step| {
        first = true;
        for (x.segs, spans[0..x.segs.len]) |g, span| {
            const n = span[1] - span[0];
            if (n == 0) continue;
            const v = x.of(g);
            const src = &g.cache.sources[si];
            switch (step) {
                0 => {
                    join(x, &first);
                    v.rms(s.latent, v.r0 * hd, cp.norm, s.latent, v.r0 * hd, n, c.head_dim);
                },
                // index keys: k_norm(wk(latent)), RoPE'd at the group's first position, fp4 with e8m0 scales a 32
                1 => {
                    join(x, &first);
                    v.gemv(false, ix.wk.?, s.latent, v.r0 * hd, c.head_dim, s.ik, v.r0 * kd, n, c.index_dim, c.head_dim, c.index_dim);
                },
                // the latents (their keys taken): RoPE'd at the same position, fp4 with e4m3 scales a 16
                2 => {
                    join(x, &first);
                    v.rms(s.ik, v.r0 * kd, ix.k_norm.?, s.ik, v.r0 * kd, n, c.index_dim);
                    x.with();
                    v.rope(s.latent, n, 1, c.head_dim, s.gpos[si], freq, false);
                },
                3 => {
                    join(x, &first);
                    v.rope(s.ik, n, 1, c.index_dim, s.gpos[si], freq, false);
                    x.with();
                    v.fp4(s.latent, n, c.head_dim, true);
                },
                4 => {
                    join(x, &first);
                    v.fp4(s.ik, n, c.index_dim, false);
                    x.with();
                    v.put(s.latent, s.gidx[si], src.latents, n, c.head_dim, 0);
                },
                else => {
                    join(x, &first);
                    v.put(s.ik, s.gidx[si], src.keys, n, c.index_dim, 0);
                },
            }
        }
    }
}

/// An index source's picks: scores over visible keys, each row's 512 best in key order. Several streams' windows
/// take each step side by side, each stream's scores in its own stretch of the buffer; rows that do not fit together
/// (a prompt chunk's) go in slices.
pub fn index(x: Enc, si: usize, layer: usize, ratio: usize, ix: wts.Indexer, freq: Buffer) !void {
    const s = x.s;
    const rows = x.rows;
    x.linear(ix.wq_b, s.qr, 0, s.iq, 0, rows);
    x.with();
    x.gemv(false, ix.weights_proj, s.normed, 0, c.hidden, s.iw, 0, rows, c.index_heads, c.hidden, c.index_heads);
    x.rope(s.iq, rows, c.index_heads, c.index_dim, s.pos, freq, false);
    x.with();
    x.pipe("ds_scale");
    x.buf(s.iw, 0, 0);
    x.args(@as(f32, 1.0 / @sqrt(@as(f32, c.index_dim)) * (1.0 / @sqrt(@as(f32, c.index_heads)))), 1);
    x.threads(.{ rows * c.index_heads, 1, 1 }, .{ 256, 1, 1 });
    x.fp4(s.iq, rows, c.index_heads * c.index_dim, false);
    // each stream's stretch of the scores (bf16 [rows, keys]) and of the block maxima (f32 [rows, keys / 8 + 1])
    var at: [fwd.max_segs][2]usize = undefined;
    var scores: usize = 0;
    var blocks: usize = 0;
    for (x.segs, at[0..x.segs.len]) |g, *o| {
        const v = x.of(g);
        const groups = (v.base + v.rows) / ratio;
        const keys = if (layer > c.candidate_source) c.candidate_blocks * c.candidate_block else groups;
        o.* = .{ scores, blocks };
        scores += std.mem.alignForward(usize, v.rows * keys * 2, 16);
        blocks += std.mem.alignForward(usize, v.rows * (keys / c.candidate_block + 1) * 4, 16);
    }
    if (x.segs.len < 2 or scores > s.score_bytes or blocks > s.blocks.length()) {
        for (x.segs) |g| {
            for (0..steps) |step| {
                var first = true;
                indexOne(x.of(g), &g.cache.sources[si], layer, ratio, .{ 0, 0 }, step, null, &first);
            }
        }
        return;
    }
    for (0..steps) |step| {
        var first = true;
        for (x.segs, at[0..x.segs.len]) |g, o| indexOne(x.of(g), &g.cache.sources[si], layer, ratio, o, step, x, &first);
    }
}

/// The steps a stream's picks take at most (`indexOne`'s `step`).
const steps = 3;

/// One step of a stream's picks, its scores and block maxima from bytes `at` of their buffers. `whole`: the stream's
/// rows at once, beside the other streams' step (`first`: none encoded yet); null: in slices that fit, every step.
fn indexOne(x: Enc, src: *const st.Source, layer: usize, ratio: usize, at: [2]usize, step: usize, whole: ?Enc, first: *bool) void {
    const s = x.s;
    const rows = x.rows;
    const groups = (x.base + rows) / ratio;
    if (groups == 0) {
        if (step != 0) return;
        x.pipe("ds_topk_bf");
        x.buf(s.scores, at[0], 0);
        x.at(s.picks, st.picks * 4, 1);
        x.args(TopkArgs{ .n = 0, .k = st.picks, .stride = 1 }, 2);
        if (whole) |w| join(w, first);
        x.groups(.{ rows, 1, 1 }, .{ 1024, 1, 1 });
        return;
    }
    if (layer > c.candidate_source) return indexKept(x, src, groups, ratio, at, step, whole, first);
    std.debug.assert(s.score_bytes > 0);
    if (whole == null and step != 0) return; // in slices: every step of a slice at step 0
    const slice = if (whole != null) rows else @max(1, @min(rows, s.score_bytes / 2 / groups));
    var r0: usize = 0;
    while (r0 < rows) : (r0 += slice) {
        const n = @min(slice, rows - r0);
        const r = x.r0 + r0;
        const nb = (groups + c.candidate_block - 1) / c.candidate_block;
        if (whole == null or step == 0) {
            const tile: [2]usize = if (n == 1) .{ 1, 8 } else .{ 2, 16 };
            // a lone stream's prompt chunk: 64-row by 64-key tiles on the tensor units (the dot's fp32 order is the op's)
            const nax: ?mtl.Pipeline = if (fwd.index_nax and x.units and n >= fwd.nax_rows) x.m.kernels.index_nax else null;
            if (nax) |p| {
                x.skipAs("ds_index_scores_nax");
                x.ep.*.setPipeline(p);
            } else if (n == 1) x.pipe("ds_index_scores_1x8") else x.pipe("ds_index_scores_2x16");
            x.buf(s.iq, r * c.index_heads * c.index_dim * 2, 0);
            x.buf(s.iw, r * c.index_heads * 2, 1);
            x.buf(src.keys, 0, 2);
            x.buf(s.scores, at[0], 3);
            x.args(ScoreArgs{ .rows = @intCast(n), .groups = @intCast(groups), .ratio = @intCast(ratio), .first_pos = @intCast(x.base + r0), .stride = @intCast(groups) }, 4);
            if (whole) |w| join(w, first);
            if (nax != null) {
                x.groups(.{ (groups + 63) / 64, (n + 63) / 64, 1 }, .{ 128, 1, 1 });
            } else {
                const row_tiles = (n + tile[0] - 1) / tile[0];
                x.threads(.{ row_tiles * 32, (groups + tile[1] - 1) / tile[1], 1 }, .{ @as(usize, @min(row_tiles, 8)) * 32, 1, 1 });
            }
        }
        if (layer == c.candidate_source and (whole == null or step == 1)) {
            x.pipe("ds_block_max");
            x.buf(s.scores, at[0], 0);
            x.buf(s.blocks, at[1], 1);
            x.args(BlockArgs{ .rows = @intCast(n), .groups = @intCast(groups), .block = c.candidate_block, .first_pos = @intCast(x.base + r0), .ratio = @intCast(ratio), .stride = @intCast(groups) }, 2);
            if (whole) |w| join(w, first);
            x.threads(.{ nb, n, 1 }, .{ @min(nb, 256), 1, 1 });
        }
        if (layer == c.candidate_source and (whole == null or step == 2)) {
            x.pipe("ds_topk");
            x.buf(s.blocks, at[1], 0);
            x.buf(s.keep, r * c.candidate_blocks * 4, 1);
            x.args(TopkArgs{ .n = @intCast(nb), .k = c.candidate_blocks, .stride = @intCast(nb) }, 2);
            if (whole) |w| join(w, first);
            x.groups(.{ n, 1, 1 }, .{ 1024, 1, 1 });
        }
        if (whole == null or step == 1) {
            x.pipe("ds_topk_bf");
            x.buf(s.scores, at[0], 0);
            x.buf(s.picks, r * st.picks * 4, 1);
            x.args(TopkArgs{ .n = @intCast(groups), .k = st.picks, .stride = @intCast(groups) }, 2);
            if (whole) |w| join(w, first);
            x.groups(.{ n, 1, 1 }, .{ 1024, 1, 1 });
        }
    }
}

/// Indexers after layer 20 score only its candidate blocks, in key order: the top-k equals the masked scan's.
/// `at`, `step`, `whole` and `first` as `indexOne`'s.
fn indexKept(x: Enc, src: *const st.Source, groups: usize, ratio: usize, at: [2]usize, step: usize, whole: ?Enc, first: *bool) void {
    comptime std.debug.assert(c.candidate_block == 8); // ds_index_scores_kept's block
    const s = x.s;
    const slots = c.candidate_blocks * c.candidate_block;
    std.debug.assert(s.score_bytes > 0);
    if (whole == null and step != 0) return; // in slices: every step of a slice at step 0
    const slice = if (whole != null) x.rows else @max(1, @min(x.rows, s.score_bytes / 2 / slots));
    var r0: usize = 0;
    while (r0 < x.rows) : (r0 += slice) {
        const n = @min(slice, x.rows - r0);
        const r = x.r0 + r0;
        const args = KeptArgs{ .rows = @intCast(n), .groups = @intCast(groups), .ratio = @intCast(ratio), .first_pos = @intCast(x.base + r0), .block = c.candidate_block, .kept = c.candidate_blocks };
        if (whole == null or step == 0) {
            x.pipe("ds_index_scores_kept");
            x.buf(s.iq, r * c.index_heads * c.index_dim * 2, 0);
            x.buf(s.iw, r * c.index_heads * 2, 1);
            x.buf(src.keys, 0, 2);
            x.buf(s.scores, at[0], 3);
            x.buf(s.keep, (r + x.keep0) * c.candidate_blocks * 4, 4);
            x.args(args, 5);
            if (whole) |w| join(w, first);
            x.threads(.{ c.candidate_blocks * 32, n, 1 }, .{ 256, 1, 1 }); // a simdgroup a candidate block (8 keys)
        }
        if (whole == null or step == 1) {
            x.pipe("ds_topk_bf");
            x.buf(s.scores, at[0], 0);
            x.buf(s.picks, r * st.picks * 4, 1);
            x.args(TopkArgs{ .n = @intCast(slots), .k = st.picks, .stride = @intCast(slots) }, 2);
            if (whole) |w| join(w, first);
            x.groups(.{ n, 1, 1 }, .{ 1024, 1, 1 });
        }
        if (whole == null or step == 2) {
            x.pipe("ds_kept_keys");
            x.buf(s.picks, r * st.picks * 4, 0);
            x.buf(s.keep, (r + x.keep0) * c.candidate_blocks * 4, 1);
            x.args(args, 2);
            if (whole) |w| join(w, first);
            x.threads(.{ st.picks, n, 1 }, .{ 256, 1, 1 });
        }
    }
}
