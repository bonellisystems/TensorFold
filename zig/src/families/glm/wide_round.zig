//! Wide shared rounds (m5): many streams' one-row windows in one forward on the prompt chunk's tensor-unit matmuls.
//! A decode window reads every weight a row (4.1 ms a row on an M5 Ultra); a prompt chunk reads them once for all its
//! rows (about 95 ms + 0.74 ms a row). Here the chunk's products take a round's rows together, and what belongs to one
//! stream (its KDA step, its MLA cache writes, key list and attention) runs a stream at a time on its own caches.
const std = @import("std");
const mtl = @import("metal");
const st = @import("state.zig");
const fwd = @import("forward.zig");
const pm = @import("prompt.zig");
const wts = @import("weights.zig");
const draw = @import("draw_rule.zig");
const wide = @import("wide.zig");
const Ref = wts.Ref;
const bind = fwd.bind;
const size = fwd.size;

/// TF_GLM_WIDE_SKIP: per-stream stages left out of a round, to time them (the text is then wrong): 1 the KDA steps,
/// 2 the MLA cache writes, 4 the key lists, 8 the attention.
pub var skip: u32 = 0;
/// TF_GLM_WIDE_TWICE: stages run twice (the same outputs written again), to time them with the text unchanged: 1 the
/// KDA steps, 2 the MLA cache writes, 4 the key lists, 8 the attention, 16 the MoE blocks, 32 the dense MLPs, 64 the
/// LM head, 128 the MLA projections, 256 the KDA projections.
pub var twice: u32 = 0;
fn times(bit: u32) usize {
    return if (twice & bit != 0) 2 else 1;
}

/// A wide round's rows at most (a stream each).
pub const max_rows = 256;

/// A wide round's own buffers: its tokens, its logits and its picks, a row a stream.
pub const Bufs = struct {
    ids: Ref, // u32 [rows]
    logits: Ref, // bf16 [rows, vocab]
    picks: Ref, // u32 [rows]
    part: Ref, // fp32 [rows, blocks, heads, rank], then each (row, block, head)'s max and sum: the attention's blocks
    kmeta: Ref, // u32 [KDA layers, rows, 4]: each row's stream for the KDA launch (glm_kda_streams' META)
    home: ?Ref = null, // the buffer every slot's KDA state is carved from
    kda_pipe: ?mtl.Pipeline = null, // glm_kda_streams
    meta: Ref, // i32 [rows, 4]: each row's stream for the attention: its first key row, its keys, its position
    rows: u32,
};

/// The keys a threadgroup of the attention scores (two of glm_sparse_nax's blocks).
pub const span = 64;

fn partBytes(c: *const @import("config.zig").Config, rows: u32) usize {
    const blocks: usize = (c.keyWidth() + span - 1) / span;
    return @as(usize, rows) * blocks * c.mla_heads * (@as(usize, c.kv_lora) * 4 + 8);
}

pub fn init(arena: *st.Arena, c: *const @import("config.zig").Config, rows: u32) !Bufs {
    const vocab = c.vocab;
    return .{ .kmeta = try arena.buffer(@as(usize, st.max_kda) * rows * 16), .part = try arena.buffer(partBytes(c, rows)), .ids = try arena.buffer(@as(usize, rows) * 4), .logits = try arena.buffer(@as(usize, rows) * vocab * 2), .picks = try arena.buffer(@as(usize, rows) * 4), .meta = try arena.buffer(@as(usize, rows) * 16), .rows = rows };
}

fn stateOf(x: *const fwd.Ctx, g: fwd.Seg) fwd.Ctx {
    var y = x.*;
    y.s = g.s;
    y.segs = &.{};
    return y;
}

/// MLA layer `mi` over one-row segments: the chunk's projections for every row, each stream's cache and attention.
fn mla(p: *const pm.Prompt, x: *const fwd.Ctx, e: mtl.ComputeEncoder, mi: usize, w: *const wts.Mla, x_in: Ref, segs: []const fwd.Seg, b: *const Bufs) void {
    const c = x.c;
    const M: u32 = @intCast(segs.len);
    const XP: u32 = @intCast(std.mem.alignForward(usize, c.xProj(), 64));
    const width = c.keyWidth();
    const lat = @as(usize, c.mla_heads) * c.kv_lora * 2; // a row's latent queries
    for (0..times(128)) |_| {
        pm.qmm(p, e, x_in, w.x_proj, p.xp, M);
        fwd.rms(x, e, p.xp, w.q_norm, p.qr, M, c.q_lora, XP, c.q_lora, c.eps);
        pm.qmm(p, e, p.qr, w.qr_proj, p.qp, M);
    }
    for (0..times(2)) |_| if (skip & 2 == 0) for (segs) |g| {
        const r: usize = g.row0;
        const y = stateOf(x, g);
        fwd.mlaCache(&y, e, mi, w, x_in.at(r * c.hidden * 2), p.xp.at(r * XP * 2), XP, p.iw.at(r * c.i_heads * 2), null, 1, g.pos);
    };
    if (w.absorbed) |pair| {
        wide.headsBatch(&p.mm.wide.?, e, pair[0], c.mla_heads, .{ .in = p.qp, .ldx = c.qrProj(), .out = p.ql, .ldo = c.mla_heads * c.kv_lora, .rows = M }, c.nope, p.sums);
    } else {
        e.setPipeline(x.k.absorb_nax);
        bind(e, 0, .{ w.kv_b.w, w.kv_b.s, w.kv_b.b, p.qp, p.ql });
        e.setValue([2]i32{ @intCast(M), @intCast(c.qrProj()) }, 5);
        e.dispatchGroups(size(c.kv_lora / 64, (M + 63) / 64, c.mla_heads), size(128, 1, 1));
    }
    for (0..times(4)) |_| for (segs) |g| {
        const r: usize = g.row0;
        const y = stateOf(x, g);
        const indices = p.indices.at(r * width * 4);
        if (skip & 4 != 0) {} else if (g.pos + 1 <= c.i_topk) {
            e.setPipeline(x.k.dense_indices);
            bind(e, 0, .{indices});
            e.setValue([4]u32{ width, g.pos, 1, 0 }, 1);
            e.dispatchThreads(size(width, 1, 1), size(256, 1, 1));
        } else pm.selectKeys(p, &y, e, mi, p.qp.at((r * c.qrProj() + c.mla_heads * c.nope) * 2), p.iw.at(r * c.i_heads * 2), indices, 1, g.pos);
        if (skip & 8 != 0 or together(p, segs, mi)) {} else if (p.sparse_nax) {
            e.setPipeline(x.k.sparse_nax);
            bind(e, 0, .{ p.ql.at(r * lat), y.s.mla[mi].keys, indices });
            e.setValue(@as(f32, 1.0 / 16.0), 3);
            e.setValue([4]i32{ @intCast(width), @intCast(g.pos + 1), @intCast(g.pos), 0 }, 4);
            bind(e, 5, .{p.att.at(r * lat)});
            e.dispatchGroups(size(c.mla_heads / 16, 1, 1), size(128, 1, 1));
        } else fwd.attendIndexed(&y, e, mi, p.ql.at(r * lat), indices, p.att.at(r * lat), 1, g.pos + 1);
    };
    for (0..times(8)) |_| if (skip & 8 == 0 and together(p, segs, mi)) { // every stream's attention in one launch (their keys share a buffer)
        var first = segs[0].s.mla[mi].keys;
        var most: u32 = 0; // the longest key list among the rows
        for (segs) |g| {
            if (g.s.mla[mi].keys.off < first.off) first = g.s.mla[mi].keys;
            most = @max(most, @min(width, g.pos + 1));
        }
        if (skip & 32 != 0) { // one threadgroup a (head group, row): glm_sparse_nax's own walk
            e.setPipeline(x.k.sparse_streams);
            bind(e, 0, .{ p.ql, first, p.indices });
            e.setValue(@as(f32, 1.0 / 16.0), 3);
            e.setValue(@as(i32, @intCast(width)), 4);
            bind(e, 5, .{ p.att, b.meta });
            e.dispatchGroups(size(c.mla_heads / 16, M, 1), size(128, 1, 1));
        } else { // a threadgroup a block of keys too, then the blocks combined in order
            const blocks: usize = (most + span - 1) / span;
            const vals = @as(usize, M) * blocks * c.mla_heads * c.kv_lora * 4;
            const marks = @as(usize, M) * blocks * c.mla_heads * 4;
            e.setPipeline(x.k.sparse_split_streams);
            bind(e, 0, .{ p.ql, first, p.indices });
            e.setValue(@as(f32, 1.0 / 16.0), 3);
            e.setValue([4]i32{ @intCast(width), span, 0, 0 }, 4);
            bind(e, 5, .{ b.part, b.part.at(vals), b.part.at(vals + marks), b.meta });
            e.dispatchGroups(size(c.mla_heads / 16, blocks, M), size(128, 1, 1));
            e.setPipeline(x.k.sparse_combine);
            bind(e, 0, .{ b.part, b.part.at(vals), b.part.at(vals + marks) });
            e.setValue(@as(i32, @intCast(blocks)), 3);
            bind(e, 4, .{p.att});
            e.dispatchGroups(size(c.mla_heads, M, 1), size(128, 1, 1));
        }
    };
    pm.unabsorb(p, x, e, w, M);
    pm.qmm(p, e, p.vals, w.o_proj, p.streams.branch, M);
}

/// Whether layer `mi`'s attention takes the round's streams in one launch: their key caches are regions of one
/// buffer, each as far from the first as in layer 0 (whose distances `meta` holds), and no stage is being timed alone.
fn together(p: *const pm.Prompt, segs: []const fwd.Seg, mi: usize) bool {
    if (!p.sparse_nax or skip & 16 != 0) return false;
    var lo: usize = std.math.maxInt(usize);
    var lo0: usize = std.math.maxInt(usize);
    for (segs) |g| {
        if (g.s.mla[mi].keys.buf.id != segs[0].s.mla[mi].keys.buf.id) return false;
        lo = @min(lo, g.s.mla[mi].keys.off);
        lo0 = @min(lo0, g.s.mla[0].keys.off);
    }
    for (segs) |g| if (g.s.mla[mi].keys.off - lo != g.s.mla[0].keys.off - lo0) return false;
    return true;
}

/// Whether the round's KDA steps go in one launch a layer: the kernel built, every stream's state in the home.
fn kdaTogether(b: *const Bufs, segs: []const fwd.Seg) bool {
    const home = b.home orelse return false;
    if (b.kda_pipe == null or skip & 64 != 0) return false;
    for (segs) |g| if (g.s.kda[0].st[0].buf.id != home.buf.id) return false;
    return true;
}

/// Each row's stream for the KDA launches (offsets from the home's start, in 256-byte units), before the encode.
fn fillKda(b: *const Bufs, segs: []const fwd.Seg, layers: usize) void {
    const home = b.home.?;
    const meta: [*]u32 = @ptrCast(@alignCast(b.kmeta.addr()));
    for (0..layers) |ki| for (segs, 0..) |g, i| {
        const L = &g.s.kda[ki];
        const at = (ki * b.rows + i) * 4;
        meta[at] = @intCast((L.cs[L.cur].off - home.off) / 256);
        meta[at + 1] = @intCast((L.st[L.cur].off - home.off) / 256);
        meta[at + 2] = @intCast((L.st[1 - L.cur].off - home.off) / 256);
        meta[at + 3] = @intCast((L.cs[1 - L.cur].off - home.off) / 256);
    };
}

/// Each row's stream for the attention launch, written before the round is encoded.
pub fn fillMeta(b: *const Bufs, segs: []const fwd.Seg, rank: u32) void {
    const meta: [*]i32 = @ptrCast(@alignCast(b.meta.addr()));
    var lo: usize = std.math.maxInt(usize);
    for (segs) |g| lo = @min(lo, g.s.mla[0].keys.off);
    for (segs, 0..) |g, i| {
        meta[4 * i] = @intCast((g.s.mla[0].keys.off - lo) / (@as(usize, rank) * 2));
        meta[4 * i + 1] = @intCast(g.pos + 1);
        meta[4 * i + 2] = @intCast(g.pos);
        meta[4 * i + 3] = 0;
    }
}

/// The backbone over one-row segments (row i is segment i's, its token in `ids`), then the LM head and each row's
/// draw into `b.picks`. `rules`: a rule a row, or empty for greedy rows. One Mac, no tape, no taps.
pub fn run(p: *const pm.Prompt, x: *fwd.Ctx, e: mtl.ComputeEncoder, b: *const Bufs, segs: []const fwd.Seg, rules: []const fwd.Rule) void {
    const c = x.c;
    const ss = &p.streams;
    const M: u32 = @intCast(segs.len);
    std.debug.assert(x.sc == ss and M <= p.rows and M <= b.rows and c.tp == 1);
    const W = c.kdaWidth();
    const pitch: usize = std.mem.alignForward(usize, c.kdaProj(), 64);
    fillMeta(b, segs, c.kv_lora);
    const kda_one = kdaTogether(b, segs);
    if (kda_one) fillKda(b, segs, c.countKind(.kda));
    fwd.embed(x, e, b.ids, M, 0);
    var pending = false;
    var ki: usize = 0;
    var mi: usize = 0;
    for (0..c.run) |li| {
        const L = &x.w.layers[li];
        const hcs = L.hc.?;
        fwd.boundary(x, e, M, pending, hcs[0], L.in_norm);
        switch (L.attn) {
            .kda => |*a| {
                for (0..times(256)) |_| pm.qmm(p, e, ss.normed, a.in_proj, p.proj, M);
                // glm_kda_streams is the generated step's arithmetic at 4 bits: other widths keep a launch a stream
                const one = kda_one and wide.kdaGate(if (x.k.wide) |*pw| pw else null, a.f_b, a.g_b) == .generated and !wide.tfq3.q8Kda(a.in_proj, a.f_b, a.g_b);
                for (0..times(1)) |_| if (one) { // every stream's step in one launch
                    const home = b.home.?;
                    e.setPipeline(b.kda_pipe.?);
                    bind(e, 0, .{p.proj});
                    fwd.shape(e, 1, .{ 1, pitch });
                    bind(e, 2, .{ home, a.conv_w, a.f_b.w, a.f_b.s, a.f_b.b, a.g_b.w, a.g_b.s, a.g_b.b, a.a, a.dt_bias, b.kmeta.at(ki * b.rows * 16), a.o_norm });
                    e.setValue(c.lower_bound, 14);
                    e.setValue(c.eps, 15);
                    bind(e, 16, .{ p.y, home });
                    e.dispatchThreads(size(32, 32 * @as(usize, M), c.kda_heads), size(32, 32, 1));
                } else if (skip & 1 == 0) for (segs) |g| {
                    const y = stateOf(x, g);
                    fwd.kdaStep(&y, e, ki, a, p.proj.at(@as(usize, g.row0) * pitch * 2), 1, p.y.at(@as(usize, g.row0) * W * 2));
                };
                for (0..times(256)) |_| pm.qmm(p, e, p.y, a.o_proj, ss.branch, M);
                ki += 1;
            },
            .mla => |*a| {
                mla(p, x, e, mi, a, ss.normed, segs, b);
                mi += 1;
            },
        }
        fwd.boundary(x, e, M, true, hcs[1], L.post_norm);
        switch (L.mlp) {
            .dense => |*d| for (0..times(32)) |_| {
                pm.qmm(p, e, ss.normed, d.gate_up, p.gu, M);
                pm.swiglu(x, e, p.gu, p.actd, M, c.dense_inter);
                pm.qmm(p, e, p.actd, d.down, ss.branch, M);
            },
            .moe => |*m| for (0..times(16)) |_| pm.moe(p, x, e, m, ss.normed, M, null),
        }
        pending = true;
    }
    fwd.boundary(x, e, M, true, null, null);
    e.setPipeline(x.k.stream_mean);
    bind(e, 0, .{ ss.x[x.xi], ss.raw });
    e.setValue([2]u32{ c.hidden, M }, 2);
    e.dispatchThreads(size(c.hidden, M, 1), size(256, 1, 1));
    fwd.rms(x, e, ss.raw, x.w.norm, ss.hidden, M, c.hidden, c.hidden, c.hidden, c.eps);
    // the LM head on the tensor units for every row, then the draws sixteen rows a payload
    for (0..times(64)) |_| pm.qmm(p, e, ss.hidden, x.w.head, b.logits, M);
    var r: u32 = 0;
    while (r < M) : (r += draw.max_rows) {
        const n: u32 = @min(@as(u32, draw.max_rows), M - r);
        var d: fwd.Draws = .{};
        if (rules.len > 0) {
            @memcpy(d.rules[0..n], rules[r..][0..n]);
            d.n = n;
        }
        const payload = draw.Payload.init(if (rules.len > 0) &d else null, n, c.vocab);
        @import("draw_dispatch.zig").encode(e, x.k.sample, x.k.argmax, b.logits.buf, b.logits.off + @as(usize, r) * c.vocab * 2, b.picks.buf, b.picks.off + @as(usize, r) * 4, &payload, c.vocab);
    }
}
