//! Wide shared rounds (m5): many streams' windows in one forward on the prompt chunk's tensor-unit matmuls.
//! A decode window reads every weight a row (4.1 ms a row on an M5 Ultra); a prompt chunk reads them once for all its
//! rows (about 95 ms + 0.74 ms a row). Here the chunk's products take a round's rows together, and what belongs to one
//! stream (its KDA step, its MLA cache writes, key lists and attention) reads its own caches. A stream's window is its
//! pending token and its drafts: the MTP head follows on the same kernels (`draft`), and a stream whose drafts missed
//! has its kept rows stepped again from the round's entry state (`replay`), every such stream in one launch a layer.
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

/// A wide round's streams at most, and its rows (each stream its pending token and its drafts).
pub const max_streams = 256;
pub const max_rows = 512;
/// The head's chained drafts a stream at most (a level of `dmeta` each).
pub const levels = 16;

/// The rows `streams` slots' wide rounds hold: eight a stream (seven drafts each), 512 at most.
pub fn rowsFor(streams: usize) u32 {
    return @intCast(@min(max_rows, 8 * streams));
}

/// A wide round's own buffers: its tokens, its logits and its picks, a row each.
pub const Bufs = struct {
    ids: Ref, // u32 [rows]
    logits: Ref, // bf16 [rows, vocab]
    picks: Ref, // u32 [rows]
    part: Ref, // fp32 [rows, blocks, heads, rank], then each (row, block, head)'s max and sum: the attention's blocks
    kmeta: Ref, // u32 [KDA layers, streams, 8]: each stream's state and rows for the KDA launch (glm_kda_streams' META)
    home: ?Ref = null, // the buffer every slot's KDA state is carved from
    kda_pipe: ?mtl.Pipeline = null, // glm_kda_streams
    meta: Ref, // i32 [rows, 4]: each row's stream for the attention: its first key row, its keys, its position
    rows: u32,
    streams: u32,
    // drafts in wide rounds (`drafts`): what the head and the replays read while the next round's host words are written
    drafts: bool = false,
    kproj: ?Ref = null, // bf16 [KDA layers, rows, pitch]: the round's stacked projections, kept for the replays
    rmeta: ?Ref = null, // u32 [KDA layers, streams, 8]: the replays' META
    dmeta: ?Ref = null, // i32 [levels, streams, 4]: the head's attention rows, a draft level each
    dids: ?Ref = null, // u32 [rows]: the head's next tokens
    dpicks: ?Ref = null, // u32 [streams]: a draft level's picks
};

/// The keys a threadgroup of the attention scores (two of glm_sparse_nax's blocks).
pub const span = 64;

fn partBytes(c: *const @import("config.zig").Config, rows: u32) usize {
    const blocks: usize = (c.keyWidth() + span - 1) / span;
    return @as(usize, rows) * blocks * c.mla_heads * (@as(usize, c.kv_lora) * 4 + 8);
}

pub fn init(arena: *st.Arena, c: *const @import("config.zig").Config, streams: u32, rows: u32) !Bufs {
    const vocab = c.vocab;
    return .{ .kmeta = try arena.buffer(@as(usize, st.max_kda) * streams * 32), .part = try arena.buffer(partBytes(c, rows)), .ids = try arena.buffer(@as(usize, rows) * 4), .logits = try arena.buffer(@as(usize, rows) * vocab * 2), .picks = try arena.buffer(@as(usize, rows) * 4), .meta = try arena.buffer(@as(usize, rows) * 16), .rows = rows, .streams = streams };
}

/// The buffers drafts in wide rounds need (after `init`, once the KDA launch is built).
pub fn initDrafts(b: *Bufs, arena: *st.Arena, c: *const @import("config.zig").Config) !void {
    b.kproj = try arena.buffer(@as(usize, c.countKind(.kda)) * b.rows * pitchOf(c) * 2);
    b.rmeta = try arena.buffer(@as(usize, st.max_kda) * b.streams * 32);
    b.dmeta = try arena.buffer(@as(usize, levels) * b.streams * 16);
    b.dids = try arena.buffer(@as(usize, b.rows) * 4);
    b.dpicks = try arena.buffer(@as(usize, b.streams) * 4);
    b.drafts = true;
}

fn pitchOf(c: *const @import("config.zig").Config) usize {
    return std.mem.alignForward(usize, c.kdaProj(), 64);
}

/// Whether drafts can ride wide rounds: every KDA layer on the one launch (the replays are its too), the head's
/// vocabulary and the stacked projections on the tiles' pitch.
pub fn draftsFit(x: *const fwd.Ctx, b: *const Bufs) bool {
    const c = x.c;
    if (b.home == null or b.kda_pipe == null or x.w.mtp == null) return false;
    if (x.draft_vocab == 0 or x.draft_vocab % 64 != 0 or x.draft_vocab > c.vocab or pitchOf(c) != c.kdaProj()) return false;
    for (0..c.run) |li| switch (x.w.layers[li].attn) {
        .kda => |*a| if (wide.kdaGate(if (x.k.wide) |*pw| pw else null, a.f_b, a.g_b) != .generated or wide.tfq3.q8Kda(a.in_proj, a.f_b, a.g_b)) return false,
        .mla => {},
    };
    return true;
}

fn stateOf(x: *const fwd.Ctx, g: fwd.Seg) fwd.Ctx {
    return withState(x, g.s);
}

fn withState(x: *const fwd.Ctx, s: *st.State) fwd.Ctx {
    var y = x.*;
    y.s = s;
    y.segs = &.{};
    return y;
}

fn rowsOf(segs: []const fwd.Seg) u32 {
    var n: u32 = 0;
    for (segs) |g| n += g.rows;
    return n;
}

fn copyWords(x: *const fwd.Ctx, e: mtl.ComputeEncoder, src: Ref, dst: Ref, n: usize) void {
    e.setPipeline(x.k.copy_u32);
    bind(e, 0, .{ src, dst });
    e.setValue(@as(u32, @intCast(n)), 2);
    e.dispatchThreads(size(n, 1, 1), size(32, 1, 1));
}

fn add(x: *const fwd.Ctx, e: mtl.ComputeEncoder, a: Ref, b2: Ref, out: Ref, n: usize) void {
    e.setPipeline(x.k.add);
    bind(e, 0, .{ a, b2, out });
    e.setValue(@as(u32, @intCast(n)), 3);
    e.dispatchThreads(size(n, 1, 1), size(256, 1, 1));
}

/// MLA layer `mi` over the round's segments: the chunk's projections for every row, each stream's cache and attention.
fn mla(p: *const pm.Prompt, x: *const fwd.Ctx, e: mtl.ComputeEncoder, mi: usize, w: *const wts.Mla, x_in: Ref, segs: []const fwd.Seg, b: *const Bufs) void {
    const c = x.c;
    const M = rowsOf(segs);
    const XP: u32 = @intCast(std.mem.alignForward(usize, c.xProj(), 64));
    for (0..times(128)) |_| {
        pm.qmm(p, e, x_in, w.x_proj, p.xp, M);
        fwd.rms(x, e, p.xp, w.q_norm, p.qr, M, c.q_lora, XP, c.q_lora, c.eps);
        pm.qmm(p, e, p.qr, w.qr_proj, p.qp, M);
    }
    for (0..times(2)) |_| if (skip & 2 == 0) for (segs) |g| {
        const r: usize = g.row0;
        const y = stateOf(x, g);
        fwd.mlaCache(&y, e, mi, w, x_in.at(r * c.hidden * 2), p.xp.at(r * XP * 2), XP, p.iw.at(r * c.i_heads * 2), null, g.rows, g.pos);
    };
    attend(p, x, e, mi, w, segs, b, b.meta);
    pm.qmm(p, e, p.vals, w.o_proj, p.streams.branch, M);
}

/// The rows' queries (in `qp`) over their streams' caches as written: latent queries, key lists, attention, values.
/// `meta`: fillMeta's rows for these segments.
fn attend(p: *const pm.Prompt, x: *const fwd.Ctx, e: mtl.ComputeEncoder, mi: usize, w: *const wts.Mla, segs: []const fwd.Seg, b: *const Bufs, meta: Ref) void {
    const c = x.c;
    const M = rowsOf(segs);
    const width = c.keyWidth();
    const lat = @as(usize, c.mla_heads) * c.kv_lora * 2; // a row's latent queries
    if (w.absorbed) |pair| {
        wide.headsBatch(&p.mm.wide.?, e, pair[0], c.mla_heads, .{ .in = p.qp, .ldx = c.qrProj(), .out = p.ql, .ldo = c.mla_heads * c.kv_lora, .rows = M }, c.nope, p.sums);
    } else {
        e.setPipeline(x.k.absorb_nax);
        bind(e, 0, .{ w.kv_b.w, w.kv_b.s, w.kv_b.b, p.qp, p.ql });
        e.setValue([2]i32{ @intCast(M), @intCast(c.qrProj()) }, 5);
        e.dispatchGroups(size(c.kv_lora / 64, (M + 63) / 64, c.mla_heads), size(128, 1, 1));
    }
    const one = together(p, segs, mi);
    for (0..times(4)) |_| for (segs) |g| {
        const r: usize = g.row0;
        const y = stateOf(x, g);
        var dense: u32 = 0; // rows whose keys all fit index_topk list every key
        while (dense < g.rows and g.pos + dense + 1 <= c.i_topk) dense += 1;
        if (skip & 4 != 0) {} else {
            if (dense > 0) {
                e.setPipeline(x.k.dense_indices);
                bind(e, 0, .{p.indices.at(r * width * 4)});
                e.setValue([4]u32{ width, g.pos, dense, 0 }, 1);
                e.dispatchThreads(size(width, dense, 1), size(256, 1, 1));
            }
            const s0 = r + dense;
            if (dense < g.rows) pm.selectKeys(p, &y, e, mi, p.qp.at((s0 * c.qrProj() + c.mla_heads * c.nope) * 2), p.iw.at(s0 * c.i_heads * 2), p.indices.at(s0 * width * 4), g.rows - dense, g.pos + dense);
        }
        if (skip & 8 != 0 or one) {} else if (p.sparse_nax) {
            e.setPipeline(x.k.sparse_nax);
            bind(e, 0, .{ p.ql.at(r * lat), y.s.mla[mi].keys, p.indices.at(r * width * 4) });
            e.setValue(@as(f32, 1.0 / 16.0), 3);
            e.setValue([4]i32{ @intCast(width), @intCast(g.pos + g.rows), @intCast(g.pos), 0 }, 4);
            bind(e, 5, .{p.att.at(r * lat)});
            e.dispatchGroups(size(c.mla_heads / 16, g.rows, 1), size(128, 1, 1));
        } else fwd.attendIndexed(&y, e, mi, p.ql.at(r * lat), p.indices.at(r * width * 4), p.att.at(r * lat), g.rows, g.pos + g.rows);
    };
    for (0..times(8)) |_| if (skip & 8 == 0 and one) { // every stream's attention in one launch (their keys share a buffer)
        var first = segs[0].s.mla[mi].keys;
        var most: u32 = 0; // the longest key list among the rows
        for (segs) |g| {
            if (g.s.mla[mi].keys.off < first.off) first = g.s.mla[mi].keys;
            most = @max(most, @min(width, g.pos + g.rows));
        }
        if (skip & 32 != 0) { // one threadgroup a (head group, row): glm_sparse_nax's own walk
            e.setPipeline(x.k.sparse_streams);
            bind(e, 0, .{ p.ql, first, p.indices });
            e.setValue(@as(f32, 1.0 / 16.0), 3);
            e.setValue(@as(i32, @intCast(width)), 4);
            bind(e, 5, .{ p.att, meta });
            e.dispatchGroups(size(c.mla_heads / 16, M, 1), size(128, 1, 1));
        } else { // a threadgroup a block of keys too, then the blocks combined in order
            const blocks: usize = (most + span - 1) / span;
            const vals = @as(usize, M) * blocks * c.mla_heads * c.kv_lora * 4;
            const marks = @as(usize, M) * blocks * c.mla_heads * 4;
            e.setPipeline(x.k.sparse_split_streams);
            bind(e, 0, .{ p.ql, first, p.indices });
            e.setValue(@as(f32, 1.0 / 16.0), 3);
            e.setValue([4]i32{ @intCast(width), span, 0, 0 }, 4);
            bind(e, 5, .{ b.part, b.part.at(vals), b.part.at(vals + marks), meta });
            e.dispatchGroups(size(c.mla_heads / 16, blocks, M), size(128, 1, 1));
            e.setPipeline(x.k.sparse_combine);
            bind(e, 0, .{ b.part, b.part.at(vals), b.part.at(vals + marks) });
            e.setValue(@as(i32, @intCast(blocks)), 3);
            bind(e, 4, .{p.att});
            e.dispatchGroups(size(c.mla_heads, M, 1), size(128, 1, 1));
        }
    };
    pm.unabsorb(p, x, e, w, M);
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

/// Stream `i`'s words of a KDA launch's META in `to` (layer `ki`): its state from the current slot to the other
/// (offsets from the home's start, in 256-byte units), its first row and its rows.
fn putKda(b: *const Bufs, to: Ref, ki: usize, i: usize, s: *const st.State, row0: u32, rows: u32) void {
    const home = b.home.?;
    const meta: [*]u32 = @ptrCast(@alignCast(to.addr()));
    const L = &s.kda[ki];
    const at = (ki * b.streams + i) * 8;
    meta[at] = @intCast((L.cs[L.cur].off - home.off) / 256);
    meta[at + 1] = @intCast((L.st[L.cur].off - home.off) / 256);
    meta[at + 2] = @intCast((L.st[1 - L.cur].off - home.off) / 256);
    meta[at + 3] = @intCast((L.cs[1 - L.cur].off - home.off) / 256);
    meta[at + 4] = row0;
    meta[at + 5] = rows;
    meta[at + 6] = 0;
    meta[at + 7] = 0;
}

/// Each stream's words for the round's KDA launches, before the encode.
fn fillKda(b: *const Bufs, segs: []const fwd.Seg, layers: usize) void {
    for (0..layers) |ki| for (segs, 0..) |g, i| putKda(b, b.kmeta, ki, i, g.s, g.row0, g.rows);
}

/// Each row's stream for the attention launch (its first key row, the keys it reads, its position) into `to`,
/// written before the launch is encoded.
pub fn fillMeta(to: Ref, segs: []const fwd.Seg, rank: u32) void {
    const meta: [*]i32 = @ptrCast(@alignCast(to.addr()));
    var lo: usize = std.math.maxInt(usize);
    for (segs) |g| lo = @min(lo, g.s.mla[0].keys.off);
    for (segs) |g| for (0..g.rows) |j| {
        const i = g.row0 + j;
        meta[4 * i] = @intCast((g.s.mla[0].keys.off - lo) / (@as(usize, rank) * 2));
        meta[4 * i + 1] = @intCast(g.pos + j + 1);
        meta[4 * i + 2] = @intCast(g.pos + j);
        meta[4 * i + 3] = 0;
    };
}

/// A stream whose drafts missed, noted before its KDA slots flip: replay `n` steps its first `keep` rows again from
/// the round's entry state (the round's projections are kept a layer each).
pub fn noteReplay(b: *const Bufs, n: u32, s: *const st.State, row0: u32, keep: u32, layers: usize) void {
    for (0..layers) |ki| putKda(b, b.rmeta.?, ki, n, s, row0, keep);
}

/// The `n` noted streams' kept rows through every KDA layer again, a launch a layer.
pub fn replay(p: *const pm.Prompt, x: *const fwd.Ctx, e: mtl.ComputeEncoder, b: *const Bufs, n: u32) void {
    const c = x.c;
    const pitch = pitchOf(c);
    const home = b.home.?;
    var ki: usize = 0;
    for (0..c.run) |li| {
        const a = switch (x.w.layers[li].attn) {
            .kda => |*a| a,
            .mla => continue,
        };
        kdaLaunch(x, e, b, a, b.kproj.?.at(ki * b.rows * pitch * 2), b.rmeta.?.at(ki * b.streams * 32), home, p.y, n);
        ki += 1;
    }
}

/// glm_kda_streams over `n` streams of `meta`: their rows of `proj` stepped from and to their states in `home`.
fn kdaLaunch(x: *const fwd.Ctx, e: mtl.ComputeEncoder, b: *const Bufs, a: *const wts.Kda, proj: Ref, meta: Ref, home: Ref, y: Ref, n: u32) void {
    const c = x.c;
    e.setPipeline(b.kda_pipe.?);
    bind(e, 0, .{proj});
    fwd.shape(e, 1, .{ 1, pitchOf(c) });
    bind(e, 2, .{ home, a.conv_w, a.f_b.w, a.f_b.s, a.f_b.b, a.g_b.w, a.g_b.s, a.g_b.b, a.a, a.dt_bias, meta, a.o_norm });
    e.setValue(c.lower_bound, 14);
    e.setValue(c.eps, 15);
    bind(e, 16, .{ y, home });
    e.dispatchThreads(size(32, 32 * @as(usize, n), c.kda_heads), size(32, 32, 1));
}

/// The backbone over the round's segments (a stream's rows together, their tokens in `b.ids`), then the LM head and
/// each row's draw into `b.picks`. `rules`: a rule a row, or empty for greedy rows. One Mac, no tape, no taps.
pub fn run(p: *const pm.Prompt, x: *fwd.Ctx, e: mtl.ComputeEncoder, b: *const Bufs, segs: []const fwd.Seg, rules: []const fwd.Rule) void {
    pm.in_wide = true;
    defer pm.in_wide = false;
    const c = x.c;
    const ss = &p.streams;
    const M = rowsOf(segs);
    const S: u32 = @intCast(segs.len);
    std.debug.assert(x.sc == ss and M <= p.rows and M <= b.rows and S <= b.streams and c.tp == 1);
    const W = c.kdaWidth();
    const pitch: usize = std.mem.alignForward(usize, c.kdaProj(), 64);
    fillMeta(b.meta, segs, c.kv_lora);
    const kda_one = kdaTogether(b, segs);
    if (kda_one) fillKda(b, segs, c.countKind(.kda));
    fwd.embed(x, e, b.ids, M, 0);
    x.segs = segs;
    defer x.segs = &.{};
    var pending = false;
    var ki: usize = 0;
    var mi: usize = 0;
    for (0..c.run) |li| {
        const L = &x.w.layers[li];
        const hcs = L.hc.?;
        fwd.boundary(x, e, M, pending, hcs[0], L.in_norm);
        if (x.taps) |t| if (li > 0) t.after(x, e, li - 1, M, 0);
        switch (L.attn) {
            .kda => |*a| {
                // with drafts the round's projections stay, a layer each, for the streams whose drafts miss
                const proj = if (b.kproj) |kp| kp.at(ki * b.rows * pitch * 2) else p.proj;
                for (0..times(256)) |_| pm.qmm(p, e, ss.normed, a.in_proj, proj, M);
                // glm_kda_streams is the generated step's arithmetic at 4 bits: other widths keep a launch a stream
                const one = kda_one and wide.kdaGate(if (x.k.wide) |*pw| pw else null, a.f_b, a.g_b) == .generated and !wide.tfq3.q8Kda(a.in_proj, a.f_b, a.g_b);
                for (0..times(1)) |_| if (one) { // every stream's step in one launch
                    kdaLaunch(x, e, b, a, proj, b.kmeta.at(ki * b.streams * 32), b.home.?, p.y, S);
                } else if (skip & 1 == 0) for (segs) |g| {
                    const y = stateOf(x, g);
                    fwd.kdaStep(&y, e, ki, a, proj.at(@as(usize, g.row0) * pitch * 2), g.rows, p.y.at(@as(usize, g.row0) * W * 2));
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

/// Batched prefill for several fresh short prompts (`M <= b.rows`, `S <= b.streams`):
/// runs the backbone once across all prompt rows, flips every stream's KDA state, copies each stream's last hidden
/// row into `lasts[i]`, absorbs `g.rows - 1` prompt rows into MTP caches (when enabled), and projects ONLY the `S`
/// last rows through the LM head into `b.picks[0..S]`.
pub fn prefill(
    p: *const pm.Prompt,
    x: *fwd.Ctx,
    e: mtl.ComputeEncoder,
    b: *const Bufs,
    segs: []const fwd.Seg,
    lasts: []const Ref,
    mtp_flags: []const bool,
    prompts: []const []const u32,
    rules: []const fwd.Rule,
) void {
    const c = x.c;
    const ss = &p.streams;
    const D: usize = c.hidden;
    const M = rowsOf(segs);
    const S: u32 = @intCast(segs.len);
    std.debug.assert(x.sc == ss and M <= p.rows and M <= b.rows and S <= b.streams and c.tp == 1);
    const W = c.kdaWidth();
    const pitch: usize = std.mem.alignForward(usize, c.kdaProj(), 64);
    fillMeta(b.meta, segs, c.kv_lora);
    const kda_one = kdaTogether(b, segs);
    if (kda_one) fillKda(b, segs, c.countKind(.kda));
    fwd.embed(x, e, b.ids, M, 0);
    x.segs = segs;
    defer x.segs = &.{};
    var pending = false;
    var ki: usize = 0;
    var mi: usize = 0;
    for (0..c.run) |li| {
        const L = &x.w.layers[li];
        const hcs = L.hc.?;
        fwd.boundary(x, e, M, pending, hcs[0], L.in_norm);
        if (x.taps) |t| if (li > 0) t.after(x, e, li - 1, M, 0);
        switch (L.attn) {
            .kda => |*a| {
                pm.qmm(p, e, ss.normed, a.in_proj, p.proj, M);
                const one = kda_one and wide.kdaGate(if (x.k.wide) |*pw| pw else null, a.f_b, a.g_b) == .generated and !wide.tfq3.q8Kda(a.in_proj, a.f_b, a.g_b);
                if (one) {
                    kdaLaunch(x, e, b, a, p.proj, b.kmeta.at(ki * b.streams * 32), b.home.?, p.y, S);
                } else for (segs) |g| {
                    const y = stateOf(x, g);
                    fwd.kdaStep(&y, e, ki, a, p.proj.at(@as(usize, g.row0) * pitch * 2), g.rows, p.y.at(@as(usize, g.row0) * W * 2));
                }
                pm.qmm(p, e, p.y, a.o_proj, ss.branch, M);
                ki += 1;
            },
            .mla => |*a| {
                mla(p, x, e, mi, a, ss.normed, segs, b);
                mi += 1;
            },
        }
        fwd.boundary(x, e, M, true, hcs[1], L.post_norm);
        switch (L.mlp) {
            .dense => |*d| {
                pm.qmm(p, e, ss.normed, d.gate_up, p.gu, M);
                pm.swiglu(x, e, p.gu, p.actd, M, c.dense_inter);
                pm.qmm(p, e, p.actd, d.down, ss.branch, M);
            },
            .moe => |*m| pm.moe(p, x, e, m, ss.normed, M, null),
        }
        pending = true;
    }
    fwd.boundary(x, e, M, true, null, null);
    e.setPipeline(x.k.stream_mean);
    bind(e, 0, .{ ss.x[x.xi], ss.raw });
    e.setValue([2]u32{ c.hidden, M }, 2);
    e.dispatchThreads(size(c.hidden, M, 1), size(256, 1, 1));
    fwd.rms(x, e, ss.raw, x.w.norm, ss.hidden, M, c.hidden, c.hidden, c.hidden, c.eps);
    // Flip KDA state for every stream and gather each stream's final hidden row into `slot.last` and `ss.normed[i]`.
    for (segs, lasts, 0..) |g, dst_last, i| {
        var y = stateOf(x, g);
        fwd.flipKda(&y);
        const h_last = ss.hidden.at(@as(usize, g.row0 + g.rows - 1) * D * 2);
        copyWords(x, e, h_last, dst_last, D / 2);
        copyWords(x, e, h_last, ss.normed.at(i * D * 2), D / 2);
    }
    // Absorb `g.rows - 1` prompt rows into the MTP head cache in one batched `headIn` pass.
    if (x.w.mtp != null and b.dids != null) {
        const dids: [*]u32 = @ptrCast(@alignCast(b.dids.?.addr()));
        var offsets: [max_streams]u32 = undefined;
        var A: u32 = 0;
        for (segs, mtp_flags, prompts, 0..) |g, want_mtp, toks, i| {
            offsets[i] = A;
            if (!want_mtp or g.rows <= 1) continue;
            const n = g.rows - 1;
            copyWords(x, e, ss.hidden.at(@as(usize, g.row0) * D * 2), ss.raw.at(@as(usize, A) * D * 2), @as(usize, n) * D / 2);
            @memcpy(dids[A..][0..n], toks[1..g.rows]);
            A += n;
        }
        if (A > 0) {
            const XP: u32 = @intCast(std.mem.alignForward(usize, c.xProj(), 64));
            const L = &x.w.layers[c.layers];
            const mw = &L.attn.mla;
            const m_mi = c.countKind(.mla);
            headIn(p, x, e, b.dids.?, ss.raw, A);
            for (segs, mtp_flags, 0..) |g, want_mtp, i| {
                if (!want_mtp or g.rows <= 1) continue;
                const n = g.rows - 1;
                const a_off: usize = offsets[i];
                const y = stateOf(x, g);
                fwd.mlaCache(&y, e, m_mi, mw, p.m_xn.at(a_off * D * 2), p.xp.at(a_off * XP * 2), XP, p.iw.at(a_off * c.i_heads * 2), null, n, 0);
            }
        }
    }
    // Project ONLY the S last rows through the LM head and draw S first tokens into `b.picks[0..S]`.
    pm.qmm(p, e, ss.normed, x.w.head, b.logits, S);
    var r: u32 = 0;
    while (r < S) : (r += draw.max_rows) {
        const n: u32 = @min(@as(u32, draw.max_rows), S - r);
        var d: fwd.Draws = .{};
        if (rules.len > 0) {
            @memcpy(d.rules[0..n], rules[r..][0..n]);
            d.n = n;
        }
        const payload = draw.Payload.init(if (rules.len > 0) &d else null, n, c.vocab);
        @import("draw_dispatch.zig").encode(e, x.k.sample, x.k.argmax, b.logits.buf, b.logits.off + @as(usize, r) * c.vocab * 2, b.picks.buf, b.picks.off + @as(usize, r) * 4, &payload, c.vocab);
    }
}

/// One stream's head work after a round: it absorbs `n` rows (`h`: the first of them, bf16 [n, hidden]) with their
/// next tokens `follow`, then drafts `depth` tokens into `held` (u32, a level each).
pub const Item = struct { s: *st.State, h: Ref, n: u32, follow: []const u32, depth: u32, held: Ref };

/// The MTP head for `items` (deepest first) on the chunk's kernels: every followed row into its stream's head cache,
/// then a chained draft a level for the streams drafting on. Each stream's `mtp_pos` is its head rows before these;
/// the caller moves it on. `x.sc` is the chunk's scratch.
pub fn draft(p: *const pm.Prompt, x: *const fwd.Ctx, e: mtl.ComputeEncoder, b: *const Bufs, items: []const Item) void {
    pm.in_wide = true;
    defer pm.in_wide = false;
    const c = x.c;
    const ss = &p.streams;
    const D: usize = c.hidden;
    const XP: u32 = @intCast(std.mem.alignForward(usize, c.xProj(), 64));
    const L = &x.w.layers[c.layers];
    const w = &L.attn.mla;
    const mi = c.countKind(.mla);
    const S: u32 = @intCast(items.len);
    std.debug.assert(x.sc == ss and S > 0 and S <= b.streams);
    // rows 0..S: each stream's last followed row (the ones that draft on, a prefix); past them the rows before it
    const ids: [*]u32 = @ptrCast(@alignCast(b.dids.?.addr()));
    const gathered = ss.normed;
    var early: [max_streams]u32 = undefined;
    var A: u32 = S;
    for (items, 0..) |it, i| {
        ids[i] = it.follow[it.n - 1];
        copyWords(x, e, it.h.at(@as(usize, it.n - 1) * D * 2), gathered.at(i * D * 2), D / 2);
        early[i] = A;
        if (it.n > 1) {
            copyWords(x, e, it.h, gathered.at(@as(usize, A) * D * 2), @as(usize, it.n - 1) * D / 2);
            @memcpy(ids[A..][0 .. it.n - 1], it.follow[0 .. it.n - 1]);
            A += it.n - 1;
        }
    }
    std.debug.assert(A <= b.rows and A <= p.rows);
    headIn(p, x, e, b.dids.?, gathered, A);
    for (items, 0..) |it, i| { // the rows before a stream's last first: a pooled block reads every row it covers
        const y = withState(x, it.s);
        const a: usize = early[i];
        if (it.n > 1) fwd.mlaCache(&y, e, mi, w, p.m_xn.at(a * D * 2), p.xp.at(a * XP * 2), XP, p.iw.at(a * c.i_heads * 2), null, it.n - 1, it.s.mtp_pos);
        fwd.mlaCache(&y, e, mi, w, p.m_xn.at(i * D * 2), p.xp.at(i * XP * 2), XP, p.iw.at(i * c.i_heads * 2), null, 1, it.s.mtp_pos + it.n - 1);
    }
    var segs: [max_streams]fwd.Seg = undefined;
    var level: u32 = 0;
    while (level < levels) : (level += 1) {
        var n: u32 = 0; // the streams drafting at this level: a prefix
        while (n < S and items[n].depth > level) : (n += 1) segs[n] = .{ .s = items[n].s, .row0 = n, .rows = 1, .pos = items[n].s.mtp_pos + items[n].n - 1 + level };
        if (n == 0) break;
        if (level > 0) { // the level before's outputs and picks, a row a stream, into the head's cache
            headIn(p, x, e, b.dpicks.?, p.m_x, n);
            for (segs[0..n], 0..) |g, i| {
                const y = stateOf(x, g);
                fwd.mlaCache(&y, e, mi, w, p.m_xn.at(i * D * 2), p.xp.at(i * XP * 2), XP, p.iw.at(i * c.i_heads * 2), null, 1, g.pos);
            }
        }
        const meta = b.dmeta.?.at(@as(usize, level) * b.streams * 16);
        fillMeta(meta, segs[0..n], c.kv_lora);
        fwd.rms(x, e, p.xp, w.q_norm, p.qr, n, c.q_lora, XP, c.q_lora, c.eps);
        pm.qmm(p, e, p.qr, w.qr_proj, p.qp, n);
        attend(p, x, e, mi, w, segs[0..n], b, meta);
        pm.qmm(p, e, p.vals, w.o_proj, ss.branch, n);
        add(x, e, p.m_x, ss.branch, p.m_out, n * D);
        fwd.rms(x, e, p.m_out, L.post_norm, p.m_xn, n, c.hidden, c.hidden, c.hidden, c.eps);
        pm.moe(p, x, e, &L.mlp.moe, p.m_xn, n, null);
        add(x, e, p.m_out, ss.branch, p.m_x, n * D);
        // the drafts: the head's norm, the LM head over the draft vocabulary, an argmax a row
        fwd.rms(x, e, p.m_x, x.w.mtp.?.norm, ss.normed, n, c.hidden, c.hidden, c.hidden, c.eps);
        var q = x.w.draft_head orelse x.w.head;
        q.n = x.draft_vocab;
        pm.qmm(p, e, ss.normed, q, b.logits, n);
        var r: u32 = 0;
        while (r < n) : (r += draw.max_rows) {
            const m: u32 = @min(@as(u32, draw.max_rows), n - r);
            const payload = draw.Payload.init(null, m, x.draft_vocab);
            @import("draw_dispatch.zig").encode(e, x.k.sample, x.k.argmax, b.logits.buf, b.logits.off + @as(usize, r) * x.draft_vocab * 2, b.dpicks.?.buf, b.dpicks.?.off + @as(usize, r) * 4, &payload, x.draft_vocab);
        }
        for (items[0..n], 0..) |it, i| copyWords(x, e, b.dpicks.?.at(i * 4), it.held.at(@as(usize, level) * 4), 1);
    }
}

/// The head's input for `n` rows of `h` and their next tokens: embed, norms and eh_proj into m_x, its norm into m_xn,
/// and the block's x_proj into xp.
fn headIn(p: *const pm.Prompt, x: *const fwd.Ctx, e: mtl.ComputeEncoder, next: Ref, h: Ref, n: u32) void {
    const c = x.c;
    const D = c.hidden;
    const L = &x.w.layers[c.layers];
    const m = x.w.mtp.?;
    fwd.embedRows(x, e, next, p.m_emb, n);
    fwd.rms(x, e, p.m_emb, m.enorm, p.m_eh, n, D, D, 2 * D, c.eps);
    fwd.rms(x, e, h, m.hnorm, p.m_eh.at(@as(usize, D) * 2), n, D, D, 2 * D, c.eps);
    if (m.eh_bf16) |eh| {
        wide.bf16Nax(&p.mm.wide.?, e, eh, D, 2 * D, .{ .in = p.m_eh, .ldx = 2 * D, .out = p.m_x, .ldo = D, .rows = n });
    } else pm.qmm(p, e, p.m_eh, m.eh_proj, p.m_x, n);
    fwd.rms(x, e, p.m_x, L.in_norm, p.m_xn, n, D, D, D, c.eps);
    pm.qmm(p, e, p.m_xn, L.attn.mla.x_proj, p.xp, n);
}
