//! DeepSeek-V4.1-Flash's MoE: routing, the routed experts and the shared expert.
const std = @import("std");
const mtl = @import("metal");
const Model = @import("model.zig").Model;
const st = @import("state.zig");
const wts = @import("weights.zig");
const c = @import("config.zig");
const fwd = @import("forward.zig");
const Enc = fwd.Enc;
const Buffer = mtl.Buffer;
const row = @import("m5_row_projection.zig");
const am = @import("m5_affine_mm.zig");
const loop = @import("loop.zig");

const RouteArgs = extern struct { experts: i32, topk: i32, scale: f32 };
const RerouteArgs = extern struct { experts: i32, topk: i32, scale: f32, keep: i32, among: i32, rows: i32, core_only: i32 = 0, core_mink: i32 = 2 };
const PruneArgs = extern struct { rows: i32, topk: i32, experts: i32, mink: i32, sing_mink: i32, row0: i32, tau: f32, sing_tau: f32, scale: f32 };
const GluArgs = extern struct { width: i32, weighted: i32, limit: f32 };
const SortArgs = extern struct { slots: i32, experts: i32, few: i32 = 0, bm_a: i32 = 0, cols_a: i32 = 0, bm_b: i32 = 0, cols_b: i32 = 0 };
const GroupArgs = extern struct { slots: i32, experts: i32, nx1: i32, nx2: i32, single: i32, most: i32 = 0 };

/// The slots of `pick` grouped by expert into `x.s.units` for `Enc.grouped`: units of 1, 2 and 3-4 slots (`single`
/// 2: of 1 and 2 only; 1: every slot alone), of experts with at most `most` slots when given (0: every expert).
pub fn groupUnits(x: Enc, mo: *const wts.Moe, pick: Buffer, pick_off: usize, slots: usize, experts: usize, single: i32, most: u32) void {
    x.pipe("ds_group_units");
    x.buf(pick, pick_off, 0);
    x.buf(x.s.units, 0, 1);
    x.args(GroupArgs{ .slots = @intCast(slots), .experts = @intCast(experts), .nx1 = @intCast(mo.w1.one.n / (row.columns * row.groups)), .nx2 = @intCast(mo.w2.one.n / (row.columns * row.groups)), .single = single, .most = @intCast(most) }, 2);
    x.groups(.{ 1, 1, 1 }, .{ 1024, 1, 1 });
}

/// Routed experts (row kernels by id) and the shared expert, summed in expert order as the reference does.
pub fn moe(x: Enc, mo: *const wts.Moe, topk: usize, experts: usize) !void {
    const s = x.s;
    const rows = x.rows;
    const slots = rows * topk;
    // decode-sized: the shared expert runs beside the routed path, on the row kernels (a wide shared round's too:
    // its rows are few for the tensor units, where the shared expert measured three times the time).
    // Stem LoRA overlaps cleanly inside the side path with zero extra barriers!
    const side = !x.units or (x.segs.len > 1 and !x.prompts and rows < fwd.side_rows);
    var xs = x; // the shared expert's view: never the tensor units
    xs.units = false;
    if (rows > 1 and rows <= fwd.router_rows) {
        x.gemvRows(mo.router, s.normed, c.hidden, s.router, rows, experts, c.hidden);
    } else if (rows >= fwd.nax_rows) {
        router(x, mo.router, rows, experts);
    } else x.gemv(true, mo.router, s.normed, 0, c.hidden, s.router, 0, rows, experts, c.hidden, experts);
    if (side and x.split) {
        // a wide round: the shared gate and up on the tensor units in depth stretches (the row kernels read a
        // weight once every 8 rows: 64 rows' pair took the stage 150 us)
        x.with();
        x.linearPair(mo.shared.w1, mo.shared.w3, s.normed, 0, s.sh_gate, s.sh_up, rows);
    } else if (side) {
        x.with();
        xs.linear(mo.shared.w1, s.normed, 0, s.sh_gate, 0, rows);
        x.with();
        xs.linear(mo.shared.w3, s.normed, 0, s.sh_up, 0, rows);
    }
    if (side) if (x.lora) |lr| {
        x.with();
        loop.loraA(x, lr.w1, s.normed, 0, rows, c.hidden, c.moe_inter, 1);
        x.with();
        loop.loraA(x, lr.w3, s.normed, 1, rows, c.hidden, c.moe_inter, 1);
    };
    x.mixNow(); // the boundary's mixes beside the router, their split beside the routing
    // a shared round re-routed (lossy, TF_DS_REROUTE): ranks first, then each row's picks against the round's core
    const reroute = fwd.reroute_keep > 0 and topk == c.topk and !x.prompts and x.segs.len > 1 and rows >= fwd.reroute_rows and experts <= 1024;
    const core_only = reroute and fwd.prune_wide_on and fwd.prune_wide_core_only != 0;
    if (reroute) {
        const ra = RerouteArgs{ .experts = @intCast(experts), .topk = @intCast(topk), .scale = c.route_scale, .keep = @intCast(fwd.reroute_keep), .among = @intCast(@max(topk, @min(fwd.reroute_among, 24))), .rows = @intCast(rows), .core_only = @intFromBool(core_only), .core_mink = @intCast(fwd.prune_wide_mink) };
        x.pipe("ds_route_rank");
        x.buf(s.router, 0, 0);
        x.tensor(mo.bias, 1);
        x.buf(s.route_rank, 0, 2);
        x.buf(s.route_score, 0, 3);
        x.args(ra, 4);
        x.buf(s.img, 0, 5);
        x.tensor(mo.bias_vl, 6);
        x.groups(.{ rows, 1, 1 }, .{ (experts + 31) / 32 * 32, 1, 1 });
        x.pipe("ds_route_shared");
        x.buf(s.route_rank, 0, 0);
        x.buf(s.route_score, 0, 1);
        x.buf(s.route_pick, 0, 2);
        x.buf(s.route_weight, 0, 3);
        x.args(ra, 4);
        x.groups(.{ 1, 1, 1 }, .{ 256, 1, 1 });
    } else route(x, mo, topk, experts);
    // Opt-in lossy singleton-aware MoE tail pruning (solo decode or wide shared rounds, never on prompt chunks; bypassed inside DSML blocks)
    const dsml_solo = fwd.dsml_exact and x.segs.len == 1 and x.segs[0].cache.in_dsml;
    const do_prune_solo = fwd.prune_on and !dsml_solo and !x.units and !x.prompts and topk == c.topk and experts <= 1024;
    const do_prune_wide = fwd.prune_wide_on and x.units and x.segs.len > 1 and !x.prompts and topk == c.topk and experts <= 1024 and (fwd.prune_wide_tau > 0.0 or fwd.prune_wide_sing_tau > 0.0);
    const pruned = do_prune_solo or do_prune_wide or core_only;
    if (do_prune_solo or do_prune_wide) {
        const pa = if (do_prune_solo)
            PruneArgs{ .rows = @intCast(rows), .topk = @intCast(topk), .experts = @intCast(experts), .mink = @intCast(fwd.prune_mink), .sing_mink = @intCast(fwd.prune_sing_mink), .row0 = @intCast(fwd.prune_row0), .tau = fwd.prune_tau, .sing_tau = fwd.prune_sing_tau, .scale = c.route_scale }
        else
            PruneArgs{ .rows = @intCast(rows), .topk = @intCast(topk), .experts = @intCast(experts), .mink = @intCast(fwd.prune_wide_mink), .sing_mink = @intCast(fwd.prune_wide_sing_mink), .row0 = 1, .tau = fwd.prune_wide_tau, .sing_tau = fwd.prune_wide_sing_tau, .scale = c.route_scale };
        x.pipe("ds_route_prune");
        x.buf(s.route_pick, 0, 0);
        x.buf(s.route_weight, 0, 1);
        x.args(pa, 2);
        x.groups(.{ 1, 1, 1 }, .{ 256, 1, 1 });
    }
    if (side) {
        if (x.lora) |lr| {
            x.with();
            loop.loraBAdd(x, lr.w1, 0, s.sh_gate, rows, c.hidden, c.moe_inter, 1, x.lora_scale);
            x.with();
            loop.loraBAdd(x, lr.w3, 1, s.sh_up, rows, c.hidden, c.moe_inter, 1, x.lora_scale);
        } else {
            x.with();
            gluTo(x, rows, false, s.route_weight, s.sh_gate, s.sh_up, s.sh_act);
        }
    }
    x.splitNow();
    try x.cut(5);
    if (fwd.route_stats) |rs| if (fwd.profile != null and experts <= 1024) { // the cut waited: the picks are readable
        const picks = s.route_pick.slice(u32, slots);
        var count: [1024]u16 = @splat(0);
        var distinct: u64 = 0;
        for (picks) |e| if (e < 1024) {
            distinct += @intFromBool(count[e] == 0);
            count[e] += 1;
        };
        rs[0] += slots;
        rs[1] += distinct;
        // experts by their slots in the round: 1, 2, 3, 4, 5 to 8, more
        for (count[0..experts]) |n| if (n > 0) {
            rs[3 + @as(usize, if (n <= 4) n - 1 else if (n <= 8) 4 else 5)] += 1;
        };
        // within each stream's rows: slots whose expert an earlier row of the same stream already read
        var again: u64 = 0;
        for (x.segs) |g| {
            var mine: [1024]bool = @splat(false);
            for (picks[g.r0 * topk ..][0 .. g.tokens.len * topk]) |e| if (e < 1024) {
                if (mine[e]) again += 1;
                mine[e] = true;
            };
        }
        rs[2] += again;
    };
    // a wide engine's window too short for the tensor units (a lone stream's, two streams'): the experts two or more of
    // its slots share still go there, beside the rest on the row kernels
    const small = fwd.wide and fwd.lone_few > 0 and !x.units and !x.prompts and rows > 1 and experts <= 1024 and mo.w1.one.n == mo.w3.one.n;
    const tiles: ?am.Pipes = if (small) x.m.kernels.naxPipes(.{ .bits = mo.w1.one.bits, .group = @intCast(mo.w1.one.group) }) else x.nax(mo.w1.one);
    if (tiles) |p_bf| {
        // the experts' inputs as int8 when that form loaded (kernels.int8_experts), so the MMAs run int8 x int8
        const fp4 = mo.w1.one.fp4; // the release's codes: int8 tiles of their values, the scale bytes as the codes
        const p8: ?am.Pipes = if (fp4) p_bf else x.m.kernels.nax_i8[mo.w1.one.bits];
        // the scales and biases a byte a group when the load coded them (the same values: fewer bytes a tile's step)
        const pc: ?am.Pipes = if (fp4) p_bf else if (row.coded and mo.w1.codes != null and mo.w3.codes != null and mo.w2.codes != null) x.m.kernels.nax_coded[mo.w1.one.bits] else null;
        const by_code = pc != null;
        // fp4 with its rows' least scales at hand: the scales folded into the codes, x's scale a `fold_cols` columns
        const fold: ?am.Pipes = if (fp4 and mo.w1.fold != null and mo.w3.fold != null and mo.w2.fold != null) x.m.kernels.nax_fp4f else null;
        const folded = fold != null;
        const p = fold orelse pc orelse p8 orelse p_bf;
        const int8 = p8 != null;
        // the experts' group (the row sums' and x's int8 scales' columns); folded: the columns a scale of x
        const eg: u32 = if (folded) @import("kernels.zig").fold_cols else @intCast(mo.w1.one.group);
        // a prompt chunk: slots sorted by expert, each expert's rows through its weights once on the tensor units
        const blocks = (slots + st.sort_block - 1) / st.sort_block;
        // a wide round's experts with few slots go to the row kernels (the ALUs), beside the tensor units' tiles
        const few: u32 = if (small) fwd.lone_few else if (fwd.hybrid > 0 and x.few and mo.w1.one.n == mo.w3.one.n) fwd.hybrid else 0;
        const pk: u32 = @as(u32, @intCast(experts)) | few << 16;
        // the gathers' tiles counted by the sort's scan: their dispatches take exactly the tiles there are.
        // Under OEA rerouting (`reroute`), slots concentrate ~3x denser into the 24 core experts, so BM=64 pays
        // from ~2,048 slots (342+ rows: 64s 384r, 80s, 96s) while keeping BM=32 for sparser rounds and BM=128 for prefill.
        const eff_experts: u32 = if (reroute and slots >= 2048 and folded) @intCast(@max(1, experts / 4)) else @intCast(experts);
        const bm_a = am.tileRowsFor(@intCast(slots), eff_experts, true, folded and !reroute and mo.w1.one.k % 256 == 0);
        const bm_b = am.tileRowsFor(@intCast(slots), eff_experts, false, folded and !reroute and mo.w2.one.k % 256 == 0);
        const sort = SortArgs{ .slots = @intCast(slots), .experts = @intCast(experts), .few = @intCast(few), .bm_a = @intCast(bm_a), .cols_a = @intCast(mo.w1.one.n / 32), .bm_b = @intCast(bm_b), .cols_b = @intCast(mo.w2.one.n / 64) };
        const counted = fwd.counted_tiles;
        std.debug.assert(experts <= 1024);
        x.pipe("ds_sort_count");
        x.buf(s.route_pick, 0, 0);
        x.buf(s.counts, 0, 1);
        x.args(sort, 2);
        x.groups(.{ blocks, 1, 1 }, .{ st.sort_block, 1, 1 });
        if (side and x.lora != null) {
            x.with();
            gluTo(x, rows, false, s.route_weight, s.sh_gate, s.sh_up, s.sh_act);
        }
        x.pipe("ds_sort_scan");
        x.buf(s.counts, 0, 0);
        x.buf(s.offs, 0, 1);
        x.args(sort, 2);
        x.buf(s.tile_counts, 0, 3);
        x.groups(.{ 1, 1, 1 }, .{ 1024, 1, 1 });
        x.pipe("ds_sort_place");
        x.buf(s.route_pick, 0, 0);
        x.buf(s.route_weight, 0, 1);
        x.buf(s.counts, 0, 2);
        x.buf(s.order, 0, 3);
        x.buf(s.wsort, 0, 4);
        x.args(sort, 5);
        x.groups(.{ blocks, 1, 1 }, .{ st.sort_block, 1, 1 });
        if (few > 0) {
            x.with();
            groupUnits(x, mo, s.route_pick, 0, slots, experts, fwd.hybrid_single, few);
        }
        const e = x.ep.*;
        const sums = fwd.Ref{ .buf = s.sums };
        const offs = fwd.Ref{ .buf = s.offs };
        const order = fwd.Ref{ .buf = s.order };
        const xq = fwd.Ref{ .buf = s.xq };
        const xa = fwd.Ref{ .buf = s.xa };
        if (side and !x.split) {
            x.with();
            xs.linear(mo.shared.w2, s.sh_act, 0, s.shared, 0, rows);
            if (x.lora) |lr| {
                x.with();
                loop.loraA(x, lr.w2, s.sh_act, 0, rows, c.moe_inter, c.hidden, 1);
            }
        }
        const normed = fwd.Ref{ .buf = s.normed };
        const act = fwd.Ref{ .buf = s.act };
        // quantRows(s.normed) is independent of sort/groupUnits/shared.w2 — overlap it with ds_sort_place!
        x.with();
        x.fence();
        if (int8) am.quantRows(e, p, eg, normed, sums, xq, xa, @intCast(rows), c.hidden) else am.rowSums(e, p, eg, normed, sums, @intCast(rows), c.hidden);
        x.fence();
        if (int8) am.bindScales(e, xa);
        if (counted) {
            am.gatherGluWeightedCountedBm(e, p, if (int8) xq else normed, sums, fwd.matrixFor(mo.w1, by_code, folded), fwd.matrixFor(mo.w3, by_code, folded), offs, order, fwd.Ref{ .buf = s.wsort }, act, @intCast(slots), pk, @intCast(topk), c.swiglu_limit, fwd.Ref{ .buf = s.tile_counts }, bm_a);
        } else am.gatherGluWeightedCountedBm(e, p, if (int8) xq else normed, sums, fwd.matrixFor(mo.w1, by_code, folded), fwd.matrixFor(mo.w3, by_code, folded), offs, order, fwd.Ref{ .buf = s.wsort }, act, @intCast(slots), pk, @intCast(topk), c.swiglu_limit, null, bm_a);
        if (side and !x.split) if (x.lora) |lr| {
            x.with();
            loop.loraBAdd(x, lr.w2, 0, s.shared, rows, c.moe_inter, c.hidden, 1, x.lora_scale);
        };
        if (few > 0) {
            x.with();
            x.grouped(mo.w1, slots, s.normed, s.units, s.gate, false);
            x.with();
            x.grouped(mo.w3, slots, s.normed, s.units, s.up, false);
        }
        x.fence();
        if (int8) am.quantRows(e, p, eg, act, sums, xq, xa, @intCast(slots), c.moe_inter) else am.rowSums(e, p, eg, act, sums, @intCast(slots), c.moe_inter);
        if (few > 0) {
            x.with();
            gluTo(x, slots, true, s.route_weight, s.gate, s.up, s.gate); // in place: the tiles' activations hold s.act
        }
        x.fence();
        if (int8) am.bindScales(e, xa);
        if (counted) {
            am.gatherToCountedBm(e, p, if (int8) xq else act, sums, fwd.matrixFor(mo.w2, by_code, folded), offs, fwd.Ref{ .buf = s.experts }, order, @intCast(slots), pk, fwd.Ref{ .buf = s.tile_counts, .off = 12 }, bm_b);
        } else am.gatherToCountedBm(e, p, if (int8) xq else act, sums, fwd.matrixFor(mo.w2, by_code, folded), offs, fwd.Ref{ .buf = s.experts }, order, @intCast(slots), pk, null, bm_b);
        if (few > 0) {
            x.with();
            x.grouped(mo.w2, slots, s.gate, s.units, s.experts, true);
        }
        if (pruned) {
            x.with();
            x.pipe("ds_zero_skipped");
            x.buf(s.route_pick, 0, 0);
            x.buf(s.experts, 0, 1);
            x.args([2]i32{ @intCast(experts), c.hidden }, 2);
            x.threads(.{ c.hidden / 4, slots, 1 }, .{ 64, 1, 1 });
        }
    } else if ((fwd.group_experts or (mo.w1.one.fp4 and rows >= 4)) and rows > 1 and experts <= 1024 and mo.w1.one.n == mo.w3.one.n) {
        // a window's (or several streams') slots grouped by expert: the slots that share one read its weights once
        groupUnits(x, mo, s.route_pick, 0, slots, experts, fwd.group_single, 0);
        if (side and x.lora != null) {
            x.with();
            gluTo(x, rows, false, s.route_weight, s.sh_gate, s.sh_up, s.sh_act);
        }
        x.grouped(mo.w1, slots, s.normed, s.units, s.gate, false);
        x.with();
        x.grouped(mo.w3, slots, s.normed, s.units, s.up, false);
        if (side) {
            x.with();
            x.linear(mo.shared.w2, s.sh_act, 0, s.shared, 0, rows);
            if (x.lora) |lr| {
                x.with();
                loop.loraA(x, lr.w2, s.sh_act, 0, rows, c.moe_inter, c.hidden, 1);
            }
        }
        glu(x, slots, true);
        if (side) if (x.lora) |lr| {
            x.with();
            loop.loraBAdd(x, lr.w2, 0, s.shared, rows, c.moe_inter, c.hidden, 1, x.lora_scale);
        };
        x.grouped(mo.w2, slots, s.act, s.units, s.experts, true);
        if (pruned) {
            x.with();
            x.pipe("ds_zero_skipped");
            x.buf(s.route_pick, 0, 0);
            x.buf(s.experts, 0, 1);
            x.args([2]i32{ @intCast(experts), c.hidden }, 2);
            x.threads(.{ c.hidden / 4, slots, 1 }, .{ 64, 1, 1 });
        }
    } else {
        x.indexed(mo.w1, slots, s.normed, s.route_pick, s.gate);
        x.with();
        x.indexed(mo.w3, slots, s.normed, s.route_pick, s.up);
        if (side) {
            if (x.lora != null) {
                x.with();
                gluTo(x, rows, false, s.route_weight, s.sh_gate, s.sh_up, s.sh_act);
            } else {
                x.with();
                x.linear(mo.shared.w2, s.sh_act, 0, s.shared, 0, rows);
            }
        }
        glu(x, slots, true);
        if (side) if (x.lora) |lr| {
            x.with();
            x.linear(mo.shared.w2, s.sh_act, 0, s.shared, 0, rows);
            x.with();
            loop.loraA(x, lr.w2, s.sh_act, 0, rows, c.moe_inter, c.hidden, 1);
        };
        x.indexed(mo.w2, slots, s.act, s.route_pick, s.experts);
        if (side) if (x.lora) |lr| {
            x.with();
            loop.loraBAdd(x, lr.w2, 0, s.shared, rows, c.moe_inter, c.hidden, 1, x.lora_scale);
        };
    }
    try x.cut(6);
    if (!side) {
        x.linearPair(mo.shared.w1, mo.shared.w3, s.normed, 0, s.gate, s.up, rows);
        if (x.lora) |lr| {
            x.with();
            loop.loraA(x, lr.w1, s.normed, 0, rows, c.hidden, c.moe_inter, 1);
            x.with();
            loop.loraA(x, lr.w3, s.normed, 1, rows, c.hidden, c.moe_inter, 1);
            loop.loraBAdd(x, lr.w1, 0, s.gate, rows, c.hidden, c.moe_inter, 1, x.lora_scale);
            x.with();
            loop.loraBAdd(x, lr.w3, 1, s.up, rows, c.hidden, c.moe_inter, 1, x.lora_scale);
        }
        glu(x, rows, false);
        x.linear(mo.shared.w2, s.act, 0, s.shared, 0, rows);
        if (x.lora) |lr| {
            x.with();
            loop.loraA(x, lr.w2, s.act, 0, rows, c.moe_inter, c.hidden, 1);
            loop.loraBAdd(x, lr.w2, 0, s.shared, rows, c.moe_inter, c.hidden, 1, x.lora_scale);
        }
    } else if (x.split) {
        // Wide round: run shared.w2 on tensor units (single weight read) instead of row kernels (which re-read 30x at 240 rows)
        x.linear(mo.shared.w2, s.sh_act, 0, s.shared, 0, rows);
        if (x.lora) |lr| {
            x.with();
            loop.loraA(x, lr.w2, s.sh_act, 0, rows, c.moe_inter, c.hidden, 1);
            loop.loraBAdd(x, lr.w2, 0, s.shared, rows, c.moe_inter, c.hidden, 1, x.lora_scale);
        }
    }
    // the branch, routed rows plus the shared one, is summed where the expand that follows reads it
    fwd.pending_topk = @intCast(topk);
    try x.cut(7);
}

/// The plain routing dispatch: each row's top-k of its router logits into the picks and weights.
pub fn route(x: Enc, mo: *const wts.Moe, topk: usize, experts: usize) void {
    const s = x.s;
    x.pipe("ds_route");
    x.buf(s.router, 0, 0);
    x.tensor(mo.bias, 1);
    x.buf(s.route_pick, 0, 2);
    x.buf(s.route_weight, 0, 3);
    x.args(RouteArgs{ .experts = @intCast(experts), .topk = @intCast(topk), .scale = c.route_scale }, 4);
    x.buf(s.img, 0, 5);
    x.tensor(mo.bias_vl, 6);
    x.groups(.{ x.rows, 1, 1 }, .{ (experts + 31) / 32 * 32, 1, 1 });
}

/// A chunk's router logits: NAX BF16 GEMM on wide rounds & prompt chunks, else `ds_gemv_cols_bf_f32`.
pub fn router(x: Enc, w: wts.Tensor, rows: usize, experts: usize) void {
    if (x.units and fwd.wide and rows >= fwd.nax_rows and experts >= 128) {
        const use64 = ((experts + 63) / 64) * ((rows + 63) / 64) >= 160;
        const pipe_opt = if (use64) x.m.kernels.nax_bf_f32_64 else x.m.kernels.nax_bf_f32_32;
        if (pipe_opt) |p| {
            const tile: usize = if (use64) 64 else 32;
            x.skipAs("ds_gemv_cols_bf_f32");
            x.ep.*.setPipeline(p);
            x.buf(x.s.normed, 0, 0);
            x.tensor(w, 1);
            x.buf(x.s.router, 0, 2);
            x.args(fwd.BfGemmArgs{ .rows = @intCast(rows), .n = @intCast(experts), .k = c.hidden, .x_stride = c.hidden, .y_stride = @intCast(experts) }, 3);
            x.groups(.{ (experts + tile - 1) / tile, (rows + tile - 1) / tile, 1 }, .{ 32, 2, 2 });
            return;
        }
    }
    x.pipe("ds_gemv_cols_bf_f32");
    x.buf(x.s.normed, 0, 0);
    x.tensor(w, 1);
    x.buf(x.s.router, 0, 2);
    x.args(fwd.GemvArgs{ .rows = @intCast(rows), .n = @intCast(experts), .k = c.hidden, .group_n = @intCast(experts), .x_stride = c.hidden, .y_stride = @intCast(experts) }, 3);
    x.groups(.{ (experts + 31) / 32, (rows + 7) / 8, 1 }, .{ 256, 1, 1 });
}

pub fn glu(x: Enc, n: usize, weighted: bool) void {
    gluTo(x, n, weighted, x.s.route_weight, x.s.gate, x.s.up, x.s.act);
}

pub fn gluTo(x: Enc, n: usize, weighted: bool, weights: Buffer, gate: Buffer, up: Buffer, act: Buffer) void {
    x.pipe("ds_swiglu");
    x.buf(gate, 0, 0);
    x.buf(up, 0, 1);
    x.buf(weights, 0, 2);
    x.buf(act, 0, 3);
    x.args(GluArgs{ .width = c.moe_inter, .weighted = @intFromBool(weighted), .limit = c.swiglu_limit }, 4);
    x.threads(.{ c.moe_inter, n, 1 }, .{ 256, 1, 1 });
}
