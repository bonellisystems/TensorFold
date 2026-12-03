//! Native Metal DFly2-B6 drafter (AngelSlim/DS-V4.1-Flash-DFly2-B6):
//! 3 MoE draft layers sharing target KV (layers 28/32/36 windows + layer 20 compressed latents)
//! and target top-512 sparse picks (zero drafter KV cache, zero condition() pass),
//! MTP slot-0 fusion, TreeFlash HiddenStatesCorrection, and DSV41AttentiveCorrection.
const std = @import("std");
const mtl = @import("metal");
const Model = @import("model.zig").Model;
const st = @import("state.zig");
const wts = @import("weights.zig");
const c = @import("config.zig");
const fwd = @import("forward.zig");
const Enc = fwd.Enc;
const moe = @import("moe.zig");
const DraftSeg = @import("draft.zig").DraftSeg;

const mask_token: u32 = 128799;

const DFlyAttnSeg = extern struct {
    ring: u64,
    comp: u64,
    picks: u64,
    win_end: i32,
    chunks: i32,
};

const DFlyAttnArgs = extern struct {
    ring: i32,
    window: i32,
    picks: i32,
    nblk: i32,
    scale: f32,
    each: i32,
    split_chunks: i32,
    inv_rope: i32,
};

const DFlySlotArgs = extern struct {
    slot: i32,
    eps: f32,
};

const DFlyBlockAttnArgs = extern struct {
    slot: i32,
    scale: f32,
};

comptime {
    std.debug.assert(@sizeOf(DFlyAttnSeg) == 32);
    std.debug.assert(@sizeOf(DFlyAttnArgs) == 32);
}

/// One DFly2-B6 round across `reqs.len` streams in a single GPU command buffer (zero CPU-GPU syncs across slots 1..5).
pub fn draftMany(m: *Model, ds: *st.Scratch, reqs: []const DraftSeg) !void {
    const df = &(m.weights.dfly2 orelse return error.NoDraftHead);
    const n_str = reqs.len;
    const rows = c.dfly_block * n_str;
    if (n_str == 0 or n_str > fwd.max_segs or rows > ds.rows) return error.DeepseekRowsExceeded;

    const pool = mtl.objc.Pool.push();
    defer pool.pop();

    const ids = ds.ids.slice(u32, rows);
    const pos = ds.pos.slice(i32, rows);
    const row_seg = ds.row_seg.slice(u8, rows);
    const prev_ids = ds.dfly_prev_ids.slice(u32, n_str);
    const slot_pos = ds.dfly_slot_pos.slice(i32, c.dfly_block * n_str);
    const valid = ds.dfly_valid.slice(i32, n_str);
    const chain = ds.draft_ids.slice(u32, n_str * c.dfly_block);

    for (reqs, 0..) |r, i| {
        const anchor_pos = r.at + 1;
        @memset(row_seg[i * c.dfly_block ..][0..c.dfly_block], @intCast(i));
        ids[i * c.dfly_block] = r.token;
        for (ids[i * c.dfly_block + 1 ..][0..c.dfly_drafts]) |*v| v.* = mask_token;
        for (0..c.dfly_block) |k| {
            const p: i32 = @intCast(anchor_pos + k);
            pos[i * c.dfly_block + k] = p;
            slot_pos[k * n_str + i] = p;
        }
        prev_ids[i] = r.token;
        valid[i] = @intFromBool(anchor_pos > 0);
        chain[i * c.dfly_block] = r.token;
        const h_src = r.cache.dfly_hidden orelse return error.NoDraftHead;
        @memcpy((ds.dfly_htarget.contents() + i * c.hidden * 2)[0 .. c.hidden * 2], h_src.contents()[0 .. c.hidden * 2]);
    }
    for (ds.pre[0].slice(f32, rows * c.hc), 0..) |*v, i| v.* = if (i % c.hc == 0) 1 else 0;
    @memset(ds.img.slice(i32, rows), 0);

    var cb = m.queue.commandBuffer();
    var e = cb.compute(.concurrent);
    fwd.pending_expand = false;
    fwd.pending_topk = 0;
    fwd.clearMixes();

    const units6 = fwd.wide and rows >= fwd.wide_draft_rows;
    const x6: Enc = .{ .ep = &e, .cbp = &cb, .m = m, .s = ds, .rows = rows, .base = reqs[0].at + 1, .units = units6, .split = units6 and fwd.split_depth, .draft_head8 = true };
    const rows5 = c.dfly_drafts * n_str;
    const units5 = fwd.wide and rows5 >= fwd.wide_draft_rows;
    const x5: Enc = .{ .ep = &e, .cbp = &cb, .m = m, .s = ds, .rows = rows5, .base = reqs[0].at + 1, .units = units5, .split = units5 and fwd.split_depth, .draft_head8 = true };
    const unitsN = fwd.wide and n_str >= fwd.wide_draft_rows;
    const xN: Enc = .{ .ep = &e, .cbp = &cb, .m = m, .s = ds, .rows = n_str, .base = reqs[0].at + 1, .units = unitsN, .split = unitsN and fwd.split_depth, .draft_head8 = true };

    const freq = m.freq_compressed;
    const attn_scale: f32 = 1.0 / @sqrt(@as(f32, c.head_dim));

    // 1. Token embeddings for [anchor, MASK, MASK, MASK, MASK, MASK] across all 4 mHC copies
    x6.pipe("ds_embed");
    x6.buf(ds.ids, 0, 0);
    x6.tensor(m.weights.embed, 1);
    x6.buf(ds.x, 0, 2);
    x6.threads(.{ c.hidden, rows, 1 }, .{ 256, 1, 1 });

    // 2. MTP slot-0 fusion: slot0 += gate * eh_proj(enorm(E(anchor)) :: hnorm(target_final_normed[anchor-1]))
    xN.pipe("ds_dfly_mtp_prep");
    xN.buf(ds.x, 0, 0);
    xN.buf(ds.dfly_htarget, 0, 1);
    xN.tensor(df.mtp_fusion.enorm, 2);
    xN.tensor(df.mtp_fusion.hnorm, 3);
    xN.buf(ds.dfly_mtp_in, 0, 4);
    xN.args(@as(f32, c.norm_eps), 5);
    xN.groups(.{ 2, n_str, 1 }, .{ 256, 1, 1 });

    xN.linear(df.mtp_fusion.eh_proj, ds.dfly_mtp_in, 0, ds.branch, 0, n_str);

    xN.pipe("ds_dfly_mtp_add");
    xN.buf(ds.x, 0, 0);
    xN.buf(ds.branch, 0, 1);
    xN.tensor(df.mtp_fusion.gate, 2);
    xN.buf(ds.dfly_valid, 0, 3);
    xN.threads(.{ c.hidden, n_str, 1 }, .{ 256, 1, 1 });

    // 3. Three DFly2 MoE layers (paired with target layers [28, 32, 36])
    for (&df.layers, 0..) |*l, k| {
        x6.boundary(l.hc_attn, ds.pre[0], ds.pre[1], l.attn_norm);
        dflyLayerAttention(x6, l, reqs, k, freq, attn_scale);
        x6.expand();
        x6.boundary(l.hc_ffn, ds.pre[1], ds.pre[0], l.ffn_norm);
        try moe.moe(x6, &l.moe, c.draft_topk, c.draft_experts);
        x6.expand();
    }

    // 4. Final norm -> ds.normed [6*N, 5120], copy to ds.dfly_h_out, and compute hc.hidden_norm -> ds.dfly_h_norm
    x6.boundary(null, ds.pre[0], ds.pre[1], df.final_norm);

    x6.pipe("ds_copy_rows");
    x6.buf(ds.normed, 0, 0);
    x6.buf(ds.dfly_h_out, 0, 1);
    x6.args(@as(i32, c.hidden), 2);
    x6.threads(.{ c.hidden, rows, 1 }, .{ 256, 1, 1 });

    x6.with();
    x6.rms(ds.normed, 0, df.hc.hidden_norm, ds.dfly_h_norm, 0, rows, c.hidden);

    // Extract slots 1..5 of dfly_h_norm into contiguous [5*N, 5120] for batched *_h projections
    x5.pipe("ds_dfly_hc_extract_slots");
    x5.buf(ds.dfly_h_norm, 0, 0);
    x5.buf(ds.dfly_h_slots, 0, 1);
    x5.threads(.{ c.hidden, rows5, 1 }, .{ 256, 1, 1 });

    // 5. Batched *_h projections for HiddenStatesCorrection & DSV41AttentiveCorrection (computed ONCE across all slots!)
    const hc = &df.hc;
    x5.linearPair(hc.gate_proj_h, hc.up_proj_h, ds.dfly_h_slots, 0, ds.dfly_gate_h, ds.dfly_up_h, rows5);
    x5.with();
    x5.gemv(true, hc.attn.block_gate_h, ds.dfly_h_slots, 0, c.hidden, ds.dfly_bgate_h, 0, rows5, c.heads, c.hidden, c.heads);
    x5.linear(hc.attn.q_in_h, ds.dfly_h_slots, 0, ds.dfly_qin_h, 0, rows5);
    x6.linear(hc.attn.kv_in_h, ds.dfly_h_norm, 0, ds.dfly_kvin_h, 0, rows);

    // 6. Slot 0 block key: embed_norm(anchor) -> kv_in_e -> BKEYS[slot 0] (reused by slot 1!)
    xN.with();
    xN.pipe("ds_dfly_hc_embed_norm");
    xN.buf(ds.dfly_prev_ids, 0, 0);
    xN.tensor(m.weights.embed, 1);
    xN.tensor(hc.embed_norm, 2);
    xN.buf(ds.dfly_e_norm, 0, 3);
    xN.args(@as(f32, c.norm_eps), 4);
    xN.groups(.{ n_str, 1, 1 }, .{ 256, 1, 1 });

    xN.linear(hc.attn.kv_in_e, ds.dfly_e_norm, 0, ds.dfly_kvin_e, 0, n_str);

    xN.pipe("ds_dfly_hc_kv_finish");
    xN.buf(ds.dfly_kvin_h, 0, 0);
    xN.buf(ds.dfly_kvin_e, 0, 1);
    xN.tensor(hc.attn.kv_norm, 2);
    xN.buf(ds.dfly_slot_pos, 0, 3);
    xN.buf(freq, 0, 4);
    xN.buf(ds.dfly_bkeys, 0, 5);
    xN.args(DFlySlotArgs{ .slot = 0, .eps = c.norm_eps }, 6);
    xN.groups(.{ n_str, 1, 1 }, .{ 256, 1, 1 });

    // Prepare AttentiveCorrection context descriptors ONCE (target layer 36 = index 2, nblk=0, each=1, inv_rope=0)
    const acorr_seg_base = c.stages * fwd.max_segs;
    const acorr_max_chunks = fillAttnSegs(xN, ds, reqs, 2, 0, acorr_seg_base);

    // 7. Sequential slots 1..5 (slot_m1 = 0..4), zero CPU-GPU syncs!
    for (1..c.dfly_block) |slot| {
        const slot_m1 = slot - 1;
        const pos_off = slot * n_str * 4;
        if (slot >= 2) {
            xN.pipe("ds_dfly_hc_embed_norm");
            xN.buf(ds.dfly_prev_ids, 0, 0);
            xN.tensor(m.weights.embed, 1);
            xN.tensor(hc.embed_norm, 2);
            xN.buf(ds.dfly_e_norm, 0, 3);
            xN.args(@as(f32, c.norm_eps), 4);
            xN.groups(.{ n_str, 1, 1 }, .{ 256, 1, 1 });
        }

        // All *_e projections (kv_in_e skipped on slot 1: anchor == prev[0] == prev[1])
        xN.linearPair(hc.gate_proj_e, hc.up_proj_e, ds.dfly_e_norm, 0, ds.dfly_gate_e, ds.dfly_up_e, n_str);
        xN.with();
        xN.gemv(true, hc.attn.block_gate_e, ds.dfly_e_norm, 0, c.hidden, ds.dfly_bgate_e, 0, n_str, c.heads, c.hidden, c.heads);
        xN.linear(hc.attn.q_in_e, ds.dfly_e_norm, 0, ds.dfly_qin_e, 0, n_str);
        if (slot >= 2) {
            xN.linear(hc.attn.kv_in_e, ds.dfly_e_norm, 0, ds.dfly_kvin_e, 0, n_str);
        }

        // SwiGLU activation + q_norm + block key finish in parallel
        xN.pipe("ds_dfly_hc_swiglu");
        xN.buf(ds.dfly_gate_h, 0, 0);
        xN.buf(ds.dfly_gate_e, 0, 1);
        xN.buf(ds.dfly_up_h, 0, 2);
        xN.buf(ds.dfly_up_e, 0, 3);
        xN.buf(ds.act, 0, 4);
        xN.args(@as(i32, @intCast(slot_m1)), 5);
        xN.threads(.{ c.hidden, n_str, 1 }, .{ 256, 1, 1 });

        xN.with();
        xN.pipe("ds_dfly_hc_qin_norm");
        xN.buf(ds.dfly_qin_h, 0, 0);
        xN.buf(ds.dfly_qin_e, 0, 1);
        xN.tensor(hc.attn.q_norm, 2);
        xN.buf(ds.qr, 0, 3);
        xN.args(DFlySlotArgs{ .slot = @intCast(slot_m1), .eps = c.norm_eps }, 4);
        xN.groups(.{ n_str, 1, 1 }, .{ 256, 1, 1 });

        xN.with();
        xN.pipe("ds_dfly_hc_kv_finish");
        xN.buf(ds.dfly_kvin_h, 0, 0);
        xN.buf(ds.dfly_kvin_e, 0, 1);
        xN.tensor(hc.attn.kv_norm, 2);
        xN.buf(ds.dfly_slot_pos, pos_off, 3);
        xN.buf(freq, 0, 4);
        xN.buf(ds.dfly_bkeys, 0, 5);
        xN.args(DFlySlotArgs{ .slot = @intCast(slot), .eps = c.norm_eps }, 6);
        xN.groups(.{ n_str, 1, 1 }, .{ 256, 1, 1 });

        // down_proj and wq_b (serialized when NAX uses s.dq/s.sums)
        xN.linear(hc.down_proj, ds.act, 0, ds.dfly_down, 0, n_str);
        xN.linear(hc.attn.wq_b, ds.qr, 0, ds.q, 0, n_str);

        // AttentiveCorrection context attention over target layer 36 (no block keys, no inv_rope yet)
        const ac_args = DFlyAttnArgs{
            .ring = st.ring,
            .window = c.window,
            .picks = st.picks,
            .nblk = 0,
            .scale = attn_scale,
            .each = 1,
            .split_chunks = st.split_chunks,
            .inv_rope = 0,
        };
        if (n_str > 32 and m.kernels.dfly_attend_nax_batch_raw != null) {
            xN.skipAs("ds_attend_nax");
            xN.ep.*.setPipeline(m.kernels.dfly_attend_nax_batch_raw.?);
            xN.buf(ds.q, 0, 0);
            xN.buf(ds.dfly_bkeys, 0, 1);
            xN.tensor(hc.attn.attn_sink, 2);
            xN.buf(ds.o, 0, 3);
            xN.args(ac_args, 4);
            xN.buf(ds.dfly_slot_pos, pos_off, 5);
            xN.buf(freq, 0, 6);
            xN.buf(ds.dfly_segs, acorr_seg_base * @sizeOf(DFlyAttnSeg), 7);
            xN.groups(.{ c.heads / 32, n_str, 1 }, .{ 256, 1, 1 });
        } else {
            if (acorr_max_chunks > 0) {
                xN.pipe("ds_dfly_attend_split");
                xN.buf(ds.q, 0, 0);
                xN.buf(ds.dfly_bkeys, 0, 1);
                xN.buf(ds.attn_po, 0, 2);
                xN.buf(ds.attn_ml, 0, 3);
                xN.args(ac_args, 4);
                xN.buf(ds.dfly_slot_pos, pos_off, 5);
                xN.buf(freq, 0, 6);
                xN.buf(ds.dfly_segs, acorr_seg_base * @sizeOf(DFlyAttnSeg), 7);
                xN.groups(.{ c.heads / 16, acorr_max_chunks, n_str }, .{ 16 * 32, 1, 1 });
            }
            xN.pipe("ds_dfly_attend_merge");
            xN.buf(ds.attn_po, 0, 0);
            xN.buf(ds.attn_ml, 0, 1);
            xN.tensor(hc.attn.attn_sink, 2);
            xN.buf(ds.o, 0, 3);
            xN.args(ac_args, 4);
            xN.buf(ds.dfly_slot_pos, pos_off, 5);
            xN.buf(freq, 0, 6);
            xN.buf(ds.dfly_segs, acorr_seg_base * @sizeOf(DFlyAttnSeg), 7);
            xN.groups(.{ c.heads, n_str, 1 }, .{ c.head_dim, 1, 1 });
        }

        // Gated causal intra-block attention over BKEYS[0..slot] + add to O + inverse RoPE
        xN.pipe("ds_dfly_hc_block_attn");
        xN.buf(ds.q, 0, 0);
        xN.buf(ds.dfly_bkeys, 0, 1);
        xN.tensor(hc.attn.block_rel_bias, 2);
        xN.tensor(hc.attn.block_sink, 3);
        xN.buf(ds.dfly_bgate_h, 0, 4);
        xN.buf(ds.dfly_bgate_e, 0, 5);
        xN.tensor(hc.attn.block_gate_bias, 6);
        xN.buf(ds.o, 0, 7);
        xN.buf(ds.dfly_slot_pos, pos_off, 8);
        xN.buf(freq, 0, 9);
        xN.args(DFlyBlockAttnArgs{ .slot = @intCast(slot), .scale = attn_scale }, 10);
        xN.groups(.{ c.heads, n_str, 1 }, .{ c.head_dim, 1, 1 });

        // Grouped output projection wo_a -> wo_b
        xN.woA(hc.attn.wo_a, n_str);
        xN.linear(hc.attn.wo_b, ds.oa, 0, ds.branch, 0, n_str);

        // Combine h_out + down_proj + acorr -> ds.normed
        xN.pipe("ds_dfly_hc_final_add");
        xN.buf(ds.dfly_h_out, 0, 0);
        xN.buf(ds.dfly_down, 0, 1);
        xN.buf(ds.branch, 0, 2);
        xN.buf(ds.normed, 0, 3);
        xN.args(@as(i32, @intCast(slot_m1)), 4);
        xN.threads(.{ c.hidden, n_str, 1 }, .{ 256, 1, 1 });

        // Target LM head -> argmax + probability -> GPU PREV_IDS for next slot
        xN.linear(m.weights.head, ds.normed, 0, ds.logits, 0, n_str);

        xN.pipe("ds_dfly_pick");
        xN.buf(ds.logits, 0, 0);
        xN.buf(ds.draft_ids, 0, 1);
        xN.buf(ds.dfly_prev_ids, 0, 2);
        xN.buf(ds.draft_probs, 0, 3);
        xN.args([2]i32{ c.vocab, @intCast(slot_m1) }, 4);
        xN.groups(.{ n_str, 1, 1 }, .{ 1024, 1, 1 });
    }

    e.end();
    cb.commit();
    cb.wait();
    if (cb.status() != .completed) {
        if (cb.failure()) |why| std.log.err("deepseek_v41: DFly2 draft failed: {s}", .{why});
        return error.DeepseekGpuFailed;
    }

    for (reqs, 0..) |r, i| {
        @memcpy(r.out[0..c.dfly_drafts], chain[i * c.dfly_block + 1 ..][0..c.dfly_drafts]);
        if (r.probs) |p| @memcpy(p[0..c.dfly_drafts], ds.draft_probs.slice(f32, (i + 1) * 8)[i * 8 ..][0..c.dfly_drafts]);
    }
}

fn fillAttnSegs(x: Enc, ds: *st.Scratch, reqs: []const DraftSeg, target_idx: usize, nblk: usize, seg_base: usize) usize {
    const target_layer = c.dfly_targets[target_idx];
    const kv_src_idx = c.kv_sources.len - 1; // layer 20 (ratio 1)
    const descs = ds.dfly_segs.slice(DFlyAttnSeg, seg_base + reqs.len)[seg_base..];
    var res_ids: [fwd.max_segs * 3]mtl.objc.Id = undefined;
    var n_res: usize = 0;
    var max_chunks: usize = 0;
    for (reqs, 0..) |r, i| {
        const win_buf = r.cache.windows[target_layer];
        const comp_buf = r.cache.sources[kv_src_idx].latents;
        const picks_buf = r.cache.dfly_picks.?[target_idx];
        const win_end: i32 = @intCast(r.at);
        const nwin: usize = if (win_end >= 0) @min(c.window, @as(usize, @intCast(win_end)) + 1) else 0;
        const seen_picks: usize = if (win_end >= 0) @min(st.picks, @as(usize, @intCast(win_end)) + 1) else 0;
        const nkeys = nwin + nblk + seen_picks;
        const chunks: usize = if (nkeys == 0) 0 else (nkeys + 15) / 16;
        if (chunks > max_chunks) max_chunks = chunks;
        descs[i] = .{
            .ring = win_buf.gpuAddress(),
            .comp = comp_buf.gpuAddress(),
            .picks = picks_buf.gpuAddress(),
            .win_end = win_end,
            .chunks = @intCast(chunks),
        };
        res_ids[n_res] = win_buf.id;
        res_ids[n_res + 1] = comp_buf.id;
        res_ids[n_res + 2] = picks_buf.id;
        n_res += 3;
    }
    x.ep.*.useResources(res_ids[0..n_res], mtl.ResourceUsage.read);
    return max_chunks;
}

fn dflyLayerAttention(x: Enc, l: *const wts.Layer, reqs: []const DraftSeg, k: usize, freq: mtl.Buffer, attn_scale: f32) void {
    const s = x.s;
    const a = &l.attn;
    const rows = x.rows;
    x.linearPair(a.wq_a, a.wkv, s.normed, 0, s.qr, s.kv, rows);
    x.mixNow();
    x.rms(s.qr, 0, a.q_norm, s.qr, 0, rows, c.q_rank);
    x.with();
    x.pipe("ds_dfly_kv_finish");
    x.buf(s.kv, 0, 0);
    x.tensor(a.kv_norm, 1);
    x.buf(s.pos, 0, 2);
    x.buf(freq, 0, 3);
    x.args(@as(f32, c.norm_eps), 4);
    x.groups(.{ rows, 1, 1 }, .{ 256, 1, 1 });
    x.splitNow();
    x.linear(a.wq_b, s.qr, 0, s.q, 0, rows);

    const seg_base = k * fwd.max_segs;
    const max_chunks = fillAttnSegs(x, s, reqs, k, c.dfly_block, seg_base);
    const aa = DFlyAttnArgs{
        .ring = st.ring,
        .window = c.window,
        .picks = st.picks,
        .nblk = c.dfly_block,
        .scale = attn_scale,
        .each = c.dfly_block,
        .split_chunks = st.split_chunks,
        .inv_rope = 1,
    };
    if (rows > 32 and x.m.kernels.dfly_attend_nax_batch != null) {
        x.skipAs("ds_attend_nax");
        x.ep.*.setPipeline(x.m.kernels.dfly_attend_nax_batch.?);
        x.buf(s.q, 0, 0);
        x.buf(s.kv, 0, 1);
        x.tensor(a.sink, 2);
        x.buf(s.o, 0, 3);
        x.args(aa, 4);
        x.buf(s.pos, 0, 5);
        x.buf(freq, 0, 6);
        x.buf(s.dfly_segs, seg_base * @sizeOf(DFlyAttnSeg), 7);
        x.groups(.{ c.heads / 32, rows, 1 }, .{ 256, 1, 1 });
    } else {
        x.pipe("ds_dfly_attend_split");
        x.buf(s.q, 0, 0);
        x.buf(s.kv, 0, 1);
        x.buf(s.attn_po, 0, 2);
        x.buf(s.attn_ml, 0, 3);
        x.args(aa, 4);
        x.buf(s.pos, 0, 5);
        x.buf(freq, 0, 6);
        x.buf(s.dfly_segs, seg_base * @sizeOf(DFlyAttnSeg), 7);
        x.groups(.{ c.heads / 16, max_chunks, rows }, .{ 16 * 32, 1, 1 });
        x.pipe("ds_dfly_attend_merge");
        x.buf(s.attn_po, 0, 0);
        x.buf(s.attn_ml, 0, 1);
        x.tensor(a.sink, 2);
        x.buf(s.o, 0, 3);
        x.args(aa, 4);
        x.buf(s.pos, 0, 5);
        x.buf(freq, 0, 6);
        x.buf(s.dfly_segs, seg_base * @sizeOf(DFlyAttnSeg), 7);
        x.groups(.{ c.heads, rows, 1 }, .{ c.head_dim, 1, 1 });
    }
    x.woA(a.wo_a, rows);
    x.linear(a.wo_b, s.oa, 0, s.branch, 0, rows);
}
