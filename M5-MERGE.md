# m5-merge: the m5-lanes work on TensorFold 1.3.6, GLM-5.3-Flash, and Qwen3.8-27B

This branch is `ashhart/TensorFold` release 1.3.6 (`f56b1420f`) plus a few commits. It is one person's work on one
machine (Mac Studio M5 Ultra, 512 GB). Nothing here has been run on any other Mac.

It holds three things:

1. **The `m5-lanes` DeepSeek-V4.1-Flash family, moved onto 1.3.6** (`zig/src/families/deepseek_v41_metal/`), plus its
   own copies of the four core files it had changed (`m5_affine_mm`, `m5_row_projection`, `m5_simd_qmm`,
   `m5_simd_qmm_bits`). Exact-mode `plain_guard` defaults to `false` (`TF_DS_PLAIN_GUARD=1` restores it), recovering
   the full `m5-lanes` exact speed on 1.3.6. One binary serves DeepSeek-V4.1-Flash at 64 streams and everything 1.3.6
   serves. See `M5-LANES.md` on the `m5-lanes` branch for the original DeepSeek work.
2. **GLM-5.3-Flash shared rounds past 16 streams, wide drafts from 2+ streams, `unabsorb` fix, and opt-in INT8 /
   Fast MLA** (under `zig/src/families/glm/` and `zig/kernels/metal/`).
3. **Qwen3.8-27B bit-exact multi-row lane tiles (`tf_lane_reg_64m4`), 16-stream DFlash2 batching, batched early
   absorb, and opt-in `TF_Q27_MM`** (under `zig/kernels/metal/core/lane_projection.metal`, `zig/src/core/`,
   `zig/src/families/qwen27/`, and `zig/src/native/qwen27_*`).

## What it measures

Total completion tokens / wall seconds, temperature 0, thinking off, every request sent at once.

**GLM-5.3-Flash**, pack `TensorFold/GLM-5.3-Flash-MLX-4bit-MTP`, 300 tokens a reply, tok/s:

| streams | 1 | 8 | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|---|
| 1.3.6 as released | 94 | 141 | 155 | | | | |
| wide rounds, a row a stream | 93 | 142 | 155 | 238 | 334 | 461 | 603 |
| wide rounds + drafts (default BF16, `--parallel 16` enabled) | 93 | 143 | 215–218 | 312 | 410 | 518 | 596 |
| opt-in `TF_GLM_INT8=1` | 94 | 143 | 218 | 318 | 432 | 544 | 621 |

Prompt processing: about `2,020–2,050` prompt tok/s at `14k–166k` tokens by default (`1.3.6` as built: `~1,200` on
this machine), and **`2,334–2,461` tok/s** with opt-in `TF_GLM_INT8=1 TF_GLM_FAST_MLA=1`.

**DeepSeek-V4.1-Flash**, public pack `e2e3-p4-h8`, 512 tokens a reply, tok/s at 16 / 32 / 64 streams:
- Exact mode (`plain_guard=false`): **`218.5 / 233.4 / 239.7`** (matches `m5-lanes` `217 / 230 / 240`; `PASS 64/64`
  bit-identical to control on `bench.py`).
- Wide mode (`TF_DS_WIDE=1`): **`415.1 / 557.9 / 728.6`** (single run; quality pack `efp4-p8-h8`: `364 / 496 / 668`).

**Qwen3.8-27B**, pack `TensorFold/Qwen3.8-27B-MLX-4bit` with DFlash2 drafter, 512 tokens a reply, 100% bit-exact:

| streams | 1 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|
| 1.3.6 baseline | 208 | 428 | 469 | 518 | 577 | 670 |
| `m5-merge` (`TF_LANE_REG_BM=644`, 16-stream DFlash2, batched absorb) | 208 | 434 | 518 | 589 | 664 | 702 |

Prefill (`16k / 32k / 64k`): `1,797 / 1,693 / ~1,250` tok/s exact, and **`1,902 / 1,788 / 1,576`** with opt-in
`TF_Q27_MM=i8`.

## What the commits do

- **DeepSeek exact-mode fix.** `m5-merge` had `.plain_guard = true` on `deepseek_v41_metal/backend.zig`, costing 5–7%
  in exact mode (`222` vs `240` at 64 streams). Changing the default to `false` (`TF_DS_PLAIN_GUARD=1` to re-enable)
  restores full `m5-lanes` speed while remaining bit-identical (`PASS 64/64`).
- **GLM wide rounds & drafts (`>=2` streams).** Wide rounds (`n >= 2` slots, previously only `--parallel > 16`) run
  on the prompt chunk's tensor-unit kernels with per-stream KDA/MLA launches (`glm_kda_streams`,
  `glm_sparse_nax_streams`) and MTP drafting inside wide rounds. `unabsorb` is also routed off 1.3.6's 1.7× slower
  `core/affine_mm` kernel onto `old_mm`/`int8_mm`. Switches: `TF_GLM_WIDE=0`, `TF_GLM_WIDE_DRAFTS=0`,
  `TF_GLM_OLD_MM=0`, `TF_GLM_PLAIN_GUARD=0`.
- **GLM opt-in INT8 & Fast MLA.** `TF_GLM_INT8=1` (or `prompt` for prompt chunks only) runs 4-bit/64 projections on
  `m5_affine_mm` INT8 64×64 tensor-unit tiles. `TF_GLM_FAST_MLA=1` uses 1 bf16 probability part in `glm_absorb_nax`
  and `glm_sparse_nax` instead of 3. Both default OFF.
- **Qwen3.8-27B bit-exact multi-row tiles & 16-stream DFlash2.** Adds `tf_lane_reg_32/64/64m2/64m4/128m2` in
  `lane_projection.metal` (default `TF_LANE_REG_BM=644`: 64-row, 4-tile-group kernel for `33 <= rows <= 256`, verified
  bit-exact on 26,656 pairs via `zig build tf-core-lane-check`), removes the 16-row dispatch loop in DFlash2
  callbacks/backend, raises DFlash2 batch cap and default `TF_Q27_DRAFT_SLOTS` from `8 -> 16`, enables
  `TF_Q27_DFLASH_ABSORB_BATCH` by default, and batches per-stream `absorbEarly` into a single GPU commit/wait
  (`absorbEarlyBatch`). Opt-in `TF_Q27_MM=bf16|i8|pi8` switches projections to `m5_affine_mm` 64×64 tiles (default
  OFF, bit-exact).

## How to run it

Build as upstream (`zig build native -Dcpu=native`), then:

```
tensorfold-native serve --port 8895 --name GLM-5.3-Flash --context 65536 --temperature 0 --parallel 64 PACK
```

For 128 streams and more use `--parallel 256 --context 262144 --max-connections 1024
--max-connections-per-address 1024` (with a 65,536-token pool only 128 streams are admitted at a time) and start
connections a few milliseconds apart: the listen backlog holds 128.

## Caveats & quality checks

- **GLM-5.3-Flash quality (graded on 27 Nov):** Paired against 1.3.6 exact (`glm-exact-136`):
  - Default wide BF16 (`TF_GLM_INT8=0`): MMLU-Pro reasoning 500 = `76.4%` vs `76.4%` at 2,048 cap (`+0.0 ± 1.4`,
    `p=1.00`), `77.8%` vs `79.0%` with `--long 8192` (`-1.2 ± 1.4`, `p=0.46`); MMLU-Pro 1-token 2,000 = `55.4%` vs
    `55.2%` (`99.55%` identical answers); HumanEval 164 = `93.9%` vs `93.3%` (`p=1.00`).
  - Opt-in `TF_GLM_INT8=1 TF_GLM_FAST_MLA=1`: MMLU-Pro reasoning 500 = `75.0%` at 2,048 cap (`-1.4 ± 1.5`, `p=0.44`),
    `77.0%` with `--long 8192` (`-2.0 ± 1.5`, `p=0.22`); MMLU-Pro 1-token 2,000 = `55.9%` (`+0.7 ± 0.5`, `p=0.19`);
    HumanEval 164 = `93.9%` (`p=1.00`).
  - Both INT8 and Fast MLA remain opt-in (OFF by default).
- A GLM wide round is a throughput mode: replies can part from 1.3.6 at near ties while staying coherent. Mixed-load
  soak (`glm_soak.py`, 160 requests, 48 at a time): `160/160` (`221` BF16 / `228.7` INT8 tok/s).
- Qwen3.8-27B default mode (`TF_Q27_MM` unset) is 100% bit-exact against 1.3.6 (`tf-core-lane-check` + identical
  output hashes).
- At 256 GLM streams drafting gains nothing over plain wide rounds (`596` vs `603` BF16; `621` INT8).
