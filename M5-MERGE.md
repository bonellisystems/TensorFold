# m5-merge: the m5-lanes work on TensorFold 1.3.6, and GLM-5.3-Flash past 16 streams

This branch is `ashhart/TensorFold` release 1.3.6 (`f56b1420f`) plus a few commits. It is one person's work on one
machine (Mac Studio M5 Ultra, 512 GB). Nothing here has been run on any other Mac.

It holds two things:

1. **The `m5-lanes` DeepSeek-V4.1-Flash family, moved onto 1.3.6** (one commit). `m5-lanes` was built on
   `BobClawblaw/TensorFold`, which shares no git history with this repository, so the family came over whole: its
   own directory (`zig/src/families/deepseek_v41_metal/`), its kernels, and its own copies of the four core files
   it had changed (`m5_affine_mm`, `m5_row_projection`, `m5_simd_qmm`, `m5_simd_qmm_bits`), so no other family's
   kernels move. One binary serves DeepSeek-V4.1-Flash at 64 streams and everything 1.3.6 serves. See `M5-LANES.md`
   on the `m5-lanes` branch for what that work is.
2. **GLM-5.3-Flash shared rounds past 16 streams** (the other commits, all under `zig/src/families/glm/` and
   `zig/kernels/metal/`).

## What it measures

Total completion tokens / wall seconds, temperature 0, thinking off, every request sent at once.

**GLM-5.3-Flash**, pack `TensorFold/GLM-5.3-Flash-MLX-4bit-MTP`, 300 tokens a reply, tok/s:

| streams | 1 | 8 | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|---|
| 1.3.6 as released | 94 | 141 | 155 | | | | |
| wide rounds, a row a stream | 93 | 142 | 155 | 238 | 334 | 461 | 603 |
| and drafts inside them (this branch's tip) | 93 | 143 | 214 | 312 | 410 | 518 | 596 |

Prompt processing: about 2,000 prompt tok/s at 18k to 144k tokens (1.3.6 as built: about 1,200 on this machine).

**DeepSeek-V4.1-Flash**, public pack `e2e3-p4-h8`, 512 tokens a reply, tok/s at 16 / 32 / 64 streams: exact
202 / 214 / 222, wide (`TF_DS_WIDE=1`) 416 / 556 / 718. On `m5-lanes` itself: exact 217 / 230 / 240, wide
413 / 544 / 717. Exact streams are 5 to 7% slower on this base; the cause has not been looked into. Every exact
text equals the control's at 1, 16 and 64 streams.

## What the GLM commits do

- **Wide rounds.** As released, a GLM decode round shares 16 rows between all streams and reads every weight once
  a row, so 16 streams are 16 plain rows: 155 tok/s at most. Here a round of more than 16 rows goes through the
  prompt chunk's tensor-unit kernels, which read the weights once for all rows; what belongs to one stream (its
  KDA state step, MLA cache writes, key list, attention) runs for all streams in one launch a layer
  (`glm_kda_streams`, `glm_sparse_nax_streams`). On with `--parallel` above 16; `TF_GLM_WIDE=0` turns it off.
- **Drafts inside wide rounds.** A stream's rows in a round are its pending token and its MTP head's drafts; the
  head runs on the same kernels for every stream at once; a stream whose drafts missed has its kept rows stepped
  again in one launch a layer. `TF_GLM_WIDE_DRAFTS=0`: a row a stream. `TF_GLM_WIDE_DEPTH` caps the drafts (7).
- **The older tensor-unit kernels for 4-bit products.** 1.3.6's `core/affine_mm` kernels ran GLM's prompt chunks
  1.7 times slower on this machine than the kernels `m5-lanes` was built on; GLM's chunks and wide rounds use the
  older ones here (`TF_GLM_OLD_MM=0`: 1.3.6's). Replies after long prompts are the same text either way.

## How to run it

Build as upstream (`zig build native -Dcpu=native`), then:

```
tensorfold-native serve --port 8895 --name GLM-5.3-Flash --context 65536 --temperature 0 --parallel 64 PACK
```

For 128 streams and more use `--parallel 256 --context 262144 --max-connections 1024
--max-connections-per-address 1024` (with a 65,536-token pool only 128 streams are admitted at a time) and start
connections a few milliseconds apart: the listen backlog holds 128.

## Caveats

- A wide round is a throughput mode. At 16 streams and fewer the text is the row kernels'; past that a reply can
  part from it at a near tie between two tokens and stays coherent. With drafts on against off, 38 of 48
  concurrent replies were identical and the other 10 identical for their first 80% or more.
- GLM's answers have not been graded on this branch (no MMLU-Pro run yet).
- A mixed-load soak (160 requests, 48 at a time, some sampled, some with 6,000-token prompts) passes 160 of 160.
- At 256 streams drafting gains nothing (596 against 603): one row a stream already reads nearly every expert.
- Servers started with 16 slots or fewer behave as 1.3.6 does.
