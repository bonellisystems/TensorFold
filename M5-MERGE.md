# m5-merge: the m5-lanes work on TensorFold 1.3.6, GLM-5.3-Flash, and Qwen3.8-27B

This branch is `ashhart/TensorFold` release 1.3.6 (`f56b1420f`) plus M5 Ultra optimizations across all three models.
It is one person's work on one machine (Mac Studio M5 Ultra, 512 GB unified memory, 80-core GPU, 1.2 TB/s rated /
1,071 GB/s measured cold DRAM bandwidth, macOS 27.2.1). Nothing here has been run on any other Mac.

It holds three model families in one binary:

1. **DeepSeek-V4.1-Flash (`zig/src/families/deepseek_v41_metal/`)**: 64-stream exact and wide rounds, Wave 1
   bit-exact bandwidth kernels (`tf_row_projection_woa`, vectorized `uint4` loads/qdot16, direct FP4 e8m0 scale
   decode, batched Markov draft `ds_markov_batch`, `wide_draft_rows=16`, 16-thread Engram gather, `<32`-tok
   cached-prefix bypass and sub-batched `prefillMany`), plus opt-in max-speed knobs (`TF_DS_DENSE4`, `TF_DS_REROUTE`,
   `TF_DS_MOE_PRUNE`, `TF_DS_MOE_PRUNE_WIDE`, `TF_DS_RELAX`). Default `plain_guard=false` (`TF_DS_PLAIN_GUARD=1`
   restores it).
2. **Qwen3.8-27B (`zig/src/families/qwen27/`, `zig/src/native/qwen27_*`, `zig/src/core/lanes/open.zig`)**: bit-exact
   multi-row lane tiles (`tf_lane_reg_64m4`, verified on 26,656 pairs), batched `.prefill_many` + `openManyMtp`, fused
   `tail_argmax`, async `pending_keep`, 32-stream DFlash2 batching (`TF_Q27_DRAFT_SLOTS=32`), 256 logit rows, shared
   prefix tree scaling (`chain_rows`), lazy KV growth (`TF_Q27_KV_GROW=4096`), and opt-in `TF_Q27_RELAX` / `TF_Q27_MM`.
3. **GLM-5.3-Flash (`zig/src/families/glm/`, `zig/kernels/metal/glm_glue.metal`)**: wide drafted rounds from 2+
   streams, batched `.prefill_many` (`wide_round.prefill`, slashing multi-stream TTFT 2.6–4.0×), indirect MoE expert
   tile counts (`glm_count_tiles` + `TF_OFFS_END`), `unabsorb` fix, opt-in `TF_GLM_INT8` / `TF_GLM_FAST_MLA`, and
   opt-in `TF_GLM_MOE_PRUNE` / `TF_GLM_MOE_PRUNE_WIDE` / `TF_GLM_REROUTE` / `TF_GLM_RELAX`.

## Measured Results (28 Nov 2026 — 5-Part Standard Benchmark, 512 tok OFF / 1024 tok ON, temp 0)

### DeepSeek-V4.1-Flash

| Pack & Mode | 1 str (OFF / ON) | 16 str (OFF) | 32 str (OFF / ON) | 64 str (OFF / ON) | Goodput SLO (TTFT <2s & >15 tok/s/str) | Cold Prefill (16K–262K) |
|---|---|---|---|---|---|---|
| Control `72a552ed` (`e2e3-p4-h8`, 4 lanes) | 87 / — | 113 | — | 113 | 4 streams | ~1,800 tok/s |
| `e2e3-p4-h8` exact (`plain_guard=false`) | 109 / — | 218.5 | 233.4 | 239.7 (`PASS 64/64`) | 16 streams | 3,629–3,953 tok/s |
| `efp4-p8-h8` lossless wide (`TF_DS_WIDE=1`) | **91.2 / 78.1** | **380.2** | **515.5 / 442.0** (`976 ms` TTFT) | **695.8 / 590.3** | **32 str OFF** (`17.5/s`) / 16 ON | 3,360–**4,165** (`3,763` @ 480K) |
| `efp4-p8-h8` opt-in `maxspeed-clean` | **102.0 / 98.4** | **437.9** | **580.8 / 505.2** (`973 / 1,309 ms`) | **736.7 / 651.8** | **32 str OFF (`20.2/s`) & ON (`17.0/s`)** | 3,511–**4,232** |
| `e2e3-p4-h8` wide + `DENSE4=1 ATTEND_PARTS=1` | **108.2 / 91.4** | **440.7** | **589.2 / 516.1** (`971 / 1,298 ms`) | **782.6 / 668.5** | **32 str OFF (`20.9/s`) & ON (`17.1/s`)** | 3,460–**4,142** |

Opt-in `maxspeed-clean` flags: `TF_DS_WIDE=1 TF_DS_MOE_PRUNE=0.14,4,1.0,1,0 TF_DS_REROUTE=4,24,9 TF_DS_RELAX=0.35,2048`.
Paired IQ vs `efp4-p8-h8` reference: HumanEval **`160/164 = 97.6%`** (`p=1.000`), GSM8K **`246/250 = 98.4%`**
(`p=1.000`), MMLU-Pro **`423/500 = 84.6%`** (`-2.2 pp`), 100% JSON/tools, 100% RULER Multi-Needle & QA (16K–131K),
4K long-output degeneration PASS at **`113.1 / 111.2 tok/s`** (`0.0%` repeat OFF).

### Qwen3.8-27B (100% Bit-Exact Default + `TF_Q27_KV_GROW=4096`)

| Mode | 1 str (OFF / ON) | 16 str (OFF) | 32 str (OFF / ON) | 64 str (OFF / ON) | Goodput SLO | Peak VRAM (p64) |
|---|---|---|---|---|---|---|
| 1.3.6 baseline | 208 / — | 469 | 518 | 577 | 16 streams | 331.4 GiB |
| `m5-merge` v2 bit-exact (`TF_Q27_KV_GROW=4096`) | **206–214 / 151–157** (268 code) | **514.8–518.2** | **526.5 / 511.3** (`1,368 / 2,000 ms`) | **696.4 / 675.6** | **32 str OFF (`21.7/s`) & ON (`17.3/s`)** | **88.7 GiB** (3.7× lower) |

100% bit-exact (`tf-core-lane-check` + identical hashes across `N=1/16/32`), 100% JSON/tools across all 4 cells,
100% RULER Multi-Needle & QA (16K–131K), 6/6 spot checks (OFF), 4K long-output PASS at `244.5 tok/s` (`0.0%` repeat).
Note: `TF_Q27_MM=i8` was tested and found 19–49% slower than bit-exact `lane_projection` (`BM=644`) across all decode
widths; default bit-exact mode is fastest for serving.

### GLM-5.3-Flash

| Mode | 1 str (OFF / ON) | 16 str (OFF / ON) | 32 str (OFF / ON) | 64 str (OFF / ON) | Goodput SLO | Cold Prefill (16K–185K) |
|---|---|---|---|---|---|---|
| 1.3.6 as released (max 16 str) | 94 / — | 155 / — | — | — | 8 streams | ~1,200 tok/s |
| `m5-merge` v2 lossless wide BF16 | **98.6 / 93.0** | 206.9 / 213.2 (`978 / 825 ms` TTFT) | **305.0 / 317.0** (`1.66s` TTFT) | **435.6 / 448.9** (`3.11s` TTFT) | 8 streams (TTFT 2.6–3.2× faster) | 1,856–1,972 tok/s |
| `m5-merge` v2 opt-in `maxspeed-clean` | **98.0–107.5 / 99.4** | **271.1 / 277.3** (`913 / 906 ms` TTFT) | **387.4 / 404.1** (`1.54s` TTFT) | **543.0 / 561.9** (`2.86s` TTFT) | **16 str OFF (`18.1/s`) & ON (`18.3/s`)** | 2,171–**2,307** tok/s |

Opt-in `maxspeed-clean` flags: `TF_GLM_INT8=1 TF_GLM_FAST_MLA=1 TF_GLM_MOE_PRUNE=0.14,4 TF_GLM_REROUTE=4,24,17 TF_GLM_RELAX=0.35,2048`.
Paired IQ vs 1.3.6 exact (`glm-exact-136`): HumanEval **`156/164 = 95.1%`** (`+1.8 ± 1.4 pp, p=0.375`), GSM8K
**`245/250 = 98.0%`** (0 cut), MMLU-Pro **`369/500 = 73.8%`** (`-2.6 ± 1.5 pp, p=0.105`, non-significant), 100% RULER
Multi-Needle & QA (16K–131K), 100% tool calling, 6/6 spot checks (OFF), 4K degeneration PASS (`0.0018` / `0.0` repeat).
More aggressive `glm-maxspeed-agg` (`PRUNE=0.15,4 REROUTE=3,24,17 RELAX=0.50,2048`) reaches `115.7` (N=1) / `401`
(N=32) / `548` (N=64) on diverse sweeps, with a statistically significant MMLU-Pro drop (`360/500 = 72.0%`, `-4.4 pp, p=0.008`).

## How to run it

Build with Zig 0.17:

```
zig build tf-core-lane-check && zig build native -Dcpu=native -p zig-out-m5
```

- **DeepSeek-V4.1-Flash (lossless wide)**: `TF_DS_WIDE=1 tensorfold-native serve --port 8895 --context 524288 --parallel 64 --thinking --thinking-reserve 0 --prompt-cache-gib 24 --prompt-cache-over-cap PACK`
- **Qwen3.8-27B (bit-exact)**: `TF_Q27_KV_GROW=4096 tensorfold-native serve --port 8895 --context 65536 --parallel 64 --drafter DFLASH2 PACK`
- **GLM-5.3-Flash (lossless BF16)**: `tensorfold-native serve --port 8895 --context 262144 --parallel 64 PACK`
- **Opt-in max-speed knobs** (all OFF by default):
  - DeepSeek: `TF_DS_WIDE=1 TF_DS_MOE_PRUNE=0.14,4,1.0,1,0 TF_DS_REROUTE=4,24,9 TF_DS_RELAX=0.35,2048` (plus `TF_DS_DENSE4=1 TF_DS_ATTEND_PARTS=1` for 4-bit dense packs)
  - GLM: `TF_GLM_INT8=1 TF_GLM_FAST_MLA=1 TF_GLM_MOE_PRUNE=0.14,4 TF_GLM_REROUTE=4,24,17 TF_GLM_RELAX=0.35,2048`
  - Qwen27: `TF_Q27_RELAX=0.35,2048` (optional; default bit-exact is already within 4%)
