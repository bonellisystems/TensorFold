# m5-merge: the m5-lanes work on TensorFold 1.3.6, GLM-5.3-Flash, and Qwen3.8-27B

This branch is `ashhart/TensorFold` release 1.3.6 (`f56b1420f`) plus M5 Ultra optimizations across all three models.
It is one person's work on one machine (Mac Studio M5 Ultra, 512 GB unified memory, 80-core GPU, 1.2 TB/s rated /
1,071 GB/s measured cold DRAM bandwidth, macOS 27.2.1). Nothing here has been run on any other Mac.

It holds three model families in one binary:

1. **DeepSeek-V4.1-Flash (`zig/src/families/deepseek_v41_metal/`, `zig/kernels/metal/deepseek/v41_attend_nax.metal`)**:
   64-stream exact and wide rounds, Wave 1 bit-exact bandwidth kernels (`tf_row_projection_woa`, vectorized `uint4`
   loads/qdot16, direct FP4 e8m0 scale decode, batched Markov draft `ds_markov_batch`, `wide_draft_rows=16`, 16-thread
   Engram gather, `<32`-tok cached-prefix bypass and sub-batched `prefillMany`), plus opt-in max-speed knobs
   (`TF_DS_DENSE4`, `TF_DS_ATTEND_FAST`, `TF_DS_REROUTE`, `TF_DS_MOE_PRUNE`, `TF_DS_MOE_PRUNE_WIDE`, `TF_DS_RELAX`).
   Default `plain_guard=false` (`TF_DS_PLAIN_GUARD=1` restores it). Mixed APFS-clone pack `efp4-g4s8-h8` (GPTQ 4-bit
   `wq_b/wo_b/wo_a` + symmetric INT8 `shared/wq_a/wkv/idx/engram` + 4-bit DSpark) runs every dense projection on INT8
   tensor units (`nax_d4` + `nax_s8`).
2. **Qwen3.8-27B (`zig/src/families/qwen27/`, `zig/src/native/qwen27_*`, `zig/src/core/lanes/open.zig`)**: bit-exact
   multi-row lane tiles (`tf_lane_reg_64m4`, verified on 26,656 pairs), batched `.prefill_many` + `openManyMtp`, fused
   `tail_argmax`, async `pending_keep`, 32–64 stream DFlash2 batching (`TF_Q27_DRAFT_SLOTS=64`), 256 logit rows, shared
   prefix tree scaling (`chain_rows`), lazy KV growth (`TF_Q27_KV_GROW=4096`), and opt-in `TF_Q27_RELAX` / `TF_Q27_MM`.
3. **GLM-5.3-Flash (`zig/src/families/glm/`, `zig/src/native/glm_host.zig`, `zig/kernels/metal/glm_glue.metal`)**: wide
   drafted rounds from 2+ streams (DFlash2 unlocked for wide rounds with `TF_GLM_DFLASH_SOURCE` override + auto-chooser
   switching to wide MTP), batched `.prefill_many` (`wide_round.prefill`, slashing multi-stream TTFT 2.6–4.0×), 4K
   prompt-cache cut alignment (`prefill.zig` mark cuts + `glm_host.zig` `.prefill_step = @min(eng.chunk_rows, 4096)` +
   `.tail = true`, raising 16K–185K warm prefix-cache hits from `0–84%` to `85–97%`), indirect MoE expert tile counts
   (`glm_count_tiles` + `TF_OFFS_END`), `unabsorb` fix, opt-in `TF_GLM_INT8` / `TF_GLM_FAST_MLA`, and opt-in
   `TF_GLM_MOE_PRUNE` / `TF_GLM_MOE_PRUNE_WIDE` / `TF_GLM_REROUTE` / `TF_GLM_RELAX`.
4. **Native Structured Output Grammar (`zig build grammar -Dxgrammar=DIR`)**: `libtfgrammar.dylib` (`xgrammar v0.2.8`)
   built beside `tensorfold-native`, enabling `native_json_schema_grammar = true` on DeepSeek-V4.1-Flash and
   Qwen3.8-27B (`glm-zig` does not yet wire `response_format` logit masking).

## Measured Results (28–30 Nov 2026 — 5-Part Standard Benchmark, 512 tok OFF / 1024 tok ON, temp 0)

### DeepSeek-V4.1-Flash

| Pack & Mode | 1 str (OFF / ON) | 16 str (OFF) | 32 str (OFF / ON) | 64 str (OFF / ON) | Goodput SLO (TTFT <2s & >15 tok/s/str) | Cold Prefill (16K–262K) |
|---|---|---|---|---|---|---|
| Control `72a552ed` (`e2e3-p4-h8`, 4 lanes) | 87 / — | 113 | — | 113 | 4 streams | ~1,800 tok/s |
| `e2e3-p4-h8` exact (`plain_guard=false`) | 109 / — | 218.5 | 233.4 | 239.7 (`PASS 64/64`) | 16 streams | 3,629–3,953 tok/s |
| `efp4-p8-h8` lossless wide (`TF_DS_WIDE=1`) | 91.2 / 78.1 | 380.2 | 515.5 / 442.0 (`976 ms` TTFT) | 695.8 / 590.3 | 32 str OFF (`17.5/s`) / 16 ON | 3,360–4,165 (`3,763` @ 480K) |
| **`efp4-g4s8-h8` lossless wide (Wave 2)** | **98.4 / 87.7** | 355.7 | **496.5 / 445.8** (`951 / 1,258 ms`) | **674.5 / 606.4** (`708.7` code) | **32 str OFF (`17.0/s`) & ON (`15.2/s`)** | 3,601–**4,369** (`4,463` 64K) |
| `efp4-p8-h8` opt-in `maxspeed-clean` | 102.0 / 98.4 | 437.9 | 580.8 / 505.2 (`973 / 1,309 ms`) | 736.7 / 651.8 | 32 str OFF (`20.2/s`) & ON (`17.0/s`) | 3,511–4,232 |
| **`efp4-g4s8-h8` opt-in `maxspeed-clean` (Wave 2)** | **125.0 / 103.9** | **459.4** | **559.4 / 490.4** (`963 / 1,266 ms`) | **743.1 / 630.2** | **32 str OFF (`19.4/s`) & ON (`16.6/s`)** | 3,212–**4,322** (`97.9` dec @ 262K) |
| `e2e3-p4-h8` wide + `DENSE4=1 ATTEND_PARTS=1` | 108.2 / 91.4 | 440.7 | 589.2 / 516.1 (`971 / 1,298 ms`) | **782.6 / 668.5** | 32 str OFF (`20.9/s`) & ON (`17.1/s`) | 3,460–4,142 |

Wave 2 `efp4-g4s8-h8` lossless wide (`TF_DS_WIDE=1 TF_DS_DENSE4=1 TF_DS_ATTEND_FAST=1`): first lossless quality pack to
pass 32-stream Goodput SLO on both Thinking OFF and Thinking ON; 87.2 tok/s decode @ 262K (99% warm hit in `1.38s`),
100% JSON & 100% tools across all 4 cells (`native_json_schema_grammar=true`), 100% RULER MN & QA (16K–131K), 6/6 OFF
& 6/6 ON spot, 4K PASS OFF & ON. Paired IQ vs `efp4-p8-h8`: HumanEval **`160/164 = 97.6%`** (`p=1.000`), GSM8K
**`247/250 = 98.8%`** (`p=1.000`), MMLU-Pro **`422/500 = 84.4%`** (`-2.4 pp, p=0.029`).
Wave 2 `efp4-g4s8-h8` opt-in `maxspeed-clean` (`+ MOEP/REROUTE/RELAX=0.35`): **`125.0 tok/s` 1-stream OFF / `103.9` ON**,
**`743.1 agg` @ 64**, paired IQ vs `p8`: HumanEval **`158/164 = 96.3%`** (`p=0.250`), GSM8K **`247/250 = 98.8%`**
(`p=1.000`), MMLU-Pro **`428/500 = 85.6%`** (`-1.2 pp, p=0.327`, non-significant), 4K PASS OFF & ON, 6/6 ON spot
(3/6 OFF spot under `RELAX=0.35`).

### Qwen3.8-27B (100% Bit-Exact Default + `TF_Q27_KV_GROW=4096`)

| Mode | 1 str (OFF / ON) | 16 str (OFF) | 32 str (OFF / ON) | 64 str (OFF / ON) | Goodput SLO | Warm Cache @ 64K / Peak VRAM |
|---|---|---|---|---|---|---|
| 1.3.6 baseline | 208 / — | 469 | 518 | 577 | 16 streams | — / 331.4 GiB |
| `m5-merge` v2 bit-exact (`DRAFT_SLOTS=32`) | 206–214 / 151–157 (268 code) | 514.8–518.2 | 526.5 / 511.3 (`1,368 / 2,000 ms`) | **696.4 / 675.6** | 32 str OFF (`21.7/s`) & ON (`17.3/s`) | 0% (`44.1s`) / **88.7 GiB** |
| **`m5-merge` Wave 2 (`DRAFT_SLOTS=64` + 32 GiB cache)** | **210.8–215.9 / 157.6** (287 code) | 512.5 (622 code) | **589.6 / 547.3** (`1,425 / 1,934 ms`) | 655.1 / 639.7 (`665` code) | **32 str OFF (`24.2/s`) & ON (`18.5/s`)** | **94% (`3.68s`, 12×)** / 95.7 GiB |

100% bit-exact (`tf-core-lane-check`), `native_json_schema_grammar=true` (100% JSON/tools across all 4 cells), 100%
RULER Multi-Needle & QA (16K–131K), 6/6 OFF spot, 4K PASS (`0.0` repeat OFF & ON).
`TF_Q27_MM=bf16`, `TF_Q27_MM=i8`, `TF_LANE_REG_BM=128/642/64` were all tested and found 15–49% slower than default
bit-exact `tf_lane_reg_64m4` (`BM=644`).

### GLM-5.3-Flash

| Mode | 1 str (OFF / ON) | 16 str (OFF / ON) | 32 str (OFF / ON) | 64 str (OFF / ON) | Goodput SLO | Warm Cache 16K / 131K / 185K |
|---|---|---|---|---|---|---|
| 1.3.6 as released (max 16 str) | 94 / — | 155 / — | — | — | 8 streams | — |
| `m5-merge` v2 lossless wide BF16 | **98.6 / 93.0** | 206.9 / 213.2 (`978 / 825 ms`) | 305.0 / 317.0 (`1.66s`) | 435.6 / 448.9 (`3.11s`) | 8 streams (TTFT 3.2× faster) | 0% (`7.5s`) / 84% (`10.1s`) / — |
| **`m5-merge` Wave 2 opt-in `maxspeed-clean`** | **97.5–107.5 / 96.5–99.4** | **268.8 / 281.2** (`920 / 906 ms`) | **382.9 / 398.0** (`1.56 / 1.53s`) | **554.1 / 557.0** (`2.88 / 2.61s`) | **16 str OFF (`17.9/s`) & ON (`18.4/s`)** | **85% (`1.04s`) / 95% (`2.98s`) / 97% (`2.85s`)** |

Wave 2 prefix-cache cut fixes 16K–185K warm TTFT by 2–26.6× (`57,983 eff tok/s` @ 185K, `99.9%` / `50 ms` on aligned
`system+user` 16K prompts) with zero cold-prefill regression (`2,177–2,264 tok/s`). Paired IQ (`maxspeed-clean` vs 1.3.6
exact): HumanEval **`156/164 = 95.1%`** (`p=0.375`), GSM8K **`245/250 = 98.0%`**, MMLU-Pro **`369/500 = 73.8%`**
(`p=0.105`), 100% RULER MN & QA (16K–131K), 100% tool calling (8/8), 6/6 OFF spot.

### Co-Resident Orchestrator + Worker (512 GiB M5 Ultra, 0.0 MB Swap)

Running **Qwen3.8-27B** (loaded first, port `8896`, `--context 32768 --parallel 16 --prompt-cache-gib 8 --prompt-cache-over-cap`,
`TF_Q27_KV_GROW=4096`) and **DeepSeek-V4.1-Flash `efp4-g4s8-h8`** (loaded second, port `8895`, `--context 131072 --parallel 8
--prompt-cache-gib 8 --prompt-cache-over-cap`, `TF_DS_WIDE=1 TF_DS_DENSE4=1 TF_DS_ATTEND_FAST=1`) simultaneously:
- **Memory**: `324.06 GiB` idle / **`337.86 GiB` peak GPU VRAM**, **`0.0 MB` swap**.
- **Solo-while-resident**: DeepSeek **`100.0 tok/s`** (`95 ms` TTFT) · Qwen3.8-27B **`260.2 tok/s`** (`66 ms` TTFT).
- **Simultaneous 4 DS + 8 Q27**: **`444.7 combined tok/s`** (`38.4/s` DS + `50.2/s` Q27).
- **Agentic Pipeline (`xgrammar` strict JSON plan → 4 parallel Q27 workers)**: 2,393 total tokens in **`9.36s` (`255.7 eff tok/s`)**.

## How to run it

Build with Zig 0.17 (plus optional `xgrammar v0.2.8` for `libtfgrammar.dylib`):

```
zig build tf-core-lane-check && zig build native -Dcpu=native -p zig-out-m5
zig build grammar -Dxgrammar=/path/to/xgrammar -p zig-out-m5
```

- **DeepSeek-V4.1-Flash (lossless wide)**: `TF_DS_WIDE=1 TF_DS_DENSE4=1 TF_DS_ATTEND_FAST=1 tensorfold-native serve --port 8895 --context 524288 --parallel 64 --thinking --thinking-reserve 0 --prompt-cache-gib 24 --prompt-cache-over-cap PACK`
- **Qwen3.8-27B (bit-exact)**: `TF_Q27_KV_GROW=4096 TF_Q27_DRAFT_SLOTS=64 tensorfold-native serve --port 8895 --context 65536 --parallel 64 --prompt-cache-gib 32 --prompt-cache-over-cap --drafter DFLASH2 PACK`
- **GLM-5.3-Flash (lossless BF16)**: `tensorfold-native serve --port 8895 --context 262144 --parallel 64 --prompt-cache-gib 32 --prompt-cache-over-cap PACK`
- **Opt-in max-speed knobs** (all OFF by default):
  - DeepSeek: `TF_DS_WIDE=1 TF_DS_DENSE4=1 TF_DS_ATTEND_FAST=1 TF_DS_MOE_PRUNE=0.14,4,1.0,1,0 TF_DS_REROUTE=4,24,9 TF_DS_RELAX=0.35,2048`
  - GLM: `TF_GLM_INT8=1 TF_GLM_FAST_MLA=1 TF_GLM_MOE_PRUNE=0.14,4 TF_GLM_REROUTE=4,24,17 TF_GLM_RELAX=0.35,2048`
  - Qwen27: `TF_Q27_RELAX=0.35,2048` (optional; default bit-exact is already within 4%)
