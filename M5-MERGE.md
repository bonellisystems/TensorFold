# m5-merge: the m5-lanes work on TensorFold 1.3.6, GLM-5.3-Flash, and Qwen3.8-27B

This branch is `ashhart/TensorFold` release 1.3.6 (`f56b1420f`) plus M5 Ultra optimizations across all three models.
It is one person's work on one machine (Mac Studio M5 Ultra, 512 GB unified memory, 80-core GPU, 1.2 TB/s rated /
1,071 GB/s measured cold DRAM bandwidth, macOS 27.2.1). Nothing here has been run on any other Mac.

It holds three model families in one binary:

1. **DeepSeek-V4.1-Flash (`zig/src/families/deepseek_v41_metal/`, `zig/kernels/metal/deepseek/m5_affine_mm.metal`, `m5_affine_mm_i8.h`, `v41_attend_nax.metal`)**:
   64-stream exact and wide rounds, Wave 1 bit-exact bandwidth kernels (`tf_row_projection_woa`, vectorized `uint4`
   loads/qdot16, direct FP4 e8m0 scale decode, batched Markov draft `ds_markov_batch`, `wide_draft_rows=16`, 16-thread
   Engram gather, `<32`-tok cached-prefix bypass and sub-batched `prefillMany`), Wave 3 Metal 4.1 NAX 8-SG `BM=128`
   double-buffered kernels (`tf_affine_mm_128`, `tf_affine_gather_128`, `tf_affine_gather_scatter_128`,
   `tf_affine_gather_glu_128` for folded FP4, symmetric INT8, and 4-bit g64 with late TGEM unpack + hardware `dextents`
   bounds + vectorized `am_spread4`/`uint4`/`bfloat4` loads and stores + 1-barrier double-buffered `am_k_loop`, informed
   by Apache-2.0 Metal 4 MPP patterns in `incoai/splash` and `mlx-serve`), single-read batched `.lasts` LM head
   (`ds_take_rows` + one batched projection cutting 64-stream TTFT by ~130–200 ms), Wave 4 bandwidth & Metal 4.1 NAX
   optimizations (single-read `ds_markov_batch` `MARKOV_S_BLK=16`, 32-thread parallel Engram gather, `ds_hc_step` TGEM
   cache + 1-read `ds_rms` + vectorized `XR=4` `ds_hc_expand_mix_rows`, Split-K saturation guard `>= 160` TGs + lower
   `dense128`/`denseBatch128` threshold + dead-SG `if (live > 0)` guard, tensor-unit wide `shared.w2`, `OFFS[experts]`
   + `.offs_end = true` bounds, Metal 4 NAX BF16 GEMM `ds_nax_bf_f32`/`bf` 32×32 & 64×64 cutting prefill `route` 7×,
   single-dispatch `ds_attend_nax_batch` + fused `ds_rope_fp8` for both wide decode AND DSpark `stageAttention` cutting
   64-stream draft rounds `22.9 -> 14.9 ms`, double-buffered 12-SG `ds_route`/`ds_route_rank` with 3× fewer barriers,
   low-register streaming FP4 auto-grouped on solo `rows >= 4`, non-symmetric 8-bit `tf_affine_mm_128` for `draftMany`
   and opt-in `TF_DS_HEAD8=1`, `O(rows)` parallel `ds_route_shared` with `core_only`, and default-ON `TF_DS_DSML_EXACT=1`
   automatically enforcing exact `k=6` MoE + exact argmax inside DSML tool-call blocks), plus opt-in max-speed knobs
   (`TF_DS_DENSE4`, `TF_DS_ATTEND_FAST`, `TF_DS_HEAD8`, `TF_DS_HYBRID`, `TF_DS_REROUTE`, `TF_DS_MOE_PRUNE`,
   `TF_DS_MOE_PRUNE_WIDE`, `TF_DS_RELAX=tgap[,norep[,solo_only]]`, `TF_DS_DSML_EXACT`).
   Default `plain_guard=false` (`TF_DS_PLAIN_GUARD=1` restores it). Mixed APFS-clone pack `efp4-g4s8-h8` (GPTQ 4-bit
   `wq_b/wo_b/wo_a` + symmetric INT8 `shared/wq_a/wkv/idx/engram` + 4-bit DSpark) runs every dense projection on INT8
   tensor units (`nax_d4` + `nax_s8`).
2. **Qwen3.8-27B (`zig/src/families/qwen27/`, `zig/src/native/qwen27_*`, `zig/src/core/lanes/open.zig`)**: bit-exact
   multi-row lane tiles (`tf_lane_reg_64m4`, verified on 26,656 pairs), batched `.prefill_many` + `openManyMtp`, fused
   `tail_argmax`, async `pending_keep`, Wave 3 depth-grouped DFlash2 batching (`TF_Q27_DRAFT_SLOTS=64`, sorting active
   proposals by depth into `<=64`-stream / `<=256`-row passes so shallow streams never pad up to deep ones), 256 logit
   rows, shared prefix tree scaling (`chain_rows`), lazy KV growth (`TF_Q27_KV_GROW=4096`), and opt-in `TF_Q27_RELAX` /
   `TF_Q27_MM=pi8` (INT8 `BM=128` prompt-only prefill keeping decode bit-exact).
3. **GLM-5.3-Flash (`zig/src/families/glm/`, `zig/src/native/glm_host.zig`, `zig/kernels/metal/glm_glue.metal`)**: wide
   drafted rounds from 2+ streams (DFlash2 unlocked for wide rounds with `TF_GLM_DFLASH_SOURCE` override + auto-chooser
   switching to wide MTP), batched `.prefill_many` (`wide_round.prefill`, slashing multi-stream TTFT 2.6–4.0×), 4K
   prompt-cache cut alignment (`prefill.zig` mark cuts + `glm_host.zig` `.prefill_step = @min(eng.chunk_rows, 4096)` +
   `.tail = true`, raising 16K–185K warm prefix-cache hits from `0–84%` to `85–97%`), indirect MoE expert tile counts
   (`glm_count_tiles` + `TF_OFFS_END`), Wave 3 native `xgrammar` logit masking (`glm_host.zig` `.structures = true` +
   `firstMasked`/`held`/`verify` masked draw, automatically disabling `relax` when grammar masks are active), Wave 3
   `BM=128` 4-bit g64 NAX prompt projections & MoE `w_down` (`M>=1024, N>=2048`), `unabsorb` fix, opt-in `TF_GLM_INT8`
   / `TF_GLM_FAST_MLA`, and opt-in `TF_GLM_MOE_PRUNE` / `TF_GLM_MOE_PRUNE_WIDE` / `TF_GLM_REROUTE` / `TF_GLM_RELAX`.
4. **Native Structured Output Grammar (`zig build grammar -Dxgrammar=DIR`)**: `libtfgrammar.dylib` (`xgrammar v0.2.8`)
   built beside `tensorfold-native`, now enabling `native_json_schema_grammar = true` across **all three models**
   (DeepSeek-V4.1-Flash, GLM-5.3-Flash, and Qwen3.8-27B — `35/35` across all 5 endpoints on `tool_audit.py`).

## Measured Results (28 Nov – 1 Dec 2026 — 5-Part Standard Benchmark, 512 tok OFF / 1024 tok ON, temp 0)

### DeepSeek-V4.1-Flash

| Pack & Mode | 1 str (OFF / ON) | 16 str (OFF) | 32 str (OFF / ON) | 64 str (OFF / ON) | Goodput SLO (TTFT <2s & >15 tok/s/str) | Cold Prefill (16K–262K) |
|---|---|---|---|---|---|---|
| Control `72a552ed` (`e2e3-p4-h8`, 4 lanes) | 87 / — | 113 | — | 113 | 4 streams | ~1,800 tok/s |
| `e2e3-p4-h8` exact (`plain_guard=false`) | 110.1 / — | 216.6 | 233.4 | 239.0 (`PASS 64/64`) | 16 streams | 3,629–3,953 tok/s |
| `efp4-p8-h8` lossless wide (`TF_DS_WIDE=1`) | 91.2 / 78.1 | 380.2 | 515.5 / 442.0 (`976 ms` TTFT) | 695.8 / 590.3 | 32 str OFF (`17.5/s`) / 16 ON | 3,360–4,165 (`3,763` @ 480K) |
| `efp4-g4s8-h8` lossless wide (Wave 3) | 93.1–99.0 / 84.9 | 370.4 | 500.7–506.1 / 454.5 (`892 / 1,205 ms`) | 708.7 / 611.7 (`1,559 ms`) | 32 str OFF (`17.3–17.7/s`) & ON (`15.5/s`) | 3,728–4,528 (`4,428` @ 262K) |
| **`efp4-g4s8-h8` lossless wide (Wave 4)** | **97.6 (100.8/s) / 85.4** | **381.3** | **527.3 / 483.0** (`871 / 1,166 ms`) | **750.1 / 671.9** (`1,514 / 2,194 ms`) | **32 str OFF (`18.3/s`) & ON (`16.2/s`)** | **3,901–4,743** (`4,628` @ 262K) |
| `efp4-p8-h8` opt-in `maxspeed-clean` | 102.0 / 98.4 | 437.9 | 580.8 / 505.2 (`973 / 1,309 ms`) | 736.7 / 651.8 | 32 str OFF (`20.2/s`) & ON (`17.0/s`) | 3,511–4,232 |
| `efp4-g4s8-h8` opt-in `maxspeed` (Wave 3) | 108.4–125.0 / 90.1–103.9 | 449.7–459.4 | 583.3 / 510.3 (`895 / 1,212 ms`) | 754.1 / 664.3 | 32 str OFF (`20.1/s`) & ON (`17.0/s`) | 3,748–4,535 (`106.4` dec @ 262K) |
| **`efp4-g4s8-h8` opt-in `maxspeed` (Wave 4, IQ-verified)** | **117.3 (121.6/s) / 106.9 (108.9/s)** | **517.8** | **747.2 / 634.7** (`887 / 1,183 ms`) | **990.1 / 852.8** (`1,539 / 2,237 ms`) | **64 str OFF PASS (`17.6/s` mean / `16.1` min!) · 32 ON (`21.8/s`)** | **3,790–4,708** (`4,595` @ 262K) |
| `efp4-g4s8-h8` opt-in `turbo` (`OEA=1,24,9` + `core_only`, aggressive) | 141.2–145.6 / — | — | — | **1,032.3** (64 distinct, 210 tok) | — (GSM8K `-3.2%` caveat) | — |
| `e2e3-p4-h8` wide + `DENSE4=1 ATTEND_PARTS=1` | 108.2 / 91.4 | 440.7 | 589.2 / 516.1 (`971 / 1,298 ms`) | 782.6 / 668.5 | 32 str OFF (`20.9/s`) & ON (`17.1/s`) | 3,460–4,142 |

Wave 4 `efp4-g4s8-h8` **lossless wide** (`TF_DS_WIDE=1 TF_DS_DENSE4=1 TF_DS_ATTEND_FAST=1`, default `TF_DS_HYBRID=2`):
**`750.1 tok/s` OFF / `671.9 tok/s` ON @ 64** (`+41.4 / +60.2 tok/s` vs Wave 3 lossless — matching Wave 3 *MaxSpeed*
while 100% lossless!), **`527.3` OFF / `483.0` ON @ 32 SLO PASS**, and **`4,743.1 tok/s` cold prefill @ 131K**
(`4,627.9` @ 262K; warm cached TTFT `0.87–0.96s` through 64K, `1.04s` @ 131K = `106.2K eff tok/s`, `1.34s` @ 262K =
`165.9K eff tok/s`). Bit-exactness gate on `e2e3-p4-h8` re-verified **`PASS 1/1`, `PASS 16/16`, `PASS 64/64` (`prefix 1.0`)**;
`zig build tf-core-lane-check` PASS; `tool_audit.py --thinking-both` **`7/7` PASS**; `100%` xgrammar JSON & tools across
all 4 cells; `6/6` OFF & `6/6` ON spot; 4K PASS (`rep16=0.0`, `max_line=1`); GSM8K diagnostic **`60/60 = 100.0%`** solo
and **`246/250 = 98.4%`** wide-32.

Wave 4 `efp4-g4s8-h8` **IQ-verified opt-in `maxspeed`** (`TF_DS_WIDE=1 TF_DS_DENSE4=1 TF_DS_ATTEND_FAST=1 TF_DS_HEAD8=1
TF_DS_HYBRID=0 TF_DS_REROUTE=2,24,9 TF_DS_MOE_PRUNE=0.14,4,0.20,2,0 TF_DS_RELAX=0.45,2048`, `TF_DS_DSML_EXACT=1` default):
first run on Mac Studio M5 Ultra to **PASS 64-stream Goodput SLO OFF** (**`990.1 tok/s` agg**, **`17.6 tok/s/str` mean /
`16.1` min**, **`1,539 ms` TTFT p95 < 2s**, `+31.3%` vs Wave 3 MaxSpeed), **`747.2` OFF / `634.7` ON @ 32** (`+28.1% /
+24.4%`), **`852.8` ON @ 64** (`+28.4%`), **`121.6` OFF / `108.9` ON per-stream solo**, **`4,708 tok/s` cold prefill @ 131K**.
`DSML_EXACT=1` completely resolved Wave 3 MaxSpeed's `off_short` structured-output dip: **`7/7` `tool_audit --thinking-both`
PASS** (`0` DSML leaks, `0` invalid JSON) and **`100%` JSON (`3/3`) & Tools (`2/2`) across ALL 4 cells** (`off_short`,
`off_long`, `on_short`, `on_long`), `6/6` OFF & ON spot, 4K PASS (`rep16=0.0`, `max_line=1` both OFF & ON). Paired IQ
(`conc=32` vs lossless `g4s8-wide-w2`, zero statistically significant degradation): HumanEval **`160/164 = 97.6%`**
(`+0.0 ± 0.9 pp, p=1.000`), MMLU-Pro **`426/500 = 85.2%`** (`+0.8 ± 1.1 pp, p=0.597`), GSM8K **`244/250 = 97.6%`**
(`-1.2 ± 0.7 pp, p=0.250`). Aggressive opt-in `OEA=1,24,9 + core_only(mink=2) + RELAX=1.8,2048` reaches `145.6` solo /
`1,032.3 tok/s` @ 64 distinct (`7/7` tool audit, `85.0%` MMLU-Pro, `97.0%` HumanEval) with a measured `-3.2%` GSM8K
arithmetic tradeoff (`239/250`, `p=0.021`).

### Qwen3.8-27B (100% Bit-Exact Default + `TF_Q27_KV_GROW=4096`)

| Mode | 1 str (OFF / ON) | 16 str (OFF / ON) | 32 str (OFF / ON) | 64 str (OFF / ON) | Goodput SLO | Prefill 16K / Warm Cache @ 64K / Peak VRAM |
|---|---|---|---|---|---|---|
| 1.3.6 baseline | 208 / — | 469 / — | 518 / — | 577 / — | 16 streams | — / — / 331.4 GiB |
| `m5-merge` v2 bit-exact (`DRAFT_SLOTS=32`) | 206–214 / 151–157 (268 code) | 514.8–518.2 / — | 526.5 / 511.3 (`1,368 / 2,000 ms`) | **696.4 / 675.6** | 32 str OFF (`21.7/s`) & ON (`17.3/s`) | 1,750 / 0% (`44.1s`) / **88.7 GiB** |
| `m5-merge` Wave 2 (`DRAFT_SLOTS=64` + 32 GiB cache) | 203.9–210.8 / 155.1–157.6 | 512.5 / 384.6 | 589.6 / 547.3 (`1,425 / 1,934 ms`) | 655.1 / 639.7 | 32 str OFF (`24.2/s`) & ON (`18.5/s`) | 1,750 / 94% (`3.68s`) / 95.7 GiB |
| **`m5-merge` Wave 3 bit-exact (depth-grouped DFlash2)** | **224.5 (232.5/s, 80 ms) / 138.6–144.9** | **512.3–534.7 / 404.1** | **567.9–594.0 / 544.9–558.4** | **653.9 / 653.7** | **32 str OFF & ON PASS** | 1,750 (`2,028` w/ opt-in `pi8`, `3.36s` 64K cache) / 99–108 GiB |
| Splash 1.7.3 (same MLX-4bit + DFlash2, 8-stream cap) | 191.7 / 132.9 | — (max 8/srv; **638.5 / 481.9 @ 8**) | — | — | 8 str (`87.7 / 64.0 tok/s/str`) | **2,908** / **2.33s (94%)** / **21.2–35.4 GiB** |

100% bit-exact (`zig build tf-core-lane-check`), **`7/7` tool-calling audit PASS** on both TensorFold and Splash 1.7.3,
`native_json_schema_grammar=true` (100% JSON/tools across all 4 cells), 100% RULER Multi-Needle & QA (16K–131K), 6/6 OFF
spot, 4K PASS (`0.0` repeat OFF & ON). Opt-in `TF_Q27_MM=pi8` lifts 16K cold prefill `+15.9%` (`1,750 -> 2,027.6 tok/s`)
and 32K `+13.8%` (`1,668 -> 1,897.3 tok/s`) and cuts 64K warm cached TTFT to `3.36s` while keeping decode bit-exact.

### GLM-5.3-Flash

| Mode | 1 str (OFF / ON) | 16 str (OFF / ON) | 32 str (OFF / ON) | 64 str (OFF / ON) | Goodput SLO | Warm Cache 16K / 131K / Native Grammar |
|---|---|---|---|---|---|---|
| 1.3.6 as released (max 16 str) | 94 / — | 155 / — | — | — | 8 streams | — / — / No |
| `m5-merge` v2 lossless wide BF16 | **98.6 / 93.0** | 206.9 / 213.2 (`978 / 825 ms`) | 305.0 / 317.0 (`1.66s`) | 435.6 / 448.9 (`3.11s`) | 8 streams (TTFT 3.2× faster) | 0% (`7.5s`) / 84% (`10.1s`) / No |
| **`m5-merge` Wave 3 opt-in `maxspeed-clean` + xgrammar** | **95.8–97.7 / 95.3–98.8** | **264.3–269.9 / 277.2–283.2** | **380.1 / 397.7** | **553.4 / 556.7** | **16 str OFF & ON PASS** | **85% (`0.99s`) / 95% (`2.98s`) / YES (`7/7` tools)** |

Wave 3 wires native `libtfgrammar.dylib` (`xgrammar v0.2.8`) into `glm-zig` (resolving the Wave 2 HTTP 400 gap and
automatically disabling `relax` under grammar masks): **`native_json_schema_grammar = true`**, **`7/7` tool-calling
audit PASS**, `100%` tools all 4 cells, 4K degeneration **`max_line=1` PASS** (improved from `max_line=6` in W2),
MMLU-Pro 100q OFF **`73.0%`** (up from `66.0%`), `6/6` OFF spot, and `BM=128` 4-bit g64 NAX prompt projections lift
16K cold prefill to **`2,271.0 tok/s`** with sub-second 16K warm TTFT (**`0.997s` OFF / `0.991s` ON**). Paired IQ
(`maxspeed-clean` vs 1.3.6 exact): HumanEval **`156/164 = 95.1%`** (`p=0.375`), GSM8K **`245/250 = 98.0%`**, MMLU-Pro
**`369/500 = 73.8%`** (`p=0.105`).

### Co-Resident Orchestrator + Worker (512 GiB M5 Ultra)

1. **Pure TensorFold + TensorFold** (`Qwen3.8-27B` port `8896` + `DeepSeek efp4-g4s8-h8` port `8895`):
   - **Memory**: `324.06 GiB` idle / **`337.86 GiB` peak GPU VRAM**, **`0.0 MB` swap**.
   - **Solo-while-resident**: DeepSeek **`100.0 tok/s`** (`95 ms`) · Qwen3.8-27B **`260.2 tok/s`** (`66 ms`).
   - **Simultaneous 4 DS + 8 Q27**: **`444.7 combined tok/s`** (`38.4/s` DS + `50.2/s` Q27).
   - **Agentic Pipeline (`xgrammar` JSON plan → 4 parallel Q27 workers)**: 2,393 tok in **`9.36s` (`255.7 eff tok/s`)**.
2. **Hybrid Splash 1.7.3 + TensorFold Wave 3** (`Splash 1.7.3 Qwen3.8-27B` port `8897` + `TensorFold DeepSeek efp4-g4s8-h8` port `8895`):
   - **Memory**: `316.52 GiB` idle / **`321.25 GiB` peak GPU VRAM** (**16.6 GiB less** than TF+TF; `48.7 MB` swap delta).
   - **Solo-while-resident**: Splash Q27 **`287.0 tok/s`** (**`45.1 ms` TTFT**) · DeepSeek `82.5 tok/s` (`94.6 ms`).
   - **Agentic Pipeline (`xgrammar` JSON plan → 4 parallel Splash Q27 workers)**: 1,793 tok in **`6.21s` (`288.8 eff tok/s`, 34% faster wall time)** (`2.35s` plan + `3.84s` 4 parallel workers).
   - **Simultaneous 4 DS + 8 Splash Q27**: `327.1 combined tok/s` (`52.1/s` Q27 + `31.9/s` DS — pure TF+TF contends more smoothly under simultaneous heavy load, while Hybrid wins sequential/pipelined agentic fan-out and VRAM).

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
  - DeepSeek (IQ-verified MaxSpeed): `TF_DS_WIDE=1 TF_DS_DENSE4=1 TF_DS_ATTEND_FAST=1 TF_DS_HEAD8=1 TF_DS_HYBRID=0 TF_DS_REROUTE=2,24,9 TF_DS_MOE_PRUNE=0.14,4,0.20,2,0 TF_DS_RELAX=0.45,2048` (`TF_DS_DSML_EXACT=1` default ON)
  - GLM: `TF_GLM_INT8=1 TF_GLM_FAST_MLA=1 TF_GLM_MOE_PRUNE=0.14,4 TF_GLM_REROUTE=4,24,17 TF_GLM_RELAX=0.35,2048`
  - Qwen27: `TF_Q27_RELAX=0.35,2048` (optional; default bit-exact is already within 4%)
