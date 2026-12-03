# m5-merge: the m5-lanes work on TensorFold 1.3.6, GLM-5.3-Flash, and Qwen3.8-27B

This branch is `ashhart/TensorFold` release 1.3.6 (`f56b1420f`) plus M5 Ultra optimizations across all three models.
It is one person's work on one machine (Mac Studio M5 Ultra, 512 GB unified memory, 80-core GPU, 1.2 TB/s rated /
1,071 GB/s measured cold DRAM bandwidth, macOS 27.2.1). Nothing here has been run on any other Mac.

It holds three model families in one binary:

1. **DeepSeek-V4.1-Flash (`zig/src/families/deepseek_v41_metal/`, `zig/kernels/metal/deepseek/m5_affine_mm.metal`, `m5_affine_mm_i8.h`, `m5_simd_qmm_bits.metal`, `v41_attend_nax.metal`, `v41_index.metal`, `v41_attend.metal`, `v41.metal`, `zig/src/core/lane_host_run.zig`, `zig/src/core/lanes/open.zig`)**:
   128-stream exact and wide rounds, Wave 1 bit-exact bandwidth kernels (`tf_row_projection_woa`, vectorized `uint4`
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
   automatically enforcing exact `k=6` MoE + exact argmax inside DSML tool-call blocks), and Wave 5 128-stream &
   kernel optimizations (single-dispatch `ds_kv_finish_batch`, batched `compressBatch` via `ds_put_rows_batch` /
   `ds_put_rows_f32_batch` / `ds_pool2_batch`, bit-exact short-ctx `ds_fill_picks` `<= 512` keys and batched mid-ctx
   `ds_index_scores_batch` `<= 16384` keys cutting `compress+index` 3.1×, 128-stream scaling with buffer-backed
   `attn_segs` + `8,192`-row single-pass `manyPrompts` scratch + adaptive idle burst coalescer `burst_wait_ms=3` /
   `25 ms` cap, bit-exact `-1` padding early-break & 8-SG 32-head `ds_attend_nax`/`ds_attend_nax_batch`, block-diagonal
   `simdgroup_matrix` `tf_sqw_woa` for 3–15 rows + wide single-stream NAX attention `rows >= 6`, 80-core saturation
   guard on BF16 NAX GEMM `use64`, `dense128_min=384` for non-head projections, OEA-aware `BM=64` experts at `>= 384`
   rows, and startup pre-warming of `RT=1/2` `m5_simd_qmm_bits` pipelines), and Wave 6 NAX attention fusion & 8K prefill
   chunking (`template <int FUSE>` specialized `ds_attend_nax`/`ds_attend_nax_batch` fusing forward Q-RoPE + zero-barrier
   in-place inverse O-RoPE under `#pragma clang fp contract(off)` + branchless bitwise IEEE-754 `ds_nax_e4m3_round` +
   optional `group=64` `int8` `DQ/DA/XS` (`FUSE=2`) or FP32 `XS` (`FUSE=3`) skipping `ds_rope(Q)`, `ds_rope_fp8`, `s.o`
   write, and `woA quantRows`/`rowSums` while keeping `FUSE=0` for solo `<16` rows, `8,192`-row `runEncoder` prefill
   chunks with `8,448`-row `prefill_win` ring + layer-9 two-part command-buffer split staying under macOS 27.2.1's
   `~1,000 ms` IOGPU preemption threshold while overlapping host `ahead.prepare` across Part A, direct `ds_pool2_chunk`
   saving only `<=2` boundary rows on prompts and all rows on speculative decode windows, bit-exact `MR=16` tiled
   `ds_hc_mix_part_tiled` + all-row `ds_hc_step` + `side_rows=1024`, `linearPair` shared `w1/w3` + `quantRows(s.normed)`
   overlap with `ds_sort_place`, and vectorized 8-byte `frag_get_tg` in `v41_index_nax`), and Wave 7 (`c4d1d1007`:
   NEON SIMD Engram FP8 `dequantRow` delivering `+44.1%` 4K chunk prefill, `+8.5%` 8K encoder prefill `5,545 tok/s`,
   `+25.1%` decoder tail, and `+15.1%` 16K cold prefill `3,586 -> 4,128 tok/s`; lossless adaptive solo DSpark drafting
   `TF_DS_LONG_AFTER=3` + opt-in `TF_DS_MULTI_LONG` / `TF_DS_MULTI_LONG_MAX`; opt-in native Metal `DFly2-B6`
   zero-KV-cache drafter `TF_DS_DFLY2` verified `cos=0.999985` / exact 5-slot argmax parity; and opt-in native Metal
   `R5-A@300` recurrent-depth loop adapter `TF_DS_LOOP_ADAPTER` with exact F32 `WorkspaceEntry` / `LoopCD-Hidden`,
   per-pass isolated SWA KV rings + snapshot persistence, and split-K 8-row-batched zero-barrier-side 8-site stem LoRA
   passing Gate 0 100% bit-exact), plus opt-in max-speed knobs
   (`TF_DS_DENSE4`, `TF_DS_ATTEND_FAST`, `TF_DS_HEAD8`, `TF_DS_HYBRID`, `TF_DS_REROUTE`, `TF_DS_MOE_PRUNE`,
   `TF_DS_MOE_PRUNE_WIDE`, `TF_DS_RELAX=tgap[,norep[,solo_only]]`, `TF_DS_DSML_EXACT`, `TF_DS_ENC_CHUNK`).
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
| `efp4-g4s8-h8` lossless wide (Wave 4) | 97.6 (100.8/s) / 85.4 | 381.3 | 527.3 / 483.0 (`871 / 1,166 ms`) | 750.1 / 671.9 (`1,514 / 2,194 ms`) | 32 str OFF (`18.3/s`) & ON (`16.2/s`) | 3,901–4,743 (`4,628` @ 262K) |
| `efp4-g4s8-h8` lossless wide (Wave 5, 128 slots) | 99.8 (102.3/s) / 95.3 (96.7/s) | 376.6 | 557.2 / 489.5 (`704 / 938 ms`) | 778.0 / 688.5 (`1,292 / 1,776 ms`) · 998.4 / 901.2 @ 128u | 32 str OFF (`19.1/s`) & ON (`16.5/s`) | 3,981–4,776 (`4,663` @ 262K) |
| **`efp4-g4s8-h8` lossless wide (Wave 6, 128 slots)** | **112.1 (115.4/s) / 98.4 (99.9/s)** | **392.2** | **574.1 / 501.6** (`664 / 890 ms`) | **814.2 / 722.2** (`1,216 / 1,662 ms`) · **1,061.2 / 948.3 @ 128u** | **32 str OFF (`19.7/s`) & ON (`16.9/s`)** | **3,586–5,312** (`5,189` @ 262K) |
| `efp4-p8-h8` opt-in `maxspeed-clean` | 102.0 / 98.4 | 437.9 | 580.8 / 505.2 (`973 / 1,309 ms`) | 736.7 / 651.8 | 32 str OFF (`20.2/s`) & ON (`17.0/s`) | 3,511–4,232 |
| `efp4-g4s8-h8` opt-in `maxspeed` (Wave 3) | 108.4–125.0 / 90.1–103.9 | 449.7–459.4 | 583.3 / 510.3 (`895 / 1,212 ms`) | 754.1 / 664.3 | 32 str OFF (`20.1/s`) & ON (`17.0/s`) | 3,748–4,535 (`106.4` dec @ 262K) |
| `efp4-g4s8-h8` opt-in `maxspeed` (Wave 4, IQ-verified) | 117.3 (121.6/s) / 106.9 (108.9/s) | 517.8 | 747.2 / 634.7 (`887 / 1,183 ms`) | 990.1 / 852.8 (`1,539 / 2,237 ms`) | 64 str OFF PASS (`17.6/s`) · 32 ON (`21.8/s`) | 3,790–4,708 (`4,595` @ 262K) |
| `efp4-g4s8-h8` opt-in `maxspeed` (Wave 5, 128 slots, IQ-verified) | 129.2 (134.1/s) / 107.3 (109.3/s) | 553.7 | 800.0 / 633.9 (`704 / 937 ms`) | 1,060.1 / 889.6 (`1,302 / 1,763 ms`) · 1,132.0 @ 80u · 1,320.6 / 1,129.8 @ 128u | 80 str OFF PASS (`16.0/s`, `1,612 ms`) · 64 str ON PASS (`15.0/s`, `1,763 ms`) | 3,919–4,738 (`4,626` @ 262K) |
| **`efp4-g4s8-h8` opt-in `maxspeed` (Wave 6, 128 slots, IQ-verified)** | **131.1 (136.2/s) / 108.3 (110.4/s)** | **530.0** | **776.3 / 674.3** (`660 / 888 ms`) | **1,128.5 / 937.0** (`1,212 / 2,602 ms`) · **1,164.4 @ 80u** · **1,270.8 @ 96u** · **1,421.1 / 1,202.5 @ 128u** | **80 str OFF PASS (`16.4/s`, `1,501 ms`) · 32 str ON PASS (`22.9/s`, `888 ms`)** | **4,194–5,331** (`5,204` @ 262K) |
| `efp4-g4s8-h8` opt-in `turbo` (`OEA=1,24,9` + `core_only`, aggressive) | 141.2–145.6 / — | — | — | 1,032.3 (64 distinct, 210 tok) | — (GSM8K `-3.2%` caveat) | — |
| `e2e3-p4-h8` wide + `DENSE4=1 ATTEND_PARTS=1` | 108.2 / 91.4 | 440.7 | 589.2 / 516.1 (`971 / 1,298 ms`) | 782.6 / 668.5 | 32 str OFF (`20.9/s`) & ON (`17.1/s`) | 3,460–4,142 |

Wave 6 `efp4-g4s8-h8` **lossless wide** (`TF_DS_WIDE=1 TF_DS_DENSE4=1 TF_DS_ATTEND_FAST=1`, `--parallel 128 --max-connections 256`):
breaks **1,000+ tok/s 100% lossless** at **`1,061.2 tok/s` OFF / `948.3 tok/s` ON @ 128 streams** (`+6.3% / +5.2%` vs W5),
**`814.2` / `722.2` @ 64** (`1,216 / 1,662 ms` TTFT), **`574.1` / `501.6` @ 32 SLO PASS** (`19.7 / 16.9 tok/s/str`, `664 / 890 ms`),
**`112.1` (`115.4/s`) OFF / `98.4` (`99.9/s`) ON solo**, and **`5,311.6 tok/s` cold prefill @ 131K** (`+11.2%` vs W5;
`5,188.7` @ 262K, `5,224.0` @ 65K ON; cached `262K` TTFT `1.31s` = `168.7K eff tok/s`). Bit-exact gates on `e2e3-p4-h8`:
`zig build tf-core-lane-check` PASS; `TF_DS_TAIL_CHECK=1` **0 of 58,284,452 state bytes and 0 of 258,560 logit bytes differ**
up to `16,425` rows (`8,192`-row layer-9 split); `bench.py climb --ref-label control-pico` **`PASS 1/1`, `PASS 16/16`,
`PASS 64/64` (`prefix 1.0`)** (`117.3` solo mean / `242.0` @ 64). `tool_audit.py --thinking-both` **`7/7` PASS**, `100%`
xgrammar JSON (`12/12`) & Tools (`8/8`), MMLU-Pro `78.0% OFF / 75.0% ON`, RULER `MN 4/4` & `QA PASS` `16K–131K`, `spot 6/6`,
4K PASS (`rep16=0.0/0.015`, `max_line=1`).

Wave 6 `efp4-g4s8-h8` **IQ-verified opt-in `maxspeed`** (`TF_DS_WIDE=1 TF_DS_DENSE4=1 TF_DS_ATTEND_FAST=1 TF_DS_HEAD8=1
TF_DS_HYBRID=0 TF_DS_REROUTE=2,24,9 TF_DS_MOE_PRUNE=0.14,4,0.20,2,0 TF_DS_RELAX=0.45,2048 TF_DS_DSML_EXACT=1`,
`--parallel 128 --max-connections 256`): reaches **`1,421.1 tok/s` OFF / `1,202.5 tok/s` ON @ 128 streams** (`+7.6% / +6.4%`
vs W5, `325.4 GiB` peak VRAM, `0 MiB` swap), **`1,270.8` OFF @ 96** (`14.9/s`, `1,773 ms` TTFT), **`1,164.4` OFF @ 80 Goodput
SLO PASS** (`16.4/s`, `1,501 ms`, `2.274 req/s`), **`1,128.5` OFF / `937.0` ON @ 64** (`19.6 / 16.1 tok/s/str`), **`136.2` OFF /
`110.4` ON per-stream solo**, and **`5,330.8 tok/s` cold prefill @ 131K** (`+12.5%` vs W5; `5,203.7` @ 262K, `5,232.0` @ 65K ON;
cached `262K` TTFT `1.31s` = `169.4K eff tok/s`). Verified: **`7/7` `tool_audit --thinking-both` PASS** (`0` leaks), solo GSM8K
**`59/60` (`98.3%`, `130.7 tok/s`)**, `100%` xgrammar JSON (`12/12`) & Tools (`8/8`), MMLU-Pro `77.0% OFF / 74.0% ON`, RULER
`MN 4/4` & `QA PASS` `16K–131K`, `spot 6/6`, 4K PASS (`rep16=0.0` OFF & ON). Read-only silicon telemetry (`tools/thermal_check/sensors`,
zero SMC writes, stock fans): `165.4 W` GPU p90 (`99.7%` GPUPH busy, `339.5 W` peak PD0R), `0.0%` `GPU_CLTM` (`NO_CLTM`, `P13` in
`3,333/3,333` busy samples) across `28.1 min` continuous load (`2.3%` `P11` cap over `33.5 min` Lossless Wide load at `TVS1 = 48.9 °C`
and macOS's `2,500 rpm` = `69%` stock fan limit).

Wave 5 `efp4-g4s8-h8` **lossless wide** (`TF_DS_WIDE=1 TF_DS_DENSE4=1 TF_DS_ATTEND_FAST=1`, `--parallel 128 --max-connections 256`):
**`998.4 tok/s` OFF / `901.2 tok/s` ON @ 128 streams** (`326.4 GiB` peak VRAM, `0 MiB` swap delta), **`923.4` / `811.7` @ 96**,
**`778.0` / `688.5` @ 64** (`1,292 / 1,776 ms` TTFT, `-222 / -418 ms` vs W4), **`557.2` / `489.5` @ 32 SLO PASS**
(`704 / 938 ms` TTFT), **`102.3` OFF / `96.7` ON solo** (`+10.2` ON vs W4), and **`4,776.4 tok/s` cold prefill @ 131K**
(`4,662.7` @ 262K; warm cached TTFT `0.87–1.00s` through 64K, `1.09s` @ 131K = `102.1K eff tok/s`, `1.32s` @ 262K =
`167.7K eff tok/s`). Bit-exactness gate on `e2e3-p4-h8` re-verified **`PASS 1/1`, `PASS 16/16`, `PASS 64/64` (`prefix 1.0`)**
(`115.0` solo / `240.8` @ 64); `zig build tf-core-lane-check` PASS; `tool_audit.py --thinking-both` **`7/7` PASS**;
`100%` xgrammar JSON & tools across all 4 cells; `6/6` OFF & `6/6` ON spot; 4K PASS (`rep16=0.0011/0.0`, `max_line=1`).

Wave 5 `efp4-g4s8-h8` **IQ-verified opt-in `maxspeed`** (`TF_DS_WIDE=1 TF_DS_DENSE4=1 TF_DS_ATTEND_FAST=1 TF_DS_HEAD8=1
TF_DS_HYBRID=0 TF_DS_REROUTE=2,24,9 TF_DS_MOE_PRUNE=0.14,4,0.20,2,0 TF_DS_RELAX=0.45,2048`, `TF_DS_DSML_EXACT=1` default,
`--parallel 128 --max-connections 256`): breaks **80-stream Goodput SLO OFF** (**`1,132.0 tok/s` agg**, **`16.0 tok/s/str`
mean**, **`1,612 ms` TTFT p95 < 2s**) AND **first-ever 64-stream Goodput SLO ON** (**`889.6 tok/s` agg**, **`15.0 tok/s/str`
mean**, **`1,763 ms` TTFT p95 < 2s**, `-474 ms` TTFT vs W4), scales to **`1,320.6 tok/s` OFF / `1,129.8 tok/s` ON @ 128
streams** (`+33.4% / +32.5%` over Wave 4 peaks, `326.4 GiB` peak VRAM, `0 MiB` swap delta), **`1,060.1` OFF @ 64 PASS**
(`18.3/s`, `1,302 ms`), **`800.0` OFF / `633.9` ON @ 32 PASS** (`704 / 937 ms`), **`134.1` OFF (`149 ms` TTFT) / `109.3` ON
per-stream solo** (`+12.5` solo OFF vs W4), and **`4,737.7 tok/s` cold prefill @ 131K** (`109.0 tok/s` decode @ 131K).
Verified: **`7/7` `tool_audit --thinking-both` PASS** (`0` leaks), **`100%` JSON (`3/3`) & Tools (`2/2`) across ALL 4 cells**,
`6/6` OFF & ON spot, 4K PASS (`rep16=0.0/0.0025`, `max_line=1`), `100%` RULER Multi-Needle & QA `16K–131K`, solo GSM8K
**`60/60 = 100.0%`** (`131.8 tok/s`), and unchanged Wave 4 IQ-safe lossy parameters (paired `conc=32`: HumanEval `97.6%`,
MMLU-Pro `85.2%`, GSM8K `97.6%`, zero significant degradation).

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

- **DeepSeek-V4.1-Flash (lossless wide, 128 slots)**: `TF_DS_WIDE=1 TF_DS_DENSE4=1 TF_DS_ATTEND_FAST=1 tensorfold-native serve --port 8895 --context 524288 --parallel 128 --max-connections 256 --thinking --thinking-reserve 0 --prompt-cache-gib 24 --prompt-cache-over-cap PACK`
- **Qwen3.8-27B (bit-exact)**: `TF_Q27_KV_GROW=4096 TF_Q27_DRAFT_SLOTS=64 tensorfold-native serve --port 8895 --context 65536 --parallel 64 --prompt-cache-gib 32 --prompt-cache-over-cap --drafter DFLASH2 PACK`
- **GLM-5.3-Flash (lossless BF16)**: `tensorfold-native serve --port 8895 --context 262144 --parallel 64 --prompt-cache-gib 32 --prompt-cache-over-cap PACK`
- **Opt-in max-speed knobs** (all OFF by default):
  - DeepSeek (IQ-verified MaxSpeed): `TF_DS_WIDE=1 TF_DS_DENSE4=1 TF_DS_ATTEND_FAST=1 TF_DS_HEAD8=1 TF_DS_HYBRID=0 TF_DS_REROUTE=2,24,9 TF_DS_MOE_PRUNE=0.14,4,0.20,2,0 TF_DS_RELAX=0.45,2048` (`TF_DS_DSML_EXACT=1` default ON)
  - GLM: `TF_GLM_INT8=1 TF_GLM_FAST_MLA=1 TF_GLM_MOE_PRUNE=0.14,4 TF_GLM_REROUTE=4,24,17 TF_GLM_RELAX=0.35,2048`
  - Qwen27: `TF_Q27_RELAX=0.35,2048` (optional; default bit-exact is already within 4%)
