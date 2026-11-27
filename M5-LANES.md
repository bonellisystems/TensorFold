# m5-lanes: DeepSeek-V4.1-Flash on a Mac Studio M5 Ultra, to 64 streams

This branch is 37 commits (38 with this note) on top of `BobClawblaw/TensorFold` branch `deepseek-v41-main` at
`72a552ed`. It is one person's work on one machine (Mac Studio M5 Ultra, 512 GB), aimed at decode throughput of
DeepSeek-V4.1-Flash: one stream first, then as many streams as the GPU carries. Nothing here has been run on any
other Mac.

Compare view: `deepseek-v41-main...m5-lanes`. Every commit message says what it changes and what was measured; the
commits are small enough to read one at a time. Almost all of it is in `zig/src/families/deepseek_v41_metal/` and
`zig/kernels/metal/{core,deepseek}/` (24 files, about 5,000 lines added).

## What it measures

The stream climb of the tf-vs-pico protocol: stream i's prompt is `"Variant {i}. "` + one code prompt, 512 tokens
each, temperature 0, total completion tokens / wall. One build (`9e91d8fc`), three packs. tok/s:

| pack | bytes read a token | one stream: prose / code / agentic / json | exact 16 / 32 / 64 streams | wide 16 / 32 / 64 streams |
|---|---|---|---|---|
| public `e2e3-p4-h8` (2/3-bit experts, 4-bit dense) | 6.0 GB | 80.8 / 112.5 / 108.6 / 144.9 | 213.5 / 230.8 / 239.5 | 397.7 / 544.0 / 705.4 |
| `efp4-p4-h8` (the release's fp4 experts, 4-bit dense) | 7.9 GB | 67.7 / 97.4 / 96.0 / 120.6 | 168.6 / 183.9 / 192.0 | 348.4 / 488.0 / 663.1 |
| `efp4-p8-h8` (the release's fp4 experts, 8-bit dense) | 11.2 GB | 60.1 / 87.9 / 81.8 / 107.9 | 168.6 / 181.8 / 189.6 | 349.9 / 514.9 / 673.1 |

Prompt processing on the same build and packs, one request: 3,600 to 4,400 prompt tok/s from 16k to 256k tokens,
3,100 to 3,400 at 973,030 tokens (about five minutes to the first token).

"Exact" means each stream's text equals what the control build (`72a552ed`) writes for that prompt alone. "Wide"
(`TF_DS_WIDE=1`) runs shared rounds on the tensor-unit tiles: faster, and the text can differ from the control's at
near ties. The control build serves 4 streams; the cap here is 64.

## How to run it

Build as upstream (`zig build native -Doptimize=ReleaseFast -Dcpu=native`), then serve as upstream with a larger
`--parallel`:

```
tensorfold-native serve --port 8895 --name DeepSeek-V4.1-Flash --context 524288 --temperature 0 --parallel 64 PACK
TF_DS_WIDE=1 tensorfold-native serve ... --parallel 64 PACK      # wide shared rounds
```

`TF_DS_ROUNDS=1` logs each shared round's parts and times; `TF_DS_PROFILE=1` prints a load-time profile of the
kernels. Most other `TF_DS_*` switches turn one change off, so its worth can be measured again.

## Repeating the 64-stream comparison

Run on 27 Nov 2026, one after another on one machine, each server started fresh. The pack is the public
`BobClawblaw/DeepSeek-V4.1-Flash-1017-TensorFold-e2e3-p4-h8`; the client is `tools/m5_stream_climb.py` in this
branch (standard library only; the same requests as the table above).

| build | 16 | 32 | 64 streams, tok/s |
|---|---|---|---|
| control, `deepseek-v41-main` at `72a552ed` (serves 4 at a time) | | | 113.1 (4 streams: 111.5) |
| this branch at `8c255f8e`, exact (the default) | 217.3 | 229.9 | 239.6 |
| this branch at `8c255f8e`, wide (`TF_DS_WIDE=1`) | 413.4 | 543.7 | 717.0 |

So at 64 streams the exact decode changes are 2.1 times the control, and wide rounds are 3.0 times exact.

The server, the same line for all three (`BIN` is the build's `zig-out/native/bin/tensorfold-native`; the wide run
sets `TF_DS_WIDE=1` in front of it; `TENSORFOLD_LIBTURBOJPEG` pointed at a libturbojpeg dylib, as upstream needs):

```
$BIN serve --host 127.0.0.1 --port 8895 --name DeepSeek-V4.1-Flash --context 524288 --max-tokens 32768 \
  --temperature 0 --parallel 64 --keep-warm 86400 --no-update-check --thinking --thinking-reserve 49152 \
  --loop-guard --prompt-cache-gib 6 --prompt-cache-over-cap PACK
```

The client, once the server answers `/health`:

```
python3 tools/m5_stream_climb.py --levels 16,32,64        # the control: --levels 4,64
```

Both builds: `zig build native -Doptimize=ReleaseFast -Dcpu=native` (zig 0.17.0).

**`ashhart/TensorFold` `main` could not be put in this table.** Tried the same day at `6345c5bb8`
(v1.3.6 + 327 commits), built the same way:

- `tensorfold-native serve ... --parallel 64 PACK` with `TF_EXPERIMENTAL=deepseek` stops with "no TensorFold
  release serves deepseek_v41 checkpoints yet".
- `tensorfold-dsv41` (`zig build dsv41-metal-serve`), same arguments and `TF_EXPERIMENTAL=deepseek`, stops with
  "the DeepSeek-V4.1 Metal engine cannot load PACK (MissingField)": its Metal engine lists the format `fp8` (the
  release checkpoint), not this pack.
- Its Metal entry caps the slots at 16 (`metal/entry.zig`: `@min(o.lanes, 16)`), so `--parallel 64` would serve 16
  at a time on any checkpoint.
- On the release checkpoint (`deepseek-ai/DeepSeek-V4.1-Flash-1017`) it stopped at `MissingTensor`
  (`layers.1.engram.q_weight`): this machine's copy lacks the two Engram shards (47 and 48, 203 GB), so that run
  has not been made. It would be a different pack from the rows above.

## What the commits do, in order of what they bought

**Streams sharing a forward (the 16, 32, then 64 stream caps).** Upstream shares a forward among up
to 4 streams (`max_streams = 4`). Here the cap is 64 and more of a round is shared: the streams' attention side by
side, each stream's per-step work (window keys, compressors, indexers) batched, every stream's draft pass in one
batch, several short prompts admitted in one pass. Rounds are timed at load for the stream and row counts they will
see (to 64 streams' 384 rows), and the scheduler prices windows from those times. Commits `7e3ce82e`, `30acae3c`,
`ae35aed1`, `ff226ef3`, `bb2f7cad`, `4f587fb7`, `2bf18e5c`.

**Wide rounds on the tensor units (`TF_DS_WIDE`).** A shared round's dense projections, attention, routed experts
and shared expert on `core/affine_mm`'s int8 tiles, from 2 streams and 16 rows up; experts with one or two slots
stay on the row kernels beside the tiles (`TF_DS_HYBRID`). This is where 64 streams reach 660 to 705 tok/s.
Commits `30acae3c`, `ff226ef3`, `5e533151`, `f1d0e3f5`, `15550938`, `2d95d0d4`, `a139efbf`.

**The routed experts' gathers.** They dispatch exactly the tiles their rows route (counted by the sort's scan); a
leaner kernel for units of two slots; scales and biases coded a byte a group at load, the same values.
Commits `e6776374`, `d968237d`, `f86a04c5`.

**One stream.** Windows sized by each draft's landing chance (the head's probability, calibrated and kept current;
`TF_DS_CONF`), windows of copied drafts past the head's width, a window's greedy tokens picked on the GPU instead of
reading 129,280 logits a row on the host, a forward sent to the GPU in parts so the CPU encodes the next part while
the first runs. Commits `c53ea214`, `411523c3`, `8f518062`, `7d89aa2a`, `f1b62bfd`.

**Prompt processing.** The split attention dispatches only the chunks its rows can see and reads query fragments at
each block of keys; a boundary under 96 rows as one stage; a prompt pass's decoder layers run over the tail of the
rows the later layers can still reach, not all of them; a prompt chunk's 8-bit dense projections on the int8 tiles.
Commits `d968237d`, `c52c3ae1`, `30dd27fa`, `00d5c394`, `eefe769f`, `3916d80d`.

**The release's own expert weights (fp4).** Routed experts kept as the release holds them (fp4 e2m1 codes two a
byte, an e8m0 scale a 32 columns), on the row kernels and as int8 tiles with each weight row's scales folded into
its codes; tiles for packs whose dense projections mix 4-bit and 8-bit. These packs are built from the release by
scripts that are not in this repository. Commits `7a352f4e`, `a70fc1db`, `be74e7d4`, `c05815a2`, `fad74336`.

**Instruments.** Round timings, kernel latency and memory measurements, ablation, captures of what the dense
projections read (for GPTQ rounding) and of what a draft head trains on. Commits `0a94b4a4`, `5b72a92b`,
`06b2e7e5`, `b011700b`, `9e91d8fc`.

**Qwen3.8-27B.** One small commit (`8c255f8e`): a price for a shared round's rows past a window's widest
(`TF_Q27_ROW_MS`) and round timing (`TF_Q27_TIMES`). With it the family runs 128 streams at 670 tok/s; its verify
costs about 20 ms per 16-row tile whoever's rows they are, which is what a wider tile would fix.

## Things tried that did not pay

They are in the history because the measurements are worth having: routed slots grouped by expert on the row
kernels (slower: those kernels are compute-bound, not bandwidth-bound), expert grouping as listed kernels with
indirect dispatch (slower), a short window's shared experts on the tiles (slower), the affine tiles' x scale wider
than 32 columns on an exact engine (0 of 16 gate texts stayed the control's).

## Caveats

- Measured on one machine and one OS build. The load-time timings adapt, the fixed thresholds may not.
- Sampled requests (temperature above 0) are slow in wide serving; everything above is greedy.
- The wide mode is not bit-exact against the control; the exact mode is checked against it by text.
