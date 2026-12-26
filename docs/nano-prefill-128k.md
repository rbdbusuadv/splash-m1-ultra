# Mistral 5 Nano prefill at 128K on the M1 Ultra

On 26 December 2026, a 48-core Apple M1 Ultra with 64 GB of unified memory processed the full Nano station prompt in **142.803 s at 917.85 input tokens/s**. Joining up to four blocks cut **20.09 s** from the previous build's prefill time. It used **0.56 GiB** more peak engine memory. Both builds generated about **45.27 tokens/s**.

[All 40 requests (CSV)](nano-prefill-128k.csv) · [Original benchmark and model revisions](mistral-5-nano.md) · [Station input generator](../dev/benchmarks/nano_station.py)

## What changed in Splash

The model and quantisation stayed fixed. Two changes reduced the work needed to read a long prompt.

1. **Reuse unpacked weights.** The engine prepares weights once per chunk for eight eligible Q8_0 projection shapes. The matrix tiles reuse those weights. The first full chunk logged 172 preparation calls on both the 512-row and 2,048-row builds.
2. **Join complete blocks.** The scheduler can process up to four adjacent 512-row blocks together, including after a RAM restore. This spreads each preparation over more tokens. It preserves the opening tile, cache capture boundaries and short tails. The projections keep the 512-row split counts so larger batches preserve the order of additions. Joined chunks use four GPU command buffers, one per ten layers.

Earlier launches sometimes lost wired memory while the engine was busy near the GPU memory limit. Nano now keeps requesting GPU residency during loading and computation while it stays within budget. Under pressure or over budget it returns to the existing policy, which renews residency when idle. Both sides of each speed comparison used the same residency policy. We assign no separate speed gain to this fix.

## Cold prefill measurements

Every cold request processed **131,072 uncached input tokens** and generated **128 greedy tokens**. Each fresh process ran a separate warm-up before timing. Prefill excludes loading and warm-up. Generation covers the 127 intervals after the first output token.

### Q8_0 preparation at 512 rows

We ran A1, B1, B2, A2 to reverse the order in the second pair. Both builds included the residency fix. A used the ordinary projections and B prepared the eligible weights.

| Run | Prefill (s) | Input tok/s | Generation tok/s | Peak engine GiB |
|---|---:|---:|---:|---:|
| A1 | 171.630 | 763.69 | 45.33 | 50.41 |
| B1 | 162.849 | 804.87 | 45.25 | 50.51 |
| B2 | 162.856 | 804.83 | 45.24 | 50.51 |
| A2 | 171.635 | 763.67 | 45.37 | 50.41 |

Mean prefill throughput rose from **763.68 to 804.85 tokens/s** (+5.39%). The two pairs saved 8.781 s and 8.779 s. Peak engine memory rose by 98 MiB.

### Joining blocks with Q8_0 preparation enabled

We measured each release once in isolation and once after installation. These are separate runs from the Q8_0 comparison. The installed figures below are the basis for the headline result.

| Run | Maximum rows | Prefill (s) | Input tok/s | Generation tok/s | Peak engine GiB |
|---|---:|---:|---:|---:|---:|
| Isolated | 512 | 162.826 | 804.98 | 45.33 | 50.51 |
| Installed | 512 | 162.891 | 804.66 | 45.28 | 50.51 |
| Isolated | 2,048 | 142.787 | 917.95 | 45.41 | 51.07 |
| Installed | 2,048 | 142.803 | 917.85 | 45.27 | 51.07 |

The installed comparison shows **14.07% higher throughput** and **12.33% less prefill time**. The isolated runs saved 20.04 s. The weight preparation and block joining experiments use different baselines, so the percentage gains should not be added.

The larger setting reserves an additional 576 MiB of scratch space, including streamed input staging. Automatic context selection still chose 262,144 tokens under a 52.92 GiB engine budget. The measured 51.07 GiB peak applies to the 128K request. Memory pressure stayed normal and the system recorded zero swap-outs during the two 2,048-row runs, including startup, warm-up and replays.

## Output and cache checks

Each of the eight cold requests was followed by four RAM replays. All **40 of 40** completion texts matched the same SHA-256. Each of the 32 RAM hits reused **131,040 tokens** and processed the final **32**. No request lost its cached state or reported a replay-state publication failure. The installed 2,048-row build spent 120.7–125.9 ms on the uncached suffix. Nano supports in-process RAM replay only.

The 128-token reference ends partway through a Python program. This check establishes exact output repeatability for the benchmark. It cannot establish the correctness of a completed program or identical internal state at every position.

Separate regression checks compared the joined scheduler with the previous 512-row build. All 570 files containing final logits, KV pages and recurrent state matched byte for byte across cold and restored inputs. All nine varied prompt answers matched. The CPU suite reproduced its existing failures with no new ones. All 9,430 kernel selections and both compiled Metal libraries were unchanged. CPU layout comparisons also matched for Qwen4 NVFP4 and Muse BF16.

## Repeating the 128K check

This branch contains the pinned input, the replay client and the measurements. **The measured Nano engine is separate.** Running the commands below requires a compatible engine for the live check. The input can be verified offline.

| Setting | Value |
|---|---|
| Target | Mistral 5 Nano 95B-A7B Unbound, two-shard MXFP4_MOE GGUF, [model and tokeniser revisions](mistral-5-nano.md#conditions-and-limits) |
| Serving | One request at a time, full GPU share, Neural Engine off, disk cache off, direct decoding |
| Memory | FP8 E4M3 KV, 262,144-token limit, streamed input embeddings via `SPLASH_NANO_STREAM_EMBEDDINGS=1` |
| Prefill | `SPLASH_NANO_PREFILL_ROWS=2048` on the measured release. Default 512. The engine accepts 1,024 or 2,048 only on a 48-core M1 Ultra with the Neural Engine off. |
| Input SHA-256 | `202cadf77ef42726a0e773a46f49423d7c6bc6a88edbb73dac8ec4cef7f6c431` over the JSON token array |
| Answer SHA-256 | `f3a2b4a80cca5dc1cdf5d5c0c56978083b888c6c357aa2181efc7f5c893130d5` over the UTF-8 completion text |

Verify the token array with Python 3.10 or newer.

```sh
python3 dev/benchmarks/nano_station.py
```

For the live check, start a fresh isolated engine with the settings above. Check the startup log for `Nano prefill configured rows=2048`. Set `ORIGIN` to the engine's numeric loopback HTTP origin with its port. Run the [replay client](replay-128k.md) once per fresh process.

```sh
python3 dev/benchmarks/replay_128k.py nano --run "$ORIGIN"
```

On the first full chunk, confirm that the engine logs `Nano prefill rows=2048 gguf_q80_prepare=172`. The client checks cold and cached answers against each other. Compare each trial's `output_sha256` with the reference above as well.

In the CSV, `ttft_s` includes queueing. A blank cold throughput field marks a RAM hit, whose prefill time covers only the suffix.
