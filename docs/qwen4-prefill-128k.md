# Qwen4 prefill at 128K on the M1 Ultra

The [qualified source](https://github.com/rbdbusuadv/splash-m1-ultra/tree/e63db21ec5e4edadedb10501ebc85cd01b5e2df2) averaged **1,421.08 input tokens/s**, or **92.23 s** to process the pinned 131,072-token prompt. A separate cold confirmation took 92.116 s at 1,422.90 tokens/s. That confirmation is excluded from the paired results.

[Per-request measurements](qwen4-prefill-128k.csv) · [Station prompt generator](../dev/benchmarks/qwen4_128k.py) · [Reproduce the comparison](#reproduce-the-comparison)

## Public comparison

As of 25 December 2026, this fork delivered the **fastest publicly documented full 128K cold prefill we found** for Qwen4-35B-A3B on an Apple M1 Ultra with 48 GPU cores and 64 GB of unified memory. We compared single requests that processed all 131,072 input tokens from scratch. We excluded shorter prompts, cached extensions and results that reported only the configured context limit.

| Qwen4-35B-A3B configuration | Input tokens/s | Prompt |
|---|---:|---|
| [Splash Unbound oQ45](qwen4-prefill-128k.csv), mean of two cold runs | **1,421.08** | Station report |
| [oMLX oQ4e FP16 MTP](https://omlx.ai/benchmarks/performance/dw5cgk6p), SpecPrefill off | 1,207 | Python code |

The [oMLX result with SpecPrefill enabled](https://omlx.ai/benchmarks/performance/zo1ppblh) reached 1,212 input tokens/s. We list it separately because it used selective prefill. The prompts and quantisations differed across engines, so these public results cannot isolate the effect of the engine alone. The matched tests below measure the two changes in this fork.

## Two changes, measured separately

**AF8G64 weight preparation.** The [projection change](https://github.com/rbdbusuadv/splash-m1-ultra/commit/98707720ff1615f48bc1dc6648623c3436cb2c45) unpacks each eligible weight segment once per chunk. The 64-row tiles reuse it from existing scratch. The path covers GDN inputs, attention inputs, their output projections and the hyper-connection up projection. It requires a 48-core Apple7 GPU, target prefill, matching dimensions and offsets, and complete tiles. It leaves the draft and decode selectors unchanged.

**Two-row Gated DeltaNet (GDN) scan.** The [scan change](https://github.com/rbdbusuadv/splash-m1-ultra/commit/e63db21ec5e4edadedb10501ebc85cd01b5e2df2) lets each lane update two recurrent state rows with the same key and query data. A threadgroup still covers 16 state rows, with 64 threads instead of 128. Scan blocks hold eight tokens. The runtime follows upstream `7c1b920d`, and the test from `8c87b46f` splits at token 1,001 to exercise a partial block. The fork retains its 4,096-token prefill chunks.

| Experiment | Mean control | Mean candidate | Throughput gain | Mean time saved |
|---|---:|---:|---:|---:|
| AF8G64 preparation | 1,317.51 tok/s | 1,400.02 tok/s | 6.26% | 5.863 s |
| Two-row GDN with AF8G64 enabled | 1,398.79 tok/s | 1,421.08 tok/s | 1.59% | 1.470 s |

We ran A1, B1, B2, A2 in each experiment. A is the control and B the candidate. Each arm started a fresh process with its own empty persistent cache. The second experiment remeasured the first optimisation as its control. The percentages use separate baselines.

| Experiment | Run | Cold prefill (s) | Prefill (tok/s) | Generation (tok/s) |
|---|---|---:|---:|---:|
| AF8G64 | A1 | 99.456 | 1,317.89 | 126.79 |
| AF8G64 | B1 | 93.620 | 1,400.05 | 132.53 |
| AF8G64 | B2 | 93.623 | 1,399.99 | 132.09 |
| AF8G64 | A2 | 99.513 | 1,317.13 | 132.73 |
| GDN | A1 | 93.728 | 1,398.43 | 121.97 |
| GDN | B1 | 92.257 | 1,420.73 | 130.49 |
| GDN | B2 | 92.211 | 1,421.43 | 129.48 |
| GDN | A2 | 93.680 | 1,399.15 | 128.99 |

The two AF8G64 gains were 82.16 and 82.86 tok/s against a 0.76 tok/s difference between control runs. The GDN gains were 22.30 and 22.28 tok/s against a 0.72 tok/s control difference. For GDN, prefill time fell by 1.471 and 1.468 seconds. The controls differed by 0.048 seconds.

## Output, memory and replay

- Each run generated 128 greedy tokens on a cold request, four RAM hits and one SSD hit after restarting the server. All 48 completions matched the original reference. Every hit reused 126,976 tokens and processed the final 4,096. The separate confirmation also matched the reference.
- Each matched request accepted 101 of 187 draft tokens over 27 cycles. Peak engine memory was 26.31 GiB on cold requests and 26.51 GiB across each series.
- In the GDN comparison, mean generation changed from 125.48 to 129.98 tok/s cold, 131.83 to 132.50 on RAM hits and 126.20 to 121.72 after SSD restore. All three differences fell within the corresponding control ranges. The first cold control had unusually high file reads. These runs establish a prefill gain only.
- The 128K station score check compared 65 positions over a vocabulary of 248,320. All 16,140,800 FP32 values were byte-identical. The updated GDN tests also matched single-pass output across the mid-block split. CPU regression testing reproduced the known failure list, including 70 engine failures, with no new failures.
- The 128-token answer tests output stability on this prompt. It ends before the requested program is complete. See the [separate full-program test](https://github.com/rbdbusuadv/splash-m1-ultra/blob/c96e52f723aac0fa2ca60b6a44a620988d58cb69/docs/qwen4-preserve-cold.md#complete-program-check) for the earlier cold replay build.

The CSV contains eight matched runs with six requests each and one independent confirmation. Cold prefill throughput is blank for replays. Their prefill time covers the uncached suffix only. TTFT includes request scheduling and prefill. Generation covers the 127 intervals following the first output token. Model loading and server restart time are excluded. Blank confirmation fields were outside that measurement.

## Reproduce the comparison

Use the [qwen4-prefill branch](https://github.com/rbdbusuadv/splash-m1-ultra/tree/qwen4-prefill) for the measured runtime and replay client. The unified build includes both prefill changes and the [cold-chunk replay policy](qwen4-preserve-cold.md), plus the later [reply change](reply-128k.md). Use the same 48-core M1 Ultra with 64 GiB of unified memory for a hardware comparison.

| Setting | Value |
|---|---|
| Target | `kelvincht/Qwen4-35B-A3B-Unbound-oQ45-Splash` at `2186336185bef1ecb74df4433af071f471d83445` |
| Draft | Qwen4 DFlash2 at `c5a9152602aa9af9165e518f1df3aa09688217fe`, eight draft rows |
| Precision | Original weights, NVFP4 KV, BF16 activations, FP32 recurrent state |
| Serving | Full GPU share, resident experts, one request at a time, full verification, exact cached states |
| Context | 524,288-token capacity, 131,072-token synthetic station input, temperature zero, 128 output tokens |
| Prompt SHA-256 | `58655876df2decfe1de7bbc04684114dc97fa9adf3bc77345ecc2d37a59a7fce` for the generator’s JSON token array |
| Answer SHA-256 | `5a00d1163e4b7ba260d89edf33eb4bc29aa655e0b8f0417178d4405a4815bac1` for the 128-token completion |

Use separate checkouts to keep the engine and both Metal libraries together. Build each from its root with `make -j4 all`. Use the same model assembly for all runs.

| Experiment | A | B |
|---|---|---|
| AF8G64 | [98707720](https://github.com/rbdbusuadv/splash-m1-ultra/tree/98707720ff1615f48bc1dc6648623c3436cb2c45) with `SPLASH_FORCE_ORDINARY_PREFILL=1` | Same binary, variable unset |
| GDN | [6365785a](https://github.com/rbdbusuadv/splash-m1-ultra/tree/6365785a2e75d61157e365092a35855d28cddf17) | [e63db21e](https://github.com/rbdbusuadv/splash-m1-ultra/tree/e63db21ec5e4edadedb10501ebc85cd01b5e2df2) |

The first switch also disables Q8_0 preparation. This target uses MLX affine weights. The AF8G64 runtime is identical in `98707720` and `6365785a`. Leave the switch unset on both GDN builds.

For each run, set `SPLASH_QWEN4_REPLAY_COLD_CHUNK=1` in the server environment. Start an isolated server with a new empty directory in `TEST_CACHE`. Include these options on both starts of the server.

```sh
--max-context 524288 --max-concurrent-requests 1 --kv-format nvfp4 \
--verify-rows all --cached-states exact --idle-release off \
--max-cache-disk 32G --persistent-cache --cache-dir "$TEST_CACHE"
```

Set `ORIGIN` to that server’s numeric loopback HTTP origin with its explicit port. If authentication is enabled, supply the client key through `SPLASH_BENCH_KEY`. Run the client from the measured branch. At the SSD pause, restart the same build on the same origin with the same environment and cache directory. Use a new directory for the next run.

```sh
python3 dev/benchmarks/qwen4_128k.py
python3 dev/benchmarks/replay_128k.py qwen4 --run "$ORIGIN" --ssd --qwen-cold-chunk
```

The first command verifies the pinned input offline. The second checks cold output, four RAM hits, disk reuse and the reference digest. The [projection and score instructions](https://github.com/rbdbusuadv/splash-m1-ultra/blob/e63db21ec5e4edadedb10501ebc85cd01b5e2df2/dev/tests/engine/prepared_projection.md) describe how to capture teacher scores. For GDN, run the same station window on the two separate builds with AF8G64 enabled and compare the raw files.
