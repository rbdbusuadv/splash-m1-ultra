# M1 Ultra vs M1 Max at 128K

The M1 Ultra processed the Qwen4 prompt in roughly half the time of the M1 Max. Muse took about **10 minutes to first token on the Ultra** and **25½ minutes on the Max**. Replaying the same Muse prompt from RAM brought first-token latency below one second on both machines.

[Measurements as CSV](m1-studio-128k.csv) · [Hardware summary](../README.md#m1-ultra-vs-m1-max-at-128k) · [Cached requests](#cached-requests)

## Cold requests

Each model used its own station prompt. The two Macs received identical input IDs for Qwen4 and for Muse. A fresh process received **131,072 input tokens** with zero cache hits and generated **128 tokens** at temperature zero with EOS stopping disabled. The Ultra figures are archived runs. The Max measurements were collected on 25 December 2026.

| Model | Mac | Prefill (tok/s) | Generation (tok/s) | TTFT (s) | Wall (s) | Peak (GiB) |
|---|---|---:|---:|---:|---:|---:|
| Qwen4 35B | Ultra | 1,315.98 | 122.84 | 99.601 | 100.688 | 26.31 |
| Qwen4 35B | Max | 660.41 | 43.18 | 198.470 | 201.475 | 22.75 |
| Muse 30B | Ultra | 215.95 | 50.35 | 606.952 | 609.522 | 19.79 |
| Muse 30B | Max | 85.62 | 28.65 | 1,530.939 | 1,535.432 | 19.26 |
| Nano 95B | Ultra | 763.79 | 45.07 | 171.610 | 174.460 | 50.41 |
| Nano 95B | Max | — | — | — | — | Did not fit |

Qwen4 and Muse each have one cold request per Mac in the main comparison. The speed ratios may vary with other prompts. Nano uses the median of two Ultra requests. The Max rejected Nano before inference.

**Prefill** is prompt throughput. **Generation** covers the 127 intervals after the first token. **Time to first token (TTFT)** is Splash’s request latency, including queueing and prefill. Wall time covers the full request and response. Both timings exclude model loading and warm-up. Peak is the engine’s memory high-water mark.

The Max also measured the interval from sending the local HTTP request to receiving the first nonempty text fragment. This includes streaming and buffering. The client ignored progress events and keepalives. On cold requests it measured **198.534 s for Qwen4** and **1,530.998 s for Muse**. The Ultra archive records engine TTFT only.

## Cached requests

Each RAM row is the median of four hits on the same prompt. Each SSD row is one hit after a server restart, verified by a disk read and the reused-token counters. Restart time is excluded. Both models used a 32 GiB persistent cache allowance.

| Model | Source | Tokens reused | Ultra TTFT (s) | Max TTFT (s) | Ultra generation (tok/s) | Max generation (tok/s) |
|---|---|---:|---:|---:|---:|---:|
| Qwen4 | RAM | 126,976 | 3.331 | 6.981 | 133.02 | 91.44 |
| Qwen4 | SSD | 126,976 | 3.614 | 8.022 | 123.89 | 47.92 |
| Muse | RAM | 131,040 | 0.313 | 0.609 | 50.31 | 28.61 |
| Muse | SSD | 131,040 | 0.638 | 0.929 | 50.23 | 28.61 |

Qwen4 recomputed 4,096 tokens on every hit to preserve its cold prefill boundaries. Muse recomputed 32. Compare each model across the two Macs with that difference in mind.

## Mac Studio configurations

| Specification | M1 Ultra | M1 Max |
|---|---:|---:|
| CPU cores (performance + efficiency) | 20 (16 + 4) | 10 (8 + 2) |
| GPU cores | 48 | 24 |
| Unified memory | 64 GiB | 32 GiB |
| Rated memory bandwidth | 800 GB/s | 400 GB/s |

[Apple’s 2022 Mac Studio specifications](https://support.apple.com/en-us/111900) give the core configurations and rated bandwidth. The Max ran macOS 26.7.5. Its 12 timed requests in the main series showed no system swap traffic, Metal failures or capacity failures.

## Model and output checks

### Qwen4-35B-A3B Unbound oQ45

Both machines used [the cold replay build at c96e52f7](https://github.com/rbdbusuadv/splash-m1-ultra/blob/c96e52f723aac0fa2ca60b6a44a620988d58cb69/docs/qwen4-preserve-cold.md) with NVFP4 KV, exact cached states, full row verification, one request lane and a 524,288-token limit. This build enables `SPLASH_QWEN4_REPLAY_COLD_CHUNK=1`. Its cache boundary differs from the 32-token suffix in the [earlier replay tests](replay-128k-results.md).

**All six outputs agreed within each Mac. The two Macs generated different text.** The Max accepted 102 of 177 draft tokens on its cold request. The Ultra accepted 101 of 187. Different text and draft acceptance can affect generation speed. The Max held 8,003 of 10,240 routed expert slots in memory and streamed weights from SSD.

A separate Max run with the [original non-streaming client](https://github.com/rbdbusuadv/splash-m1-ultra/blob/c96e52f723aac0fa2ca60b6a44a620988d58cb69/dev/benchmarks/replay_128k.py) reproduced the Max output. Its cold TTFT was 198.470 s and generation reached 43.17 tok/s. The cause of the cross-Mac difference remains unconfirmed.

### Muse Glimmer 1.5 30B Uncensored Q4_K_S v6

Both Macs used BF16 KV, Accelerate, eight draft rows and full verification. The [Ultra control](replay-128k-results.md#muse-q4_k_s-at-128k) used a 524,288-token limit. The Max planner allowed up to 454,033 tokens, so its server ran at 262,144. Both processed the entire 131,072-token input. **All six Max outputs matched the Ultra control byte for byte.**

The Max ran [59ff8c53](https://github.com/rbdbusuadv/splash-m1-ultra/commit/59ff8c532e16a3d960ed8d61c91ab7eb3fadeca4). The [Ultra control revision](https://github.com/rbdbusuadv/splash-m1-ultra/commit/bf220c749bb9bc7be62e580776f4ef4a470a7853) differs from it in documentation only.

### Mistral 5 Nano 95B-A7B Unbound MXFP4_MOE

The [verified Ultra runs](https://github.com/rbdbusuadv/splash-m1-ultra/blob/bf220c749bb9bc7be62e580776f4ef4a470a7853/docs/unified-m1.md#verified-build-at-128k) used direct decoding with FP8 KV, streamed input embeddings and a 262,144-token limit. The same resident engine requested **51,996 MiB** on the Max against a **24,535 MiB** engine budget. At 4,096 tokens it still requested **50,663 MiB**, more than the Max’s entire 32 GiB. The dashes indicate an unavailable result.

## Data notes

The [CSV](m1-studio-128k.csv) separates the main measurements from the non-streaming Qwen4 validation. Nano’s Ultra row is an aggregate. The Max admission row has no throughput or latency. Empty fields indicate unavailable or inapplicable measurements. Cache-hit prefill rates, where recorded, apply to the uncached suffix. Swap deltas cover the entire Mac during a request.
