# Splash for M1 Ultra

A community fork of [Paperniuk’s M1/M2 port](https://github.com/paperniuk/splash) of [Inco’s Splash](https://github.com/incoai/splash), based on [PR #186](https://github.com/paperniuk/splash/pull/186).

Mistral 5 Nano support builds on [iansltx’s Apple7/8 port in PR #181](https://github.com/paperniuk/splash/pull/181).

## Settings for the published 128K runs

One build now includes the Qwen4, Muse and Nano changes. The published timings below come from the individual revisions linked in each comparison. To repeat them, use a 48-core M1 Ultra with 64 GB of unified memory, one model at a time and full GPU share. Each model has its own [pinned prompt](#reproduce-the-128k-inputs) of 131,072 tokens. Generate 128 tokens at temperature zero with EOS ignored.

| Model | Server settings | Environment and defaults |
|---|---|---|
| [Qwen4 Unbound oQ45](docs/qwen4-prefill-128k.md) | `--kv-format nvfp4 --state-format fp32 --cached-states exact`. All experts resident, 243,302,400-byte PLE row cache. | Set `SPLASH_QWEN4_REPLAY_COLD_CHUNK=1` (default off). Leave `SPLASH_FORCE_ORDINARY_PREFILL` off to reuse prepared AF8G64 weights. |
| [Muse Glimmer 1.5 Uncensored Q4_K_S v6](docs/reply-128k.md) | `--kv-format bf16 --disable-ane` | Set `SPLASH_MUSE_ACCELERATE=1` (default off). Keep `SPLASH_MUSE_DRAFT_ROWS=8` (default). |
| [Mistral 5 Nano Unbound MXFP4_MOE](docs/nano-prefill-128k.md) | `--max-context 256K --idle-release off --disable-ane`. Direct decoding, FP8 E4M3 KV and RAM replay only. | Set `SPLASH_NANO_STREAM_EMBEDDINGS=1` (default off) and `SPLASH_NANO_PREFILL_ROWS=2048` (default 512). Leave `SPLASH_NANO_BF16_KV` off. |

Set the environment variables before launching the server. Qwen4 and Muse share these options. Use the matching eight-row draft and a separate empty `TEST_CACHE` directory for each series. Keep that directory across the SSD restart.

```sh
--max-context 512K --idle-release off --max-concurrent-requests 1 --weights original --activations bf16 \
--verify-rows all --persistent-cache --max-cache-disk 32G --cache-dir "$TEST_CACHE"
```

Persistent caching is off by default. For Qwen4, the automatic memory planner selected the expert residency and PLE cache size above. For Nano, 2,048-row prefill requires the 48-core M1 Ultra with the Neural Engine disabled. Check the startup log for `Nano prefill configured rows=2048`.

## Qwen4 and Muse reply speed at 128K

On an M1 Ultra with 48 GPU cores and 64 GB of unified memory, Qwen4 generated **135.90 tokens/s** and Muse **52.57 tokens/s** after reading 131,072 uncached tokens. Both returned the same 128-token answer as their respective controls, byte for byte.

| Model and measured source | Before (output tok/s) | After (output tok/s) | Generation gain | Prefill before → after (input tok/s) |
|---|---:|---:|---:|---:|
| [Qwen4-35B-A3B Unbound oQ45](https://github.com/rbdbusuadv/splash-m1-ultra/tree/qwen4-reply) | 125.26 | **135.90** | **+8.50%** | 1,420.20 → 1,419.31 |
| [Muse Glimmer 1.5 30B Uncensored Q4_K_S v6](https://github.com/rbdbusuadv/splash-m1-ultra/tree/muse-reply) | 50.38 | **52.57** | **+4.36%** | 216.70 → 216.54 |

Both builds group eight layers per Metal command buffer during decoding. Muse also uses eight-row Q4_K kernels that preserve the original rounding. **One matched 128K run per build** showed faster generation with unchanged draft acceptance and peak engine memory. Prefill and total request time changed by less than 0.1% in each pair.

[Measurements and reproduction steps](docs/reply-128k.md) · [Per-request CSV](docs/reply-128k.csv)

## Qwen4 prefill on the M1 Ultra at 128K

As of 25 December 2026, this fork delivered the [**fastest publicly documented full 128K cold prefill we found**](docs/qwen4-prefill-128k.md#public-comparison) for Qwen4-35B-A3B on an Apple M1 Ultra with 48 GPU cores and 64 GB of unified memory.

Qwen4-35B-A3B Unbound oQ45 averaged **1,421.08 input tokens/s** over two cold runs, processing 131,072 uncached tokens in **92.23 seconds** on average. A separate cold confirmation reached 1,422.90 tokens/s.

| Change | Before (tok/s) | After (tok/s) | Prefill gain | Time saved per prompt |
|---|---:|---:|---:|---:|
| Reuse unpacked AF8G64 weights across tiles | 1,317.51 | 1,400.02 | **+6.26%** | 5.86 s |
| Process two Gated DeltaNet state rows per lane | 1,398.79 | 1,421.08 | **+1.59%** | 1.47 s |

Each row uses its own matched controls. The second comparison kept AF8G64 preparation enabled on both builds. **All 48 answers** matched the 128-token reference byte for byte across cold requests, RAM hits and SSD restores. Peak engine memory held at 26.51 GiB. Generation speed varied across runs.

[Measured source on `qwen4-prefill`](https://github.com/rbdbusuadv/splash-m1-ultra/tree/qwen4-prefill) · [Method and reproduction steps](docs/qwen4-prefill-128k.md) · [Per-request CSV](docs/qwen4-prefill-128k.csv)

## Mistral 5 Nano prefill on the M1 Ultra at 128K

Mistral 5 Nano 95B-A7B Unbound MXFP4_MOE processed **131,072 uncached tokens in 142.80 seconds** at **917.85 tokens/s** on the 48-core M1 Ultra with 64 GB of unified memory. Splash changed how it batches work and reuses unpacked weights. The model weights stayed the same.

| Change | Before (tok/s) | After (tok/s) | Prefill gain | Time saved per prompt |
|---|---:|---:|---:|---:|
| Prepare eligible Q8_0 weights once per 512-row chunk | 763.68 | 804.85 | **+5.39%** | 8.78 s |
| Join up to four 512-row blocks with preparation enabled | 804.66 | 917.85 | **+14.07%** | 20.09 s |

The first row compares two cold runs per build. The second compares one run per installed build, with separate isolated checks. Joining blocks raised peak engine memory from 50.51 to 51.07 GiB. Generation held near 45.27 tokens/s. **All 40 completions** across both experiments matched the reference byte for byte, including 32 RAM replays.

[128K results, settings and limits](docs/nano-prefill-128k.md) · [Per-request CSV](docs/nano-prefill-128k.csv) · [Original baseline](docs/mistral-5-nano.md)

## M1 Ultra vs M1 Max at 128K

Both Macs used the same Qwen4 revision in this earlier comparison, before AF8G64 preparation and the two-row scan. Each cold run used **131,072 uncached input tokens** and **128 greedy output tokens**. The prompt for each model was identical across Macs. Prefill measures prompt processing and decode measures generation, both in tokens per second. **TTFT** is time to first token, excluding model loading.

| Model | Ultra prefill | Max prefill | Ultra decode | Max decode | Ultra TTFT | Max TTFT |
|---|---:|---:|---:|---:|---:|---:|
| **Qwen4 35B** oQ45 | 1,315.98 | 660.41 | 122.84 | 43.18 | 99.60 s | 198.47 s |
| **Muse 30B** Q4_K_S v6 | 215.95 | 85.62 | 50.35 | 28.65 | 606.95 s | 1,530.94 s |
| **Nano 95B** MXFP4_MOE | 763.79 | — | 45.07 | — | 171.61 s | — |

The Ultra processed the Qwen4 prompt **1.99×** as fast as the Max and the Muse prompt **2.52×** as fast. Muse returned identical text on both Macs. Qwen4 was consistent on each Mac but produced different text across the two, which can affect speculative decoding speed.

| [Mac Studio (2022)](https://support.apple.com/en-us/111900) | CPU cores | GPU cores | Unified memory | Rated bandwidth |
|---|---:|---:|---:|---:|
| **M1 Ultra** | 20 | 48 | 64 GiB | 800 GB/s |
| **M1 Max** | 10 | 24 | 32 GiB | 400 GB/s |

**Nano did not fit on the 32 GiB Max.** The engine still required 50,663 MiB with a 4K context. Muse used a 256K limit on the Max and 512K on the Ultra. Both processed the full 128K prompt.

[Cold and cached results, builds and test conditions](docs/m1-studio-128k.md) · [View the measurements (CSV)](docs/m1-studio-128k.csv)

## Performance enhancements

### 128K context

These earlier M1 Ultra tests compare software builds. They use different Qwen4 settings and a different Muse checkpoint from the [two-Mac comparison](#m1-ultra-vs-m1-max-at-128k).

**128K is the publication standard for this fork.** Each benchmark uses **131,072 uncached input tokens** and **128 greedy output tokens**. We use shorter prompts locally to screen patches. To qualify as an optimisation, a patch must show a repeatable gain at 128K with the same model and settings.

Wall time includes the request and response, excluding model load and warm-up. Compare builds within each model. The tokenisers fit different amounts of source text into the same token budget.

| Model | Build | Runs | Prefill tokens/s | Generation tokens/s | Wall time | Peak engine memory |
|---|---|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B Unbound oQ45 | Splash 1.8.2-m1 | 2 | 1,197.59 | 113.70 | 110.62 s | 24.69 GiB |
| Qwen4-35B-A3B Unbound oQ45 | **M1 Ultra** | 2 | **1,318.09** | **133.05** | **100.45 s** | 25.27 GiB |
| Muse Glimmer 1.5 30B Q4_K | llama.cpp Metal | 1 | 133.77 | 15.39 | 988.18 s | Unrecorded |
| Muse Glimmer 1.5 30B Q4_K | **Splash v6** | 1 | **217.56** | **55.86** | **604.79 s** | 19.40 GiB |
| Mistral 5 Nano 95B-A7B Unbound MXFP4_MOE | **Splash M1 Nano** | 1 | **763.81** | **45.28** | **174.48 s** | 50.47 GiB |

**[Qwen4 at 128K](docs/m1-ultra.md)** finished 10.17 seconds sooner. In that four-run comparison, median prefill improved 10.06% and generation improved 17.02%. Later runs showed more variation in generation speed. Time to first token fell from 109.45 to 99.44 seconds. Peak engine memory rose by 0.58 GiB. The second pair reversed the run order. All four answers matched byte for byte.

**[Muse Glimmer 1.5 at 128K](docs/muse-1.5.md)** finished 6 minutes 23 seconds sooner. Prefill throughput rose 62.64%. Each engine ran once. Splash used BF16 KV with DFlash and llama.cpp used F16 KV without DFlash. These measurements compare the complete configurations.

**[Mistral 5 Nano Unbound at 128K](docs/mistral-5-nano.md)** returned its first token in 171.61 seconds in the original run. The [later Nano build](docs/nano-prefill-128k.md) returned it in 142.80 seconds. Both used direct decoding without a draft model.

### Cache consistency standard for all three models

Run the [128K replay check](docs/replay-128k.md) alongside cold benchmarks. Each model must reproduce its cold completion byte for byte on four RAM hits. Qwen4 and Muse must also match after a verified SSD restore. Nano supports RAM replay only. With the settings above, Qwen4 reuses 126,976 input tokens and recomputes 4,096. Muse and Nano reuse 131,040 and recompute 32.

Historical [128K results with the first Qwen4 patch](docs/replay-128k-results.md) on an earlier unified build showed cold wall times within 0.4% of the previous unified benchmark. Qwen4 matched its cold answer on 10 of 10 replays and Nano on 4 of 4. Muse Glimmer 1.5 Q4_K matched on 0 of 5. The same discrepancy occurred on the unpatched build. All five Muse replays agreed with one another on both builds.

**[Muse Glimmer 1.5 Uncensored Q4_K_S v6 at 128K](docs/replay-128k-results.md#muse-q4_k_s-at-128k)** matched its cold answer on all four RAM hits and the SSD restore in a separate test on the pre-patch unified engine. Each replay reused 131,040 tokens. This result covers one prompt and one checkpoint.

### Qwen4 cache consistency at 128K

The [first fix for issue #1](docs/qwen4-replay.md) produced one answer across two cold runs and 20 replays. It changed the cold answer, and the complete program failed its own test. The [replacement](docs/qwen4-preserve-cold.md) keeps cold prefill intact and recomputes one full chunk on replay. It reproduced the original 128-token answer on a cold request, four RAM hits and an SSD restore. Median RAM time increased from 1.11 s to 4.37 s and SSD time from 1.35 s to 4.70 s in that comparison.

The [complete program check](docs/qwen4-preserve-cold.md#complete-program-check) matched the reviewed 1,509-token program in all six requests. The program passed its own tests and calculated all 71 station totals correctly. These longer replies are excluded from speed measurements.

### Earlier unified results

At [revision `59ff8c53`](docs/unified-m1.md#verified-build-at-128k), all three models reproduced their own archived answers on one executable and the same Metal libraries. That comparison used the original Muse Q4_K weights. The [Nano investigation](docs/nano-cause.md) explains how sparse key ordering and the opening prefill tile affected repeatability in the [earlier build](docs/nano-stability.md).

### Reproduce the 128K inputs

Verify the exact synthetic inputs offline with Python 3.10 or newer. Add `--text` to read a prompt or `--ids` to export its token array.

```sh
python3 dev/benchmarks/qwen4_128k.py
python3 dev/benchmarks/muse_station.py --size 128
python3 dev/benchmarks/nano_station.py
```

For the settings above, use the [replay client](docs/replay-128k.md#run-one-model-at-a-time) or the [uncached Qwen4 and Muse example](docs/reply-128k.md#reproduce-the-request). The Qwen4 and Muse generators’ standalone `--run` modes check the [original Qwen4](docs/m1-ultra.md#reproduce-the-128k-input) and [original Muse](docs/muse-1.5.md#reproduce-the-128k-run) profiles.

### What changed

- Process up to 4,096 Qwen4 target rows per prefill chunk while preserving DFlash2’s 2,048-token window. Split capture work at draft boundaries.
- Use a 16-SIMD-group Gated DeltaNet path on eligible single-lane, 48-core verification steps. Other shapes retain the existing path.
- Optimise selected Q4_K expert and Q8_0 projection kernels for GGUF models. The Unbound comparison uses MLX affine weights, so it does not measure GGUF-specific gains.
- Muse v6 reuses unpacked weights, shares projection work between Metal and Accelerate, and uses smaller threadgroups for BF16 attention.

### Build and branches

Build this checkout once for all three models. The model-specific branches preserve the [reply measurements](docs/reply-128k.md) on [`qwen4-reply`](https://github.com/rbdbusuadv/splash-m1-ultra/tree/qwen4-reply) and [`muse-reply`](https://github.com/rbdbusuadv/splash-m1-ultra/tree/muse-reply). The [`qwen4-prefill` branch](https://github.com/rbdbusuadv/splash-m1-ultra/tree/qwen4-prefill) retains the earlier AF8G64 and two-row GDN build. The `benchmarks/muse-1.5` branch preserves the Muse v6 source and `m1` preserves the original port.

Check the [source requirements](docs/README.md), then run `make -j4 all` from the repository root to build the native engine and Metal libraries. The packages and installer links in the inherited documentation below belong to their respective upstream projects. They do not install this branch's custom kernels.

## Upstream M1/M2 documentation

> **Unofficial fork: Splash on M1/M2 Macs.**
> Splash is built by [Inco](https://github.com/incoai/splash): the engine, the models and the draft
> models are theirs. This fork only adds support for Apple7/8 GPUs (M1, M2), which upstream Splash
> does not run on: a kernel policy for those GPUs and Metal kernels written for them.
> This is a community port, not an official Inco release.
>
> - **M1/M2:** this branch ports [Splash 1.8.1](docs/release-notes/1.8.1.md) to Apple7/8 GPUs.
>   Packaged builds are listed on [the fork’s releases page](https://github.com/paperniuk/splash/releases).
>   Models you already downloaded run from their folder with `--model-dir`.
> - Neural Engine prefill is available on M1 and M2. Use `--disable-ane` to disable it.
> - **Contributors:** [@ghisguth](https://github.com/ghisguth) tested the port on
>   an M2 Max and contributed GGUF and MLX decode speedups; [@sady4850](https://github.com/sady4850)
>   contributed the faster long-context attention and Neural Engine prefill from 128 rows; [@abssoul](https://github.com/abssoul),
>   [@airiclenz](https://github.com/airiclenz) and [@UtmostMaker](https://github.com/UtmostMaker) contributed
>   MoE, scheduler and upstream 1.4.1 work.
> - **M3 and newer:** use official Splash, `brew install incoai/tap/splash`.
> - **M1/M2 problems:** open an issue here, not upstream.
>
> If this port is useful to you, a star here helps, and please star
> [the original Splash](https://github.com/incoai/splash) too: all of this is built on their work.

# Splash

[![CI](https://github.com/incoai/splash/actions/workflows/ci.yml/badge.svg)](https://github.com/incoai/splash/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-Apple%20silicon-black.svg)](#quick-start)

**A local inference engine for Apple silicon, built around the model.**

Splash runs coding agents and OpenAI or Anthropic compatible applications on
one Mac. It combines [DFlash 2](https://inco.ai/blog/dflash2/) speculative
decoding, specialized Metal kernels, and automatic memory planning, with
vision, tool calling, and a built-in chat page.
It reuses cached prefixes and batches concurrent requests automatically.

## Quick start

[Download the Splash desktop app](https://github.com/incoai/splash/releases/latest/download/Splash.dmg)
for an Apple M3 or newer on macOS 26.4 or later, open the disk image and drag
Splash into Applications.

Install the CLI with [Homebrew](https://brew.sh) and start a model:

```bash
brew install incoai/tap/splash
splash serve --model unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M
```

The first run downloads the model and its matching draft. Later starts reuse
both. See [storage requirements](docs/server.md#model-storage).

Once it prints `Ready`, leave this terminal open. Open <http://127.0.0.1:8000>
in your browser, or run an installed coding agent from another terminal:

```bash
splash opencode    # or: splash claude / splash codex / splash hermes / splash pi
```

For a server started with another `--port`, pass the same `--port` to the agent.

Press Ctrl+C in the server terminal to stop Splash.
For LM Studio Bionic, follow its [Splash setup guide](https://lmstudio.ai/blog/splash-engine).

## Use the API

OpenAI Chat Completions, Responses and Completions, and Anthropic Messages,
with streaming, tool calls, JSON Schema output, and base64 images and PDFs:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M",
    "messages": [{"role": "user", "content": "Explain speculative decoding in one sentence."}]
  }'
```

Reasoning follows the model’s default. In Chat, use `"reasoning_effort": "none"`
to disable it on models with a thinking switch. Flint decides for itself, and
Inkling-2-Mini may still reason briefly. In Anthropic Messages, use `thinking`.

[Reasoning settings](docs/server.md#default-reasoning-effort) ·
[Tool calls](docs/api.md#tool-calls) ·
[API details](docs/api.md)

## Models

Splash automatically selects a matching DFlash2 draft for each model below.

| Model | GGUF example | MLX example |
| --- | --- | --- |
| Qwen4-35B-A3B | [`unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main) | [`mlx-community/Qwen4-35B-A3B-4bit`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit/tree/main) |
| Qwen3.8-27B | [`unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/tree/main) | [`mlx-community/Qwen3.8-27B-4bit`](https://huggingface.co/mlx-community/Qwen3.8-27B-4bit/tree/main) |
| Qwen3.6-35B-A3B | [`unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_M`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/tree/main) | [`mlx-community/Qwen3.6-35B-A3B-4bit`](https://huggingface.co/mlx-community/Qwen3.6-35B-A3B-4bit/tree/main) |
| Qwen3.5-122B-A10B (including Ornith-1.5-122B) | [`unsloth/Ornith-1.5-122B-GGUF:UD-Q4_K_XL`](https://huggingface.co/unsloth/Ornith-1.5-122B-GGUF/tree/main) | [`ornith-ai/Ornith-1.5-122B-MLX-4bit`](https://huggingface.co/ornith-ai/Ornith-1.5-122B-MLX-4bit/tree/main) |
| Qwen3.8-Flash-Next | [`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:Q2_0`](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/tree/main) | [`mlx-community/Qwen3.8-Flash-Next-4bit`](https://huggingface.co/mlx-community/Qwen3.8-Flash-Next-4bit/tree/main) |
| Flint | [`unsloth/flint-GGUF:UD-Q4_K_XL`](https://huggingface.co/unsloth/flint-GGUF/tree/main) | [`mlx-community/flint-mixed-3-4bit`](https://huggingface.co/mlx-community/flint-mixed-3-4bit/tree/main) |
| Inkling-2-Mini | [`unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_M`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/main) | [`mlx-community/Inkling-2-Mini-4bit`](https://huggingface.co/mlx-community/Inkling-2-Mini-4bit/tree/main) |

Use `--model OWNER/REPO:VARIANT` to select a GGUF variant.

- **Weights** · Splash also supports compatible [AWQ, GPTQ, AutoRound and compressed-tensors](docs/models.md#integer-targets)
  checkpoints, [block-scaled FP8](docs/models.md#fine-grained-fp8-targets), MXFP4, MXFP8, NVFP4 and [BF16/F16](docs/models.md#16-bit-weights).
  Qwen4-35B-A3B also loads [oQh v2](docs/models.md#oqh-v2) checkpoints.
- **[LoRA](docs/models.md#lora-adapters)** · Add `--lora DIR` to apply a PEFT adapter without changing the base weights.
- **[Mac app](docs/package.md#desktop-app)** · Open **…** next to a model to choose a chat template or load a LoRA adapter
  or DFlash2 draft from disk or Hugging Face.

[All supported formats](docs/models.md#upstream-model-loading) ·
[Models tested on 24 GB Macs](docs/performance.md#smaller-ggufs-on-24-gb-macs)

To serve local files offline, point Splash at a GGUF file or model directory:

```bash
splash serve --model local/qwen \
  --model-dir /models/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_M.gguf \
  --draft-model /models/Qwen3.8-27B-DFlash2
```

This prepares local files without contacting the Hub; `--model` is the name
reported by the API. Omit `--draft-model` to use the family's draft from the
Hub cache, or add `--mmproj /models/mmproj-BF16.gguf` for a GGUF's vision.
See [local model files](docs/models.md#local-model-files) for details.

## Settings

Splash sizes memory and context automatically. Qwen4 supports up to 1,048,576
tokens when memory permits. To override a setting, pass it to `splash serve`.

| Option | Purpose |
| --- | --- |
| `--max-memory 28G` | Cap Metal memory use. |
| `--idle-release off` | Keep the model loaded while idle (default timeout: 10m). |
| `--max-context 100K` | Set the context limit. |
| `--language-only` | Skip vision and serve text only. |
| `--kv-format bf16` | Use BF16 KV cache (Qwen4: also `nvfp4`). Default: INT8. |
| `--state-format bf16` | Use BF16 recurrent states, half the size. Default: FP32. |
| `--prefill-bound-ms 1000` | On M1/M2, bound each prefill GPU command buffer. The default is 2000 ms (`SPLASH_PREFILL_BOUND_MS`). After a macOS display-stall abort (`ImpactingInteractivity`), the engine switches to bounding whole commands, then halves the bound on subsequent aborts down to 500 ms. `--prefill-mode full` disables the time bound. `/status` reports the bound as `scheduler.prefill_bound_ms`. |
| `--cached-states exact` | Cache recurrent states unquantized. Default: INT8. |
| `--activations bf16` | Use BF16 activations. |
| `--disable-ane` | Prefill on the GPU alone. |
| `--ane-ffn-share 0.35 --ane-ffn-minimum-rows 520` | On M1/M2, set the Neural Engine's share of the prefill FFN and the least rows it takes. Splash calibrates by default. A fixed share defaults to 256 rows. A share of `0` keeps the FFN on the GPU. |
| `--max-cache-disk 16G` | Cap the SSD cache (auto: up to 32 GiB). Use `0` to disable. |
| `--persistent-cache` | Keep the SSD cache across restarts. Off by default. |

Qwen4-35B-A3B and Inkling-2-Mini default to BF16 activations. Other models
use `auto`. Eligible models use the Neural Engine for prefill when faster.

The server listens on localhost without authentication by default. For LAN
access, authentication, browser apps on other origins, and other options, see
[server configuration](docs/server.md#server-configuration) or
`splash serve --help`.
[KV precision](docs/server.md#kv-cache-precision) ·
[SSD cache](docs/server.md#ssd-cache) ·
[Advanced memory settings](docs/server.md#memory-and-context)

## Performance

See the [128K M1 Ultra results](#128k-context) and the [upstream performance documentation](docs/performance.md).

## Design

Each supported model pairs a trained DFlash2 draft with Metal kernels for its
shapes. The runtime, scheduler, cache, and API are shared. Weights are
converted to the kernels' layouts as they load, with no copy on disk; kernels
ship precompiled, with no Xcode or local tuning required.
[How Splash works](https://inco.ai/blog/splash/)

## More

- [What’s new in Splash 1.8.2](docs/release-notes/1.8.2.md)
- [Documentation](docs/README.md): configuration, API, internals, building, and testing.
- [Issues and feedback](https://github.com/incoai/splash/issues)
- [Apache-2.0](LICENSE). GGUF kernels include MIT-licensed material from
  llama.cpp; see [third-party notices](THIRD_PARTY_NOTICES). Model weights keep their own licenses.
