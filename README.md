# Splash for M1 Ultra

> **Review build.** This branch carries selected fixes from [Paperniuk 1.9.1-m1](https://github.com/paperniuk/splash/tree/1.9.1-m1) on top of `m1-ultra`. The historical performance figures further down describe earlier builds. No additional speed changes have qualified yet.

## Changes for review

- Keep reasoning that follows an embedded Qwen tool call in the reasoning field in both streaming and complete responses. Preserve tool arguments and the final answer.
- Match the reference rotary frequencies for both the target and draft. Persistent cache format 3 prevents reuse of keys rotated under format 2. Expect a cold cache and potentially different greedy completions.
- Protect the latest recoverable checkpoint during optional growth, clear partial KV pages after shortened prefills and reserve room for work after restoring window state.
- Prepare vision pipelines once before allocating prefill warm-up state.

The server suite passed all 1,436 tests. Cache tests, the new cancellation and partial-page cases, model configuration, family values, NVFP4 page tests and execution plans also passed. The engine size ledger includes 39 additional production lines for the backports.

**Open test gaps.** At 4,096 prefill rows, the engine suite had 501 passes and the same 70 failures as the 499-pass control. A separate 2,048-row diagnostic with an adjusted cancellation fixture passed 571 tests. A tight-memory relaunch case for another model also failed on both builds. The 4,096-row behaviour still needs review before release.

### Preliminary Qwen4 results

One fresh start per build used the [128K protocol](docs/m1-ultra.md#reproduce-the-128k-input). Both calls returned 128 tokens. Each peaked at 25.27 GiB. The responses changed between builds. The cached follow-ups each reused 131,040 tokens and are timed separately.

| Build | Prefill tokens/s | Generated tokens/s | First token | Wall time | Accepted / proposed | Cycles | Cached wall time |
|---|---:|---:|---:|---:|---:|---:|---:|
| Unchanged control | 1,317.62 | 125.29 | 99.477 s | 100.547 s | 101 / 187 | 27 | 1.378 s |
| Fixes only | 1,317.15 | 119.03 | 99.512 s | 100.634 s | 99 / 193 | 29 | 1.413 s |

One separate trial that skipped unused final-layer expert groups reached 1,324.37 prefill and 122.82 generated tokens/s. It matched the fixes-only completion. That trial falls short of the historical generation rate and needs replication. Its code is excluded from this branch.

## Earlier benchmark results

A community fork of [Paperniuk's M1/M2 port](https://github.com/paperniuk/splash) of [Inco's Splash](https://github.com/incoai/splash). This branch builds on [PR #186](https://github.com/paperniuk/splash/pull/186) and tunes single-request Qwen4 inference for the 48-core Apple M1 Ultra with 64 GiB of unified memory.

## Performance enhancements

### Qwen4 Unbound oQ45

On a 131,072-token input, the tuned build reached **1,318 prefill tokens/s** and **133 generated tokens/s**. The same request finished **10.17 seconds sooner** than with Splash 1.8.2-m1. Peak engine memory increased by 0.58 GiB.

| Qwen4-35B-A3B Unbound oQ45 | 1.8.2-m1 | M1 Ultra build | Change |
|---|---:|---:|---:|
| Prefill, tokens/s | 1,197.59 | 1,318.09 | +10.06% |
| Generation, tokens/s | 113.70 | 133.05 | +17.02% |
| Time to first token | 109.45 s | 99.44 s | −10.01 s |
| Wall time | 110.62 s | 100.45 s | −10.17 s |
| Peak engine memory | 24.69 GiB | 25.27 GiB | +0.58 GiB |

The results are medians of two fresh starts per build, run in opposite orders. Each request used the same synthetic prompt and returned 128 greedy tokens. All four answers matched byte for byte. These numbers describe the full builds on one workload. [See measurements and controls](docs/m1-ultra.md).

### Reproduce the Qwen4 128K benchmark

Run `python3 dev/benchmarks/qwen4_128k.py` to verify the exact synthetic input offline. Use `--text` to read it or `--ids` to export all 131,072 token IDs. [Benchmark instructions](docs/m1-ultra.md#reproduce-the-128k-input) cover cold requests and cached follow-ups.

### What changed

- Process up to 4,096 target rows per prefill chunk while preserving DFlash2's 2,048-token window. Split capture work at draft boundaries.
- Use a 16-SIMD-group Gated DeltaNet path on eligible single-lane, 48-core verification steps. Other shapes retain the existing path.
- Optimise selected Q4_K expert and Q8_0 projection kernels for GGUF models. The Unbound comparison above uses MLX affine weights, so it does not measure GGUF-specific gains.

### Muse Glimmer 1.5 30B Q4_K

At 128K, Splash v6 processed **217.56 input tokens/s** and generated **55.86 tokens/s**. The request finished in **604.79 seconds**, about 6 minutes 23 seconds faster than the original llama.cpp run. Each engine ran once at this length. Splash used BF16 KV with DFlash, while llama.cpp used F16 KV without DFlash.

| Input | Splash build | Runs | Prefill tokens/s | Generated tokens/s | Wall time | Peak engine memory |
|---|---|---:|---:|---:|---:|---:|
| 8K | PR #186 | 3 | 220.02 | 71.41 | 39.07 s | 17.83 GiB |
| 8K | First tuning | 3 | 230.61 | 71.44 | 37.35 s | 17.83 GiB |
| 16K | First tuning | 3 | 225.48 | 70.19 | 74.50 s | 18.09 GiB |
| 16K | v6 | 6 | 290.29 | 70.34 | 58.27 s | 18.73 GiB |
| 128K | v6 | 1 | 217.56 | 55.86 | 604.79 s | 19.40 GiB |

These historical builds are preserved on `benchmarks/muse-1.5`. The 16K result includes both sessions and the slow first run. Each row reports the median when more than one run was available. [See all measurements and build revisions](docs/muse-1.5.md) or run `python3 dev/benchmarks/muse_station.py` to verify all three [synthetic inputs](dev/benchmarks/muse_station.py) offline.

### Build and branches

The **m1-ultra** branch carries the measured code. Review branches hold experiments until their correctness and performance are established. The original **m1** branch tracks the source port at fork creation.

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
> - **Neural Engine prefill** runs on M1/M2 too: the 27B processes long prompts about 1.5x faster
>   on an M1 Max. `--disable-ane` keeps everything on the GPU.
> - **Decode on an M1 Max** (27B MLX 4-bit): about 61 tok/s on a code prompt, 46-60 across code
>   and prose prompts; chat prose is slower than code because fewer draft tokens hit.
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

Selected SPEED-Bench coding prompts over HTTP on M5 Pro:

- **Splash 1.0** measured the 35B and 27B on a 16-core GPU with 48 GB. Ratios are against the next-fastest engine in the launch benchmark.
- **Splash 1.4.0** measured Flash-Next Q2_0 on a 20-core GPU with 64 GB. Ratios are against Strata serving the same GGUF.

| Metric | Qwen3.6-35B-A3B | Qwen3.8-27B | Qwen3.8-Flash-Next |
| --- | ---: | ---: | ---: |
| Decode · short prompt | 210 tok/s (1.7×) | 74 tok/s (2.0×) | 95 tok/s (1.3×) |
| Prefill · 32K prompt | 2,011 tok/s (1.3×) | 363 tok/s (1.2×) | 1,312 tok/s (1.3×) |
| Cached time to first token · 32K replay | 123 ms (6.6×) | 282 ms (7.3×) | 171 ms (212×) |
| Aggregate decode · 4 concurrent short prompts | 357 tok/s (2.0×) | 170 tok/s (3.9×) | 171 tok/s (2.4×) |

[Launch benchmarks](https://inco.ai/blog/splash/) ·
[Flash-Next benchmark](https://github.com/incoai/splash/releases/tag/1.4.0) ·
[Run benchmarks locally](docs/validate.md#local-benchmarks) ·
[Compare engines on your Mac](docs/validate.md#speed-against-other-engines)

### GGUF against llama.cpp

Same Unsloth UD-Q4_K_M weights on Metal. Decode speed in tok/s:

| Model | Engine | M5 Pro, 20-core GPU | M3 Max, 40-core GPU |
| --- | --- | ---: | ---: |
| 27B | llama.cpp | 16 | 17 |
| | llama.cpp with MTP | 27 | 20 |
| | **Splash** | **74** | **92** |
| 35B-A3B | llama.cpp | 69 | 66 |
| | **Splash** | **175** | **209** |

That is **2.5–3.2×** as fast on the 35B and **4.5–5.3×** on the 27B
(**2.7–4.6×** against MTP).

**Closely matches llama.cpp's predictions.**

| Next-token agreement ↑ | 27B | 35B-A3B |
| --- | ---: | ---: |
| llama.cpp: CPU vs. GPU | 97.8% | 96.5–96.9% |
| llama.cpp: single-token vs. batched | 99.65–99.75% | 97.95% |
| **Splash vs. llama.cpp** | **99.30–99.45%** | **97.83–98.14%** |

The next-token comparison used BF16 KV and `--disable-ane`.
[Benchmark details](docs/performance.md#gguf-against-llamacpp)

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
