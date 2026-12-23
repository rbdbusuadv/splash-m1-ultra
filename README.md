# Splash for M1 Ultra

> **Review build.** This branch carries selected fixes from [Paperniuk 1.9.1-m1](https://github.com/paperniuk/splash/tree/1.9.1-m1) on top of `m1-ultra`. The historical performance figures further down describe earlier builds. All four speed experiments are excluded from this branch.

## Changes for review

- Keep reasoning that follows an embedded Qwen tool call in the reasoning field in both streaming and complete responses. Preserve tool arguments and the final answer.
- Match the reference rotary frequencies for both the target and draft. Persistent cache format 3 prevents reuse of keys rotated under format 2. Expect a cold cache and potentially different greedy completions.
- Protect the latest recoverable checkpoint during optional growth, clear partial KV pages after shortened prefills and reserve room for work after restoring window state.
- Prepare vision pipelines once before allocating prefill warm-up state.
- Handle null settings in the offline DFlash2 checker. A null score cap leaves scores uncapped. A null vocabulary size uses the target vocabulary.

The server suite passed all 1,436 tests. Cache tests, the new cancellation and partial-page cases, model configuration, family values, NVFP4 page tests and execution plans also passed. The engine size ledger includes 39 additional production lines for the backports.

In a two-turn test with simulated tool output, the client received exactly one tool call and a clean final answer in both streaming and complete responses. All ten draft checker tests passed. Both builds behaved identically in 83 synthetic cache scenarios. A synthetic image test confirmed that the fixed build prepares the vision pipelines once across repeated warm-ups. These tests do not measure model quality.

**Open test gaps.** At 4,096 prefill rows, the engine suite had 501 passes and the same 70 failures as the 499-pass control. A separate 2,048-row diagnostic with an adjusted cancellation fixture passed 571 tests. A tight-memory relaunch case for another model also failed on both builds. The 4,096-row behaviour still needs review before release.

### Qwen4 review results at 128K

**The branch retains the fixes only.** None of the four performance patches improved on the historical [M1 Ultra results](docs/m1-ultra.md) without a trade-off. Filtering the final layer saved 0.40 seconds per request, but generation fell from 133.05 to 123.03 tokens/s. The Metal allocation change had the highest median generation speed of the four experiments at 129.52 tokens/s.

Each row reports medians for Qwen4 Unbound oQ45 on the 48-core M1 Ultra with 64 GiB of memory. Each experiment adds one patch to the fixes. The unchanged control uses the earlier tuned build.

| Build | Runs | Prefill tokens/s | Generated tokens/s | First token | Wall time | Cached wall time |
|---|---:|---:|---:|---:|---:|---:|
| Unchanged control | 2 | 1,317.92 | 126.52 | 99.455 s | 100.516 s | 1.372 s |
| Fixes only | 4 | 1,318.17 | 121.63 | 99.436 s | 100.559 s | 1.375 s |
| Final-layer expert groups | 2 | 1,324.40 | 123.03 | 98.968 s | 100.056 s | 1.409 s |
| Apple7 block selection | 2 | 1,319.24 | 122.24 | 99.355 s | 100.453 s | 1.385 s |
| Metal allocation retention | 2 | 1,318.23 | 129.52 | 99.431 s | 100.468 s | 1.366 s |
| Attention split reduction | 2 | 1,318.92 | 129.31 | 99.379 s | 100.417 s | 1.365 s |

All 14 fresh starts used the [same 131,072-token input](docs/m1-ultra.md#reproduce-the-128k-input), a fresh cache salt, 128 greedy outputs, NVFP4 KV, FP32 state, automatic DFlash2 verification and one request at a time. The context limit was 524,288 tokens. Each cold request peaked at 25.27 GiB. The separate follow-ups reused 131,040 tokens. No completed trial showed swap growth or thermal pressure.

The unchanged build also generated more slowly than in the historical comparison. It reproduced the original answer and took 27 verification cycles in both runs. The four fixes-only runs took 28 or 29 cycles and produced a different answer. All four experiments matched the fixes-only output on both requests.

In a separate diagnostic, the original build with only the RoPE correction and its cache format update reproduced both changed answers with disk caching disabled. This narrows down the output change. One run cannot isolate the cause of the timing differences.

<details>
<summary>Individual 128K runs and limitations</summary>

| Run | Build | Prefill tokens/s | Generated tokens/s | First token | Wall time | Accepted / proposed | Cycles | Cached wall time |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | Unchanged control | 1,317.62 | 125.29 | 99.477 s | 100.547 s | 101 / 187 | 27 | 1.378 s |
| 2 | Fixes only | 1,317.15 | 119.03 | 99.512 s | 100.634 s | 99 / 193 | 29 | 1.413 s |
| 3 | Final-layer expert groups | 1,324.37 | 122.82 | 98.970 s | 100.058 s | 100 / 187 | 28 | 1.408 s |
| 4 | Apple7 block selection | 1,318.87 | 119.20 | 99.383 s | 100.510 s | 99 / 193 | 29 | 1.413 s |
| 5 | Apple7 block selection | 1,319.61 | 125.28 | 99.327 s | 100.395 s | 100 / 202 | 28 | 1.358 s |
| 6 | Final-layer expert groups | 1,324.42 | 123.24 | 98.966 s | 100.053 s | 100 / 187 | 28 | 1.409 s |
| 7 | Fixes only | 1,318.22 | 113.81 | 99.432 s | 100.604 s | 100 / 203 | 28 | 1.363 s |
| 8 | Unchanged control | 1,318.22 | 127.75 | 99.432 s | 100.486 s | 101 / 187 | 27 | 1.366 s |
| 9 | Metal allocation retention | 1,318.33 | 128.77 | 99.423 s | 100.464 s | 100 / 187 | 28 | 1.366 s |
| 10 | Metal allocation retention | 1,318.13 | 130.27 | 99.438 s | 100.472 s | 100 / 187 | 28 | 1.366 s |
| 11 | Fixes only | 1,318.15 | 124.22 | 99.437 s | 100.514 s | 99 / 193 | 29 | 1.375 s |
| 12 | Attention split reduction | 1,318.77 | 129.31 | 99.390 s | 100.428 s | 100 / 187 | 28 | 1.363 s |
| 13 | Attention split reduction | 1,319.06 | 129.31 | 99.368 s | 100.405 s | 100 / 187 | 28 | 1.366 s |
| 14 | Fixes only | 1,318.18 | 124.78 | 99.435 s | 100.507 s | 99 / 193 | 29 | 1.374 s |

The first three starts preceded a long interruption. We excluded interrupted attempts and resumed when the GPU was idle. The first comparison for block selection crosses that gap. Its median wall time was within 0.002 seconds of the historical median. The two fixes-only controls around the allocation tests differed by 8.75% in generation speed, so the apparent improvement over those controls is inconclusive. Attention reduction saved under 0.04 seconds against the historical median, within the measured variation. These results measure one synthetic coding prompt.

</details>

## Earlier 128K measurements

A community fork of [Paperniuk’s M1/M2 port](https://github.com/paperniuk/splash) of [Inco’s Splash](https://github.com/incoai/splash), based on [PR #186](https://github.com/paperniuk/splash/pull/186). The results below come from an Apple M1 Ultra with 48 GPU cores and 64 GiB of unified memory.

## Performance enhancements

### 128K context

**128K is the publication standard for this fork.** Each benchmark uses **131,072 uncached input tokens** and **128 greedy output tokens**. We use shorter prompts locally to screen patches. To qualify as an optimisation, a patch must show a repeatable gain at 128K with the same model and settings.

Wall time includes the request and response, excluding model load and warm-up. Compare builds within each model. The tokenisers fit different amounts of source text into the same token budget.

| Model | Build | Runs | Prefill tokens/s | Generation tokens/s | Wall time | Peak engine memory |
|---|---|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B Unbound oQ45 | Splash 1.8.2-m1 | 2 | 1,197.59 | 113.70 | 110.62 s | 24.69 GiB |
| Qwen4-35B-A3B Unbound oQ45 | **M1 Ultra** | 2 | **1,318.09** | **133.05** | **100.45 s** | 25.27 GiB |
| Muse Glimmer 1.5 30B Q4_K | llama.cpp Metal | 1 | 133.77 | 15.39 | 988.18 s | Unrecorded |
| Muse Glimmer 1.5 30B Q4_K | **Splash v6** | 1 | **217.56** | **55.86** | **604.79 s** | 19.40 GiB |

**[Qwen4 at 128K](docs/m1-ultra.md)** finished 10.17 seconds sooner. Median prefill improved 10.06% and generation improved 17.02%. Time to first token fell from 109.45 to 99.44 seconds. Peak engine memory rose by 0.58 GiB. The second pair reversed the run order. All four answers matched byte for byte.

**[Muse Glimmer 1.5 at 128K](docs/muse-1.5.md)** finished 6 minutes 23 seconds sooner. Prefill throughput rose 62.64%. Each engine ran once. Splash used BF16 KV with DFlash and llama.cpp used F16 KV without DFlash. These measurements compare the complete configurations.

### Reproduce the 128K inputs

Verify the exact synthetic inputs offline with Python 3.10 or newer. Add `--text` to read a prompt or `--ids` to export its token array.

```sh
python3 dev/benchmarks/qwen4_128k.py
python3 dev/benchmarks/muse_station.py --size 128
```

[Qwen4 setup and timings](docs/m1-ultra.md#reproduce-the-128k-input) · [Muse v6 build and timings](docs/muse-1.5.md#reproduce-the-128k-run)

### What changed

- Process up to 4,096 Qwen4 target rows per prefill chunk while preserving DFlash2’s 2,048-token window. Split capture work at draft boundaries.
- Use a 16-SIMD-group Gated DeltaNet path on eligible single-lane, 48-core verification steps. Other shapes retain the existing path.
- Optimise selected Q4_K expert and Q8_0 projection kernels for GGUF models. The Unbound comparison uses MLX affine weights, so it does not measure GGUF-specific gains.
- The separate Muse v6 build reuses unpacked weights, shares projection work between Metal and Accelerate, and uses smaller threadgroups for BF16 attention.

### Build and branches

The `m1-ultra` branch carries the measured Qwen4 build. The `benchmarks/muse-1.5` branch preserves the Muse v6 source. Review branches hold experiments until their correctness and performance are established. The original `m1` branch preserves the source port at fork creation.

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
