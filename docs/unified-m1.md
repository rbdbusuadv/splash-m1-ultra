# One Splash M1 build for three models at 128K

> Historical comparisons of `59ff8c53` and `c7b11372`. The [current settings](../README.md#settings-for-the-published-128k-runs) use full verification and exact cached states for Qwen4, the Q4_K_S v6 checkpoint for Muse and 2,048-row prefill for Nano.

## Verified build at 128K

Revision `59ff8c53` runs all three models on the same [executable and Metal libraries](nano-cause.md#reproduction-and-limits). Four cold requests across the three models each reproduced their model’s original answer. The [Nano ordering investigation](nano-cause.md) explains what changed since the earlier comparison.

| Model | Cold runs | Prefill tokens/s | Generation tokens/s | First token (s) | Wall (s) | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B Unbound oQ45 | 1 | 1,317.35 | 125.18 | 99.50 | 100.58 | 25.35 |
| Muse Glimmer 1.5 30B Q4_K | 1 | 218.17 | 55.82 | 600.79 | 603.12 | 19.37 |
| Mistral 5 Nano Unbound MXFP4_MOE | 2 | 763.79 | 45.07 | 171.61 | 174.46 | 50.41 |

The tests used the model-specific station inputs on a 48-core M1 Ultra with 64 GiB of memory. Each fresh process received 131,072 uncached prompt tokens and produced 128 greedy tokens. The server reported zero matched input tokens. First-token time includes queueing. Generation covers the next 127 intervals. Wall time excludes model loading and warm-up. Nano’s two runs are summarised by their median.

| Model | Prefill vs archive | Generation vs archive | Wall time vs archive |
|---|---:|---:|---:|
| Qwen4-35B-A3B Unbound oQ45 | -0.06% | -5.91% | +0.12% |
| Muse Glimmer 1.5 30B Q4_K | +0.28% | -0.08% | -0.28% |
| Mistral 5 Nano Unbound MXFP4_MOE | -0.003% | -0.46% | -0.01% |

The [earlier paired tests](#fresh-control-with-the-original-tuned-qwen4-build) measured 124.62 tokens/s on the original Qwen4 build, below the archive’s 133.05. The current run accepted 101 of 186 draft proposals. We cannot attribute the difference from the archive to the unified build. Both Qwen4 and Muse have only one cold sample at this revision.

### Reproducing the current results

Follow the [128K procedure](#reproduce-the-128k-comparison) using revision `59ff8c53` for all three models. Keep Qwen4 at 524,288 tokens with NVFP4 and automatic DFlash2 verification. The Muse benchmark uses the original Q4_K checkpoint, BF16, full verification and 132,096 tokens of capacity. Other checkpoints need their own measurements. For Nano use the [FP8 procedure](nano-stability.md#reproduction) at 262,144 tokens and the default GPU scheduling bounds. The [earlier native test failures](#test-coverage-and-open-issues) remain open.

### Cache behaviour

The cold benchmarks disable SSD caching. For ongoing sessions Qwen4 and Muse support `--persistent-cache` with a nonzero SSD allowance. Remove `--max-cache-disk 0` when enabling it. Each model can restore its own matching prompt prefix from a previous session. A change near the start of the prompt may reduce reuse. The [cache documentation](server.md#persistent-cache) covers storage, quotas and eviction.

Nano supports replay while its process stays alive. The resident Nano engine rejects `--persistent-cache`. Its in-memory replay timing measures a separate request in the same process.

## Earlier build at 128K

> Historical results for revision `c7b11372`. The [Nano stability follow-up](nano-stability.md) covers the changes since these measurements. Check out the historical revision to inspect the original kernel and reproduce the earlier diagnostics.

**Review candidate.** On the 48-core M1 Ultra with 64 GiB of unified memory, one build completed all three workloads. Qwen4 and Muse matched their archived outputs byte for byte. **Both unified Nano runs produced the same answer, which differed from the archive and fresh control.** Keep the existing builds in service until the Nano difference is understood.

| Model | Build | Runs | Prefill tokens/s | Generation tokens/s | First token | Wall time | Peak engine memory |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B Unbound oQ45 | Splash M1 unified | 2 | 1,317.18 (-0.07%) | 124.51 (-6.42%) | 99.51 s | 100.59 s | 25.27 GiB |
| Muse Glimmer 1.5 30B Q4_K | Splash M1 unified | 1 | 219.78 (+1.02%) | 55.76 (-0.18%) | 596.37 s | 598.70 s | 19.37 GiB |
| Mistral 5 Nano 95B-A7B Unbound MXFP4_MOE | Splash M1 unified | 2 | 763.47 (-0.04%) | 44.87 (-0.92%) | 171.68 s | 174.55 s | 50.47 GiB |

Percentages compare the unified build with each model's [historical Splash result](../README.md#128k-context). Each fresh process handled 131,072 uncached station tokens and 128 greedy outputs. The client set temperature to zero, ignored EOS and used a unique cache salt. All token counts were exact, with no truncation or prompt reuse. Generation spans the 127 intervals after the first token. First-token time includes server queueing. Wall time includes client overhead and excludes model loading and warm-up.

## Qwen4 Unbound

The tables use medians where there are multiple runs and calculate differences before rounding.

| Metric | Reference | Unified | Difference | Change |
|---|---:|---:|---:|---:|
| Prefill (tokens/s) | 1,318.087 | 1,317.180 | -0.908 | -0.07% |
| Generation (tokens/s) | 133.045 | 124.509 | -8.536 | -6.42% |
| First token (s) | 99.442 | 99.510 | +0.069 | +0.07% |
| Wall (s) | 100.454 | 100.588 | +0.133 | +0.13% |
| Peak engine (GiB) | 25.269 | 25.269 | +0.000 | +0.00% |

### Fresh control with the original tuned Qwen4 build

The original Qwen4 build also fell below its historical generation rate. In two fresh pairs, unified generation was 124.51 tokens/s against 124.62 on the original (-0.09%). The two pairs reversed order, with a new process for each measurement. Unified generation was 123.79–125.23 tokens/s and the control achieved 124.51–124.73. The historical rate remains unexplained. The unified build led in the first pair and trailed in the second.

| Metric | Reference | Unified | Difference | Change |
|---|---:|---:|---:|---:|
| Prefill (tokens/s) | 1,317.242 | 1,317.180 | -0.062 | -0.005% |
| Generation (tokens/s) | 124.620 | 124.509 | -0.111 | -0.09% |
| First token (s) | 99.506 | 99.510 | +0.005 | +0.005% |
| Wall (s) | 100.583 | 100.588 | +0.005 | +0.005% |
| Peak engine (GiB) | 25.269 | 25.269 | +0.000 | +0.00% |

The unified engine processed 32 batches of 4,096 tokens. All Qwen4 runs accepted 101 of 187 draft tokens (54.01%) over 27 cycles, matching the archive. Separate follow-ups reused 131,040 tokens in memory with a median unified first-token time of 129.51 ms.

## Muse Glimmer 1.5

| Metric | Reference | Unified | Difference | Change |
|---|---:|---:|---:|---:|
| Prefill (tokens/s) | 217.559 | 219.785 | +2.226 | +1.02% |
| Generation (tokens/s) | 55.863 | 55.764 | -0.099 | -0.18% |
| First token (s) | 602.467 | 596.366 | -6.101 | -1.01% |
| Wall (s) | 604.791 | 598.696 | -6.095 | -1.01% |
| Peak engine (GiB) | 19.396 | 19.368 | -0.029 | -0.15% |

The unified engine processed the original Q4_K checkpoint in 64 batches of 2,048 tokens. It accepted 106 of 154 draft tokens (68.83%) over 22 cycles, matching the archive. A separate follow-up reused 131,040 tokens in memory and returned its first token in 471.23 ms. With one run per build, the six-second reduction in wall time needs replication.

## Mistral 5 Nano Unbound

| Metric | Reference | Unified | Difference | Change |
|---|---:|---:|---:|---:|
| Prefill (tokens/s) | 763.814 | 763.475 | -0.339 | -0.04% |
| Generation (tokens/s) | 45.283 | 44.865 | -0.417 | -0.92% |
| First token (s) | 171.605 | 171.679 | +0.074 | +0.04% |
| Wall (s) | 174.483 | 174.546 | +0.063 | +0.04% |
| Peak engine (GiB) | 50.466 | 50.466 | +0.000 | +0.00% |

We verified both original GGUF shards and ran direct generation without a draft. The fresh original Nano build reproduced the archive. Both unified runs agreed with each other and differed from the original. This is a reproducible output difference in the tested configurations. Treat it as a potential regression until the cause is isolated.

### Fresh control with the original Nano build

| Metric | Reference | Unified | Difference | Change |
|---|---:|---:|---:|---:|
| Prefill (tokens/s) | 763.436 | 763.475 | +0.039 | +0.005% |
| Generation (tokens/s) | 44.861 | 44.865 | +0.004 | +0.009% |
| First token (s) | 171.688 | 171.679 | -0.009 | -0.005% |
| Wall (s) | 174.555 | 174.546 | -0.008 | -0.005% |
| Peak engine (GiB) | 50.466 | 50.466 | +0.000 | +0.00% |

The original Nano executable and unified candidate used identical Metal libraries. The original native build contained objects from two SDK versions. The clean candidate used one. When rebuilt with the same SDK, the original Nano model, resident decoder and GPU operation source files produced object files identical to the candidate’s. The timed control used the archived executable, so the comparison also includes any toolchain effects.

Each process used the same warm-up, prompt, greedy settings and token budget. The archive and the first unified answer share 98 leading bytes. The unified continuation adds `Optional` to a Python import, then uses different type annotations and data structures. The different continuations limit the value of a direct generation speed comparison.

Each Nano trial recorded one failure to save replay state for a future turn. The cold responses were complete. Cached Nano follow-ups remain unverified. The [resident decoder](../runtime/model/ResidentDecoder.hpp#L51-L52) returns empty state reservations and snapshots. A [KV-only restore](../runtime/model/ResidentDecoder.cpp#L288-L290) is unsupported because the model also needs its recurrent state. The [engine](../runtime/engine/Engine.cpp#L1668-L1689) records a publication failure when no state can be saved. This behaviour predates the unified build.

| Nano trial | Identical leading bytes vs archive | Answer SHA-256 |
|---|---:|---|
| 1 · unified | 98 | `a4581e486e3a54e8973774c6d0262ecc6f8cda8a222eac99d2fc24c5c4849440` |
| 2 · control | 600 | `f3a2b4a80cca5dc1cdf5d5c0c56978083b888c6c357aa2181efc7f5c893130d5` |
| 3 · unified | 98 | `a4581e486e3a54e8973774c6d0262ecc6f8cda8a222eac99d2fc24c5c4849440` |

### Testing whether attention depends on key order

Nano's [decode indexer](../runtime/ops/ResidentOps.cpp#L91-L101) selects 2,048 keys. For scores above the threshold, [GPU threadgroups reserve output positions](../runtime/metal/kernels/shared/dsa_attention.metal#L716) as they finish. The [attention kernel](../runtime/metal/kernels/shared/dsa_attention.metal#L1019) reads the keys in that order. Changing the order of floating-point sums can affect rounding.

The [standalone 128K diagnostic](../dev/tests/engine/nano_order_probe.mm) holds the inputs fixed, checks the selected IDs against a known set and compares BF16 attention outputs before and after sorting. It also replays each observed order. Run it after the native build.

```sh
xcrun -sdk macosx clang++ -std=c++20 -O2 -Wall -Wextra -Werror \
  -Iruntime -Idev/tests/engine -Idev -mmacosx-version-min=26.4 -fobjc-arc \
  dev/tests/engine/nano_order_probe.mm build/engine/libsplash.a \
  -framework Accelerate -framework Foundation -framework Metal \
  -framework IOKit -framework IOSurface -o build/nano-order
build/nano-order build/splash.metallib
```

Across 100 M1 Ultra trials, the selected set was correct every time. We observed 100 key orders and 26 distinct BF16 output vectors. Replaying each order reproduced its exact output. Sorting the IDs yielded one identical output across all trials. The largest absolute change relative to the first vector was 7.62939e-06 across 4,096 elements.

This isolated test measures numerical stability at one attention operation. It cannot tell us whether rounding changed the winning token in the full model. The tested engine still uses the original selection path. A useful next experiment is to stabilise key ordering, capture the leading logits at the first differing token and repeat the archived 128K trial on both paths.

## Individual cold trials

| Model and build | Prefill | Generation | First token (s) | Wall (s) | Peak GiB | GPU % | Swap Δ MiB | Swap in / out MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 · Qwen4 unified | 1,316.96 | 125.23 | 99.527 | 100.598 | 25.269 | 99.78 | +0.00 | 0.125 / 0.000 |
| 2 · Muse unified | 219.78 | 55.76 | 596.366 | 598.696 | 19.368 | 97.76 | -8.00 | 1.625 / 0.000 |
| 3 · Qwen4 control | 1,316.79 | 124.73 | 99.540 | 100.617 | 25.269 | 99.77 | +0.00 | 0.000 / 0.000 |
| 4 · Qwen4 control | 1,317.70 | 124.51 | 99.471 | 100.548 | 25.269 | 99.77 | +0.00 | 0.000 / 0.000 |
| 5 · Qwen4 unified | 1,317.40 | 123.79 | 99.494 | 100.577 | 25.269 | 99.79 | +0.00 | 0.062 / 0.000 |
| 6 · Nano unified | 763.10 | 44.86 | 171.763 | 174.630 | 50.466 | 99.08 | +0.00 | 2.438 / 0.000 |
| 7 · Nano control | 763.44 | 44.86 | 171.688 | 174.555 | 50.466 | 99.08 | +0.00 | 0.125 / 0.000 |
| 8 · Nano unified | 763.85 | 44.87 | 171.595 | 174.463 | 50.466 | 99.08 | +0.00 | 0.000 / 0.000 |

Rates are tokens/s. GPU utilisation is the mean of whole-device samples starting one second into the request. It cannot establish occupancy on individual cores. Thermals were nominal and memory pressure was normal at the start and end of every trial. We checked other engine activity and excluded desktop compositing from competing Metal work. The largest observed contribution from other tracked processes was 10.88 ms. Swap counters cover the whole machine.

Archived average GPU utilisation was 99.81% for Qwen4, 97.44% for Muse and 99.03% for Nano. Net swap use was unchanged in all three historical comparisons. The Qwen4 and Muse archives lack swap I/O totals. Nano recorded 0.55 MiB in and zero out. The Qwen4 archive lacks a replay failure counter. Neither Qwen4 nor Muse recorded any replay failures during the new cold trials.

## Checksums

The input digest covers the ASCII token array produced by Python's default `json.dumps(ids)`. The output digest covers the UTF-8 response text. These are the archived digests. Every input matched. The Nano section lists the new output digests.

| Model | Token IDs, SHA-256 | Answer, SHA-256 |
|---|---|---|
| Qwen4 | `58655876df2decfe1de7bbc04684114dc97fa9adf3bc77345ecc2d37a59a7fce` | `5a00d1163e4b7ba260d89edf33eb4bc29aa655e0b8f0417178d4405a4815bac1` |
| Muse | `afadb4fa632b277068956e85e50dd5c46be7e6d4ac454ad9fd80d3968a4deb2e` | `1fbdf71addc6eff96c66f3ed075ab053d98e98a13c71564a3940cca7081b8f7f` |
| Nano | `202cadf77ef42726a0e773a46f49423d7c6bc6a88edbb73dac8ec4cef7f6c431` | `f3a2b4a80cca5dc1cdf5d5c0c56978083b888c6c357aa2181efc7f5c893130d5` |

The native build reproduced byte for byte on a clean rebuild with the same toolchain. These are the files used in every unified trial. Different toolchains can produce different hashes.

| File | SHA-256 |
|---|---|
| `splash` | `2fac1ffcf3ac2b15abcaebebf9791ca797025f8bb53dda4b589afe1651264d5a` |
| `splash.metallib` | `8c09d9b7459ec4302bf183c966ddd7a17ac9ada3807bafc3757ccf6bcf228af9` |
| `host-step.metallib` | `9f94af73a1a7ab440d381268281989cb80698b3921ebec95772e2b889fc54ffb` |

## Test coverage and open issues

- All 1,442 server tests and 17 benchmark tests passed. On the development Mac the Metal projection suite passed, including staged embedding gathers across 55 formats. The model execution plan, command limits, scheduler, workspace, attention sweep and runtime status checks passed.
- Eight groups in the full native CPU suite still fail. All eight also failed on the original Nano runtime, which needed a test-only correction to compile the prefill budget check. The check now accounts for the tuned 4,096-row limit. The affected groups are kernel selection, engine memory planning, model boundaries, timing profiles, engine behaviour, runtime bootstrap, native arguments and engine simulation. The engine group alone had 70 failing tests. These include checkpointing and cache recovery cases that a single cold request cannot validate.
- Of 492 installer cases, 28 were skipped and one Bash completion test reported 15 failing subcases. The same completion failures occurred on the unchanged fork base.

**Recommendation.** Keep the candidate under review. Investigate the native failures, Nano output variation and replay issue before a release. Repeat Muse and Nano with paired controls before drawing conclusions about small performance differences. Qwen4 needs a separate investigation into the gap from its published generation rate.

## What changed

This review branch combines the [Nano port in PR #181](https://github.com/paperniuk/splash/pull/181) and multi-shard GGUF support with the tuned [PR #186](https://github.com/paperniuk/splash/pull/186) engine. All three models use one executable, one pair of Metal libraries and the same server code. They load one at a time. Their weights, tokenizer, draft and configuration remain specific to each model.

Qwen4 processes up to 4,096 prefill rows while retaining its 2,048-token DFlash2 window. Muse needs 2,048 rows to run its tuned CPU projections and small BF16 attention kernels. The engine selects that size for single-lane BF16 Muse with Accelerate enabled. The scheduler, memory planner and warm-up use the selected size. Nano streams input embedding rows and decodes directly. The shared server also includes the Qwen tool-call boundary fix alongside the Tekken chat format.

## Reproduce the 128K comparison

Use a separate Git checkout of this branch. The repository’s automatic source archive excludes the tests and benchmark clients. Build once on Apple Silicon with Xcode's Metal toolchain and verify the build identity. Keep the same build outputs for all three trials.

```sh
make -j4 all verify-build-identity
shasum -a 256 build/splash build/splash.metallib build/host-step.metallib
python3 -m unittest dev.tests.tools.test_qwen4_128k dev.tests.tools.test_muse_station dev.tests.tools.test_nano_station
```

Use the reference models and token arrays in the linked reports. Each trial needs its own isolated server, empty cache and data directory. Keep other GPU workloads idle. Allow only one request at a time.

| Model and input | Settings for this build |
|---|---|
| [Qwen4 Unbound oQ45](m1-ultra.md) | Original MLX affine weights, matching DFlash2 draft, automatic verification, NVFP4 KV, BF16 activations, FP32 recurrent state and INT8 cached states. Set the server limit to 524288 tokens. |
| [Muse Glimmer 1.5 30B Q4_K](muse-1.5.md) | Original INT4 Q4_K GGUF and matching DFlash draft. Use BF16 KV and activations with full verification. Set `SPLASH_MUSE_ACCELERATE=1`, `SPLASH_MUSE_DRAFT_ROWS=8` and the server limit to 132096 tokens. |
| [Mistral 5 Nano Unbound MXFP4_MOE](mistral-5-nano.md) | Two GGUF shards with Tekken v15, streamed Q8_0 embeddings and direct decoding. Set `SPLASH_NANO_STREAM_EMBEDDINGS=1` and the server limit to 262144 tokens. |

The server limits leave space for generation. Every measured prompt contains exactly 131,072 token IDs. Disable the Neural Engine and disk caching. Use full GPU share and fresh salts. The Nano client includes its original three-token warm-up before timing. Measure any cached follow-ups separately. For Qwen4 add `--follow-up` to the cold command. The separate Muse probe appended the same follow-up text tokenised for Muse and reused the salt from the first request.

### Start an isolated trial from source

The measured runs used a packaged copy of the checkout with Python 3.13. For a source checkout, prepare its environment once with `make install-environment`. Use a fresh shell per model. Set `BENCH_PORT` to a free test port and `BENCH_MODEL` to the corresponding model ID in `owner/model` form. For Qwen4 the client expects `kelvincht/Qwen4-35B-A3B-Unbound-oQ45-Splash`. Use the original Q4_K filename for Muse and a model ID containing both `Nano` and `Unbound` for Nano. Use absolute paths for the model variables. `QWEN_DIR` contains the original MLX model, `MUSE_GGUF` is the original target file and `NANO_DIR` contains both shards and the tokenizer. The two draft variables point to the matching draft directories.

Choose one command block per trial. The source launcher checks the build at startup. Confirm the hashes before timing and stop the process before switching models.

```sh
# Qwen4
SPLASH_DATA_DIR="$(mktemp -d)" python3 install/launcher.py serve --offline \
  --model "$BENCH_MODEL" --model-dir "$QWEN_DIR" --draft-model "$QWEN_DRAFT" \
  --port "$BENCH_PORT" --max-context 524288 --kv-format nvfp4 --verify-rows auto \
  --max-concurrent-requests 1 --max-cache-disk 0 --idle-release 120 --disable-ane
```

```sh
# Muse
SPLASH_MUSE_ACCELERATE=1 SPLASH_MUSE_DRAFT_ROWS=8 SPLASH_DATA_DIR="$(mktemp -d)" \
  python3 install/launcher.py serve --offline --model "$BENCH_MODEL" \
  --model-dir "$MUSE_GGUF" --draft-model "$MUSE_DRAFT" --port "$BENCH_PORT" \
  --max-context 132096 --weights original --kv-format bf16 --verify-rows all \
  --max-concurrent-requests 1 --max-cache-disk 0 --idle-release off --disable-ane
```

```sh
# Nano
SPLASH_NANO_STREAM_EMBEDDINGS=1 SPLASH_DATA_DIR="$(mktemp -d)" \
  python3 install/launcher.py serve --offline --model "$BENCH_MODEL" \
  --model-dir "$NANO_DIR" --port "$BENCH_PORT" --max-context 262144 \
  --idle-release off --disable-ane
```

### Measure a request

Run just the matching client in a second shell after each fresh start. The original Qwen4 and Muse measurements used previously prepared model directories with the packaged server. The examples above use the source launcher to prepare local files. Check the reported model identity before comparing results. Set `BENCH_URL` to the local test server's HTTP origin with a numeric loopback address and explicit port. Set `BENCH_MODEL` to its served model name. Omit `--run` and `--model` to verify the corresponding input offline.

```sh
python3 dev/benchmarks/qwen4_128k.py --run "$BENCH_URL" --model "$BENCH_MODEL"
python3 dev/benchmarks/muse_station.py --size 128 --run "$BENCH_URL" --model "$BENCH_MODEL"
python3 dev/benchmarks/nano_station.py --run "$BENCH_URL" --model "$BENCH_MODEL"
```

Check output digests, request counts, memory pressure, swap, thermals and competing GPU activity. Recheck the build hashes between trials. Compare only within a model. A 128-token continuation tests throughput and output consistency on this input. It cannot establish answer quality across tasks.
