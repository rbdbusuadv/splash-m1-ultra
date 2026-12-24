# Mistral 5 Nano Unbound at 128K on the unified M1 build

> Historical results at `b8b47c45`. The [follow-up investigation](nano-cause.md) identifies two causes and restores the archived answer. The FP8 reproduction steps below also apply to the follow-up. Use the historical revision to reproduce this report.

**The FP8 candidate produced the same 624-byte answer on two independent starts and both cached replays.** Its median prefill was **764.16 tokens/s** and generation was **44.95 tokens/s**. The previous unified build measured 763.48 and 44.82 tokens/s on the same machine with the same GPU limit. A difference below 0.3% in this small sample is consistent with similar cold performance. Generation was 0.73% below the single archived run at 45.28 tokens/s.

The most useful change for this workload was successful prefix reuse. Repeating the identical FP8 request took **2.96 seconds** at the median, with the first token after about **130 ms**. The previous build failed to save its replay point. No replay time is available for that control.

**Repeatability and historical agreement give different results.** The fresh control matched the earlier unified answer. Both revised FP8 answers differed from that answer after 98 bytes, where the earlier build added `Optional` to a Python import. They differed from the original Nano answer after 161 bytes, inside a docstring. The previous unified build also agreed with itself across runs. These comparisons do not show that a particular continuation is more accurate. One synthetic prompt and 128 generated tokens cannot establish code quality or general determinism.

**Keep FP8 as the default.** The two BF16 starts and their replays agreed with one another. Their answer shared the first 430 bytes with the previous unified answer and the first 98 bytes with the revised FP8 answer. BF16 prefill was 2.49% slower than revised FP8. Generation was 0.94% faster, but the different continuations limit that comparison. BF16 took 4.36 seconds longer overall and used 1.24 GiB more memory. It remains an opt-in precision experiment.

The revised FP8 build used 86.94 MiB less before capturing a checkpoint and 56.75 MiB less at peak than the fresh FP8 control. With one saved checkpoint, FP8 left 2.51 GiB under the engine limit and BF16 left 1.27 GiB. No cold run wrote to swap. The larger GPU budget made the full-capacity BF16 test possible. It does not establish a speedup from raising the limit.

## Cold measurements

| Build | Cold runs | Prefill tokens/s | Generation tokens/s | First token (s) | Wall (s) | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|
| Archived Nano · FP8 | 1 | 763.814 | 45.283 | 171.605 | 174.483 | 50.466 |
| Earlier unified · FP8 | 2 | 763.475 | 44.865 | 171.679 | 174.546 | 50.466 |
| Fresh unified control · FP8 | 1 | 763.476 | 44.820 | 171.680 | 174.550 | 50.466 |
| Review · FP8 | 2 | 764.162 | 44.950 | 171.525 | 174.386 | 50.411 |
| Review · BF16 | 2 | 745.101 | 45.374 | 175.913 | 178.747 | 51.651 |

Each row shows the median for its build and precision. The [archived Nano](mistral-5-nano.md) and [previous unified trials](unified-m1.md) are historical references. The fresh control uses the unchanged unified executable and its original Metal libraries.

### Change from each reference

| Review precision | Reference | Prefill | Generation | First token | Wall time | Peak memory |
|---|---|---:|---:|---:|---:|---:|
| FP8 | Fresh unified control · FP8 | +0.09% | +0.29% | -0.09% | -0.09% | -0.11% |
| FP8 | Earlier unified · FP8 | +0.09% | +0.19% | -0.09% | -0.09% | -0.11% |
| FP8 | Archived Nano · FP8 | +0.05% | -0.73% | -0.05% | -0.06% | -0.11% |
| BF16 | Fresh unified control · FP8 | -2.41% | +1.24% | +2.47% | +2.40% | +2.35% |
| BF16 | Earlier unified · FP8 | -2.41% | +1.13% | +2.47% | +2.41% | +2.35% |
| BF16 | Archived Nano · FP8 | -2.45% | +0.20% | +2.51% | +2.44% | +2.35% |
| BF16 | Review · FP8 | -2.49% | +0.94% | +2.56% | +2.50% | +2.46% |

### Individual cold runs

| Build | Trial | Prefill | Generation | First token (s) | Wall (s) | Peak GiB | GPU % | Swap read / written (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Review · FP8 | 1 | 764.267 | 44.901 | 171.502 | 174.366 | 50.411 | 99.07 | 1.625 / 0.000 |
| Fresh unified control · FP8 | 2 | 763.476 | 44.820 | 171.680 | 174.550 | 50.466 | 99.07 | 1.000 / 0.000 |
| Review · FP8 | 3 | 764.056 | 44.999 | 171.548 | 174.405 | 50.411 | 99.08 | 0.000 / 0.000 |
| Review · BF16 | 4 | 745.013 | 45.335 | 175.934 | 178.770 | 51.651 | 99.10 | 0.000 / 0.000 |
| Review · BF16 | 5 | 745.188 | 45.412 | 175.892 | 178.723 | 51.651 | 99.10 | 0.062 / 0.000 |

GPU utilisation is a whole-device sample after the first second. It does not establish occupancy of every core. Swap counters measure the entire system. All accepted runs reported normal memory pressure and nominal thermals before and after the request.

## Exact output checks

| Build | Trial | Answer bytes | Leading bytes shared with archived Nano | Leading bytes shared with earlier unified | Answer SHA-256 |
|---|---:|---:|---:|---:|---|
| Archived Nano · FP8 | Historical | 600 | 600 | 98 | `f3a2b4a80cca5dc1cdf5d5c0c56978083b888c6c357aa2181efc7f5c893130d5` |
| Earlier unified · FP8 | Historical | 576 | 98 | 576 | `a4581e486e3a54e8973774c6d0262ecc6f8cda8a222eac99d2fc24c5c4849440` |
| Review · FP8 | 1 | 624 | 161 | 98 | `80c8bd9c802d899b70de0ac860f46c5a42f8b65e07e769ef0187f970c2057066` |
| Fresh unified control · FP8 | 2 | 576 | 98 | 576 | `a4581e486e3a54e8973774c6d0262ecc6f8cda8a222eac99d2fc24c5c4849440` |
| Review · FP8 | 3 | 624 | 161 | 98 | `80c8bd9c802d899b70de0ac860f46c5a42f8b65e07e769ef0187f970c2057066` |
| Review · BF16 | 4 | 555 | 98 | 430 | `2d18d75f8a9e2ff9df0dcbbca4c62035d13e2334b6999963ea024ca914539117` |
| Review · BF16 | 5 | 555 | 98 | 430 | `2d18d75f8a9e2ff9df0dcbbca4c62035d13e2334b6999963ea024ca914539117` |

## Repeating the same request

| Build | Trial | Saved states / failures on cold run | Reused inputs | Fresh inputs | First token (ms) | Replay wall (s) | Identical bytes |
|---|---:|---:|---:|---:|---:|---:|---|
| Review · FP8 | 1 | 1 / 0 | 131,040 | 32 | 132.81 | 2.966 | Yes |
| Fresh unified control · FP8 | 2 | 0 / 1 | — | — | — | — | No replay |
| Review · FP8 | 3 | 1 / 0 | 131,040 | 32 | 126.84 | 2.949 | Yes |
| Review · BF16 | 4 | 1 / 0 | 131,040 | 32 | 132.40 | 2.935 | Yes |
| Review · BF16 | 5 | 1 / 0 | 131,040 | 32 | 137.17 | 2.938 | Yes |

The cold request saved a checkpoint for the candidate. Its repeat used the same cache salt, reused 131,040 tokens and processed the last 32 again to obtain the first logit. These replay times are excluded from the cold tables. They apply to identical prompts. A changed prompt, eviction or memory pressure can reduce reuse.

## What changed

**Sparse attention.** The [previous diagnostic](unified-m1.md#testing-whether-attention-depends-on-key-order) selected the same 2,048 keys in 100 trials but emitted 100 different orders. The test produced 26 distinct BF16 attention vectors. Replaying each order reproduced its output. The revised [Metal kernel](../runtime/metal/kernels/shared/dsa_attention.metal) counts the above-threshold and equal-score keys in contiguous groups. Each group calculates its offset from the preceding counts and emits keys in ascending position order. Lower positions win ties. This keeps the existing number of dispatches. We used the [community ordering fix](https://github.com/UtmostMaker/splash/commit/f8ac6c8aa53ffa9ba7d266451f0b65349f005ba6) as a reference.

On the M1 Ultra the new kernel produced one order and one vector in 100 trials. All selected sets agreed with the CPU reference. The test also checks 28 cutoff, tie and boundary cases. This isolates one source of floating-point variation. The full-model tests cannot identify which operation determined any particular winning token.

**Recurrent state.** The GDP implementation in this fork uses separate state rows and already synchronises the shared reads we checked. We left the arithmetic and barriers unchanged. A standalone test compared the output, recurrent state and convolution history for single and split prefill followed by fused decode. It passed 100 trials on the Ultra.

**Replay.** Nano needs a recurrent state at the same token boundary as the saved KV pages. The [resident decoder](../runtime/model/ResidentDecoder.cpp) captures that state at prefill boundaries. It checks ownership and the exact boundary before restore. The memory governor admits up to three live FP32 copies on demand at 30.19 MiB each. A missed reservation still allows cold generation. The model keeps DSA pages across weight release, so the released process can retain 1.26 GiB of FP8 pages or 2.50 GiB of BF16 pages in addition to working buffers and snapshots.

**Memory and precision.** GPU-only execution shares the score buffer across stages with disjoint lifetimes. The ANE path keeps independent storage. The default remains block-scaled FP8. The optional BF16 mode stores keys, values and index keys in BF16, which changes the numerical computation. It adds 1,270.16 MiB at a 262,144-token server capacity. The BF16 kernels and dispatches adapt [UtmostMaker’s implementation](https://github.com/UtmostMaker/splash/commit/5116c8740b688d291e418ffd162267fd0e1cc2ce) under Apache-2.0.

## Reproduction

Use the [original Unbound shards, Tekken v15 tokenizer and input](mistral-5-nano.md). All new comparisons use a 48-core Apple M1 Ultra with 64 GiB of unified memory. The GPU wired limit was 54 GiB for both the fresh control and candidate. Splash allowed 52.92 GiB. The earlier runs used automatic macOS settings and a 50.80 GiB engine budget. The benchmark client does not change system settings.

1. Build with `make -j6 all`, then run `make verify-build-identity`. Use the [previous unified revision](unified-m1.md) at `c7b11372` for the control.
2. Use an isolated server with one request at a time, full GPU share, direct decoding, no ANE and no disk cache. Set `SPLASH_NANO_STREAM_EMBEDDINGS=1` and pass `--max-context 262144 --idle-release off --disable-ane`. Unset `SPLASH_NANO_BF16_KV` for FP8. For a separate BF16 run set `SPLASH_NANO_BF16_KV=1` before starting the candidate. Check the reported KV format and context.
3. For each cold trial start a fresh server process with an empty data directory and loaded weights. Set `BENCH_URL` and `BENCH_MODEL` as in the [original instructions](mistral-5-nano.md#reproduce-the-128k-run). Use the client from this review.

```sh
python3 dev/benchmarks/nano_station.py --run "$BENCH_URL" --model "$BENCH_MODEL" --replay
```

Omit `--replay` for the unmodified control. The client warms up on three tokens, waits three seconds and sends the exact 131,072-token array with a fresh salt, temperature zero, EOS ignored and a 128-token output budget. The SHA-256 of the token array is `202cadf77ef42726a0e773a46f49423d7c6bc6a88edbb73dac8ec4cef7f6c431`. The replay option repeats the identical request with the same salt, checks the cache counters and compares the UTF-8 answer hashes. Use fresh processes to measure cold repeats. Wall time excludes loading and warm-up. Generation rates cover the 127 intervals after the first token.

### Standalone checks

After building the engine, run the following without model files.

```sh
for probe in order gdp bf16; do
  xcrun -sdk macosx clang++ -std=c++20 -O2 -Wall -Wextra -Werror \
    -Iruntime -Idev/tests/engine -Idev -mmacosx-version-min=26.4 -fobjc-arc \
    "dev/tests/engine/nano_${probe}_probe.mm" build/engine/libsplash.a \
    -framework Accelerate -framework Foundation -framework Metal \
    -framework IOKit -framework IOSurface -o "build/nano-$probe" || exit 1
  "build/nano-$probe" build/splash.metallib || exit 1
done
python3 -m unittest dev.tests.tools.test_nano_station
```

### Verification limits

The three standalone probes passed on the development Mac with and without Metal shader validation. The order and GDP probes also ran on the Ultra. The BF16 probe checks format selection, memory accounting and attention when the physical page order is reversed. All 1,442 server tests and 21 benchmark-client tests passed.

The native CPU suite still fails in the [same eight groups as the previous unified build](unified-m1.md#test-coverage-and-open-issues). The groups include engine behaviour, memory planning and checkpoint recovery. The named failures matched the earlier run. These results do not establish general cache correctness for arbitrary traffic or changed prompts. This is a Nano review on the shared source tree. Qwen4 and Muse were not retimed on this revision.

### Tested binaries

Both candidate precisions use the same executable and Metal libraries. The [previous unified build](unified-m1.md) supplies the fresh control. Hashes refer to the tested build products.

| File | Candidate SHA-256 |
|---|---|
| `splash` | `b70a33eae0a9f12ead23e5f4e9a30fc4afc0c13a1dcf8226390dee3e82532a51` |
| `splash.metallib` | `7cb52853ed7388b84bbd970b1d958135cf6df97364ef48f8dbd73f3c53e645e7` |
| `host-step.metallib` | `9f94af73a1a7ab440d381268281989cb80698b3921ebec95772e2b889fc54ffb` |
