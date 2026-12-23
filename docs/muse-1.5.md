# Muse Glimmer 1.5 on the M1 Ultra

The 48-core Apple M1 Ultra with 64 GiB of unified memory processed a 131,072-token prompt in **602.47 seconds** with the v6 Splash build. The full request took **604.79 seconds**. At 16K the same build reached a median of **290.29 prefill tokens/s** across six requests. The 128K result is a single observation.

## What the measurements show

| Input | Starting configuration | Compared with | Prefill gain | Wall time saved |
|---|---|---|---:|---:|
| 8K | Splash PR #186 | First tuning | 4.81% | 1.72 s |
| 16K | First tuning at 16K | v6 pooled | 28.74% | 16.23 s |
| 16K | v5 pooled | v6 pooled | 0.75% | 0.42 s |
| 128K | Original llama.cpp | Splash v6 | 62.64% | 383.38 s |

Each percentage compares prefill rates at the same input length. At 128K, the two engines used different KV and speculation settings. There was no 128K v5 measurement to isolate the effect of the v6 change. No 256K Muse result is available.

## Method

- The model was Muse Glimmer 1.5 30B INT4 Q4_K GGUF at revision `916bf4e6737f6e99751310a7d4c569f21da516aa`. Speculative runs used its matching Q4_K DFlash draft.
- Splash used original weights, BF16 KV and activations, full verification of an eight-row draft, one request, no disk caching and ANE disabled. Input sizes were 8,192, 16,384 and 131,072 tokens. Each allocation left another 1,024 tokens available.
- The llama.cpp reference used Metal, Flash Attention, F16 KV and one slot. The original sweep kept the same 132,096-token capacity across lengths. Only 8K included DFlash trials. The matched 8K DFlash run used the same capacity as Splash.
- Every request processed an uncached synthetic prompt, with no reported truncation. Each requested 128 greedy output tokens with EOS ignored. Generation timing covers the 127 intervals following the first token. Wall time excludes model load, tokenisation and warm-up.
- The tokenised station reports share a prefix. The final 24 tokens ask for a Python program. The inputs fit 371, 743 and 5,741 complete reports respectively, then part of one more. Qwen4 fits 4,324 complete reports at 128K because it tokenises numbers differently.

The 38 distinct Splash requests, including four side experiments, each accepted 106 of 154 proposals. Complete Splash outputs matched within each length. Only short output excerpts survive for the original llama.cpp runs, so full cross-engine equivalence remains unverified. A 128-token code completion measures throughput. It cannot establish retrieval accuracy or program correctness.

## Timings

Each metric is a median across the indicated number of requests. TTFT measures server time to first token. The peak covers engine memory. CPU allocations outside the engine can increase system memory use.

### 8K

| Configuration | Capacity | n | Prefill tok/s | Prefill s | Decode tok/s | Decode s | Wall s | Server TTFT s | Engine peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| llama.cpp saved | 132,096 | 1 | 178.14 | 45.987 | 19.91 | 6.378 | 52.370 | — | — |
| llama.cpp DFlash saved | 132,096 | 1 | 176.27 | 46.473 | 42.74 | 2.971 | 49.448 | — | — |
| llama.cpp DFlash matched | 9,216 | 1 | 176.11 | 46.516 | 44.42 | 2.859 | 49.378 | — | — |
| PR #186 stock | 9,216 | 3 | 220.02 | 37.234 | 71.41 | 1.779 | 39.074 | 37.2339 | 17.830 |
| 8K tuned | 9,216 | 3 | 230.61 | 35.524 | 71.44 | 1.778 | 37.354 | 35.5240 | 17.830 |

### 16K

| Configuration | Capacity | n | Prefill tok/s | Prefill s | Decode tok/s | Decode s | Wall s | Server TTFT s | Engine peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| llama.cpp saved | 132,096 | 1 | 175.56 | 93.325 | 19.53 | 6.502 | 99.840 | — | — |
| 8K tuned at 16K | 17,408 | 3 | 225.48 | 72.661 | 70.19 | 1.809 | 74.495 | 72.6616 | 18.090 |
| v1 | 17,408 | 3 | 247.90 | 66.090 | 70.40 | 1.804 | 67.917 | 66.0902 | 18.385 |
| v2 | 17,408 | 3 | 261.27 | 62.709 | 70.34 | 1.806 | 64.537 | 62.7094 | 18.487 |
| v3 | 17,408 | 3 | 266.12 | 61.566 | 70.39 | 1.804 | 63.392 | 61.5664 | 18.487 |
| v4 | 17,408 | 3 | 285.79 | 57.329 | 70.52 | 1.801 | 59.152 | 57.3294 | 18.672 |
| v5 initial | 17,408 | 3 | 287.84 | 56.920 | 70.39 | 1.804 | 58.748 | 56.9204 | 18.728 |
| v6 initial | 17,408 | 3 | 284.09 | 57.673 | 70.32 | 1.806 | 59.508 | 57.6728 | 18.728 |
| v5 repeat | 17,408 | 3 | 288.40 | 56.810 | 70.43 | 1.803 | 58.637 | 56.8111 | 18.728 |
| v6 repeat | 17,408 | 3 | 291.58 | 56.190 | 70.36 | 1.805 | 58.018 | 56.1908 | 18.728 |
| v5 pooled | 17,408 | 6 | 288.12 | 56.865 | 70.39 | 1.804 | 58.692 | 56.8657 | 18.728 |
| v6 pooled | 17,408 | 6 | 290.29 | 56.439 | 70.34 | 1.805 | 58.268 | 56.4397 | 18.728 |

The initial and repeat sessions moved in opposite directions. The first v6 request coincided with memory pressure and took 72.97 seconds to prefill. The six-run median retains it. The repeat ran three v5 requests followed by three v6 requests. Treat the small pooled difference cautiously.

### 128K

| Configuration | Capacity | n | Prefill tok/s | Prefill s | Decode tok/s | Decode s | Wall s | Server TTFT s | Engine peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| llama.cpp saved | 132,096 | 1 | 133.77 | 979.853 | 15.39 | 8.252 | 988.175 | — | — |
| v6 | 132,096 | 1 | 217.56 | 602.467 | 55.86 | 2.273 | 604.791 | 602.4670 | 19.396 |

The first 16K segment ran at 287.08 tokens/s and the final segment at 174.82 tokens/s by model timer. These are intervals within a single request. Samples showed normal memory pressure, nominal thermals, no swap growth and no spilled KV reads. Whole-device GPU utilisation averaged 97.44%. That counter cannot show per-core occupancy.

## Reproduce a Splash run

From the default branch, use Python 3.10 or newer. No weights or server are needed to check the synthetic inputs. The JSON token arrays exactly match the original Splash inputs. The readable text was reconstructed from the generator. The benchmark sends the IDs directly to avoid re-tokenising the join before the instruction.

```sh
python3 dev/benchmarks/muse_station.py
python3 dev/benchmarks/muse_station.py --size 128 --text > muse-128k.txt
python3 dev/benchmarks/muse_station.py --size 128 --ids > muse-128k.json
python3 -m unittest dev.tests.tools.test_muse_station
```

### Historical source

The `benchmarks/muse-1.5` branch preserves the measured engine sources. The v1–v6 labels describe tuning rounds based on [Paperniuk PR #186](https://github.com/paperniuk/splash/pull/186). All seven reconstructed production source identities matched their archived measurements. The 8K tuning served as the 16K starting point. The same v6 binary ran at 16K and 128K.

| Revision | Commit | Prefill change |
|---|---|---|
| PR #186 | `b99d4f42` | Original Apple7 implementation |
| First tuning | `7e3bd523` | Q4_K projection tile packing |
| v1 | `276e45a6` | Reuse unpacked weights across tiles and simplify BF16 masking |
| v2 | `9ade2e6d` | Widen BF16 projection inputs once per chunk |
| v3 | `1133dd9b` | Skip unused final-layer outputs while retaining KV writes |
| v4 | `be4deee1` | Split feed-forward projection columns across Metal and Accelerate |
| v5 | `10595065` | Include queries in the CPU split and adjust down projections |
| v6 | `b05cae84` | Reduce Metal threadgroup size for BF16 attention |

For example, build v6 in a separate worktree and keep the benchmark client on the default branch.

```sh
git fetch origin benchmarks/muse-1.5
git worktree add --detach ../muse-v6 b05cae84
make -C ../muse-v6 -j4 all
```

Serve the selected engine with its own Metal libraries and the matching model and draft. Use the 1.8.2-m1 Python runtime, set `SPLASH_MUSE_DRAFT_ROWS=8` and enable `SPLASH_MUSE_ACCELERATE=1` for v4 through v6 only. The earlier measurements used GPU-only prefill. Use the capacity in the tables above and set `--weights original --kv-format bf16 --verify-rows all --max-concurrent-requests 1 --max-cache-disk 0 --idle-release off --disable-ane`.

Set `BENCH_URL` to the isolated test instance's HTTP origin with a numeric loopback address and explicit port. Set `BENCH_MODEL` to its served model name. The client accepts an optional credential through `SPLASH_BENCH_KEY`. Keep any credential out of the checkout.

```sh
python3 dev/benchmarks/muse_station.py --size 128 --run "$BENCH_URL" --model "$BENCH_MODEL"
```

Choose `8`, `16` or `128` to match the server allocation. Each invocation sends one request with a fresh salt and rejects cache reuse. Check the host for other GPU work and record memory pressure, thermals and swap separately. The historical measurements used three requests per session at the shorter sizes. If comparing new changes, repeat across fresh starts in both orders.

## Individual observations

Run numbers indicate order within each group. The v1 packing pilot and the v5 experiment with fewer CPU columns are separate trials, excluded from the main medians. The saved llama.cpp reference uses the original capacity. The matched DFlash reference uses the 8K Splash capacity.

| Input | Configuration | Run | Prefill tok/s | Prefill s | Decode tok/s | Decode s | Wall s | TTFT s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 8K | llama.cpp saved | 1 | 178.136757 | 45.987140 | 19.912220 | 6.377993 | 52.369669 | — |
| 8K | llama.cpp DFlash saved | 1 | 176.274312 | 46.473022 | 42.741817 | 2.971329 | 49.447751 | — |
| 8K | llama.cpp DFlash matched | 1 | 176.112456 | 46.515733 | 44.416155 | 2.859320 | 49.378479 | — |
| 8K | PR #186 stock | 1 | 219.923106 | 37.249383 | 71.444484 | 1.777604 | 39.086902 | 37.2503 |
| 8K | PR #186 stock | 2 | 220.016495 | 37.233572 | 71.382402 | 1.779150 | 39.073544 | 37.2339 |
| 8K | PR #186 stock | 3 | 220.046452 | 37.228503 | 71.407446 | 1.778526 | 39.067013 | 37.2288 |
| 8K | 8K tuned | 1 | 230.691531 | 35.510623 | 71.462333 | 1.777160 | 37.348147 | 35.5116 |
| 8K | 8K tuned | 2 | 230.606616 | 35.523699 | 71.379152 | 1.779231 | 37.360561 | 35.5240 |
| 8K | 8K tuned | 3 | 230.604311 | 35.524054 | 71.444162 | 1.777612 | 37.353607 | 35.5244 |
| 16K | llama.cpp saved | 1 | 175.557988 | 93.325289 | 19.531505 | 6.502315 | 99.839996 | — |
| 16K | 8K tuned at 16K | 1 | 225.513586 | 72.651942 | 70.186026 | 1.809477 | 74.483944 | 72.6526 |
| 16K | 8K tuned at 16K | 2 | 225.458094 | 72.669824 | 70.332718 | 1.805703 | 74.498201 | 72.6701 |
| 16K | 8K tuned at 16K | 3 | 225.484363 | 72.661358 | 70.096850 | 1.811779 | 74.495066 | 72.6616 |
| 16K | v1 | 1 | 247.862684 | 66.101116 | 70.341912 | 1.805467 | 67.929323 | 66.1018 |
| 16K | v1 | 2 | 247.904662 | 66.089923 | 70.395679 | 1.804088 | 67.916569 | 66.0902 |
| 16K | v1 | 3 | 247.914340 | 66.087343 | 70.444996 | 1.802825 | 67.912115 | 66.0876 |
| 16K | v2 | 1 | 261.241326 | 62.715958 | 70.338249 | 1.805561 | 64.544181 | 62.7166 |
| 16K | v2 | 2 | 261.289258 | 62.704453 | 70.335211 | 1.805639 | 64.532454 | 62.7047 |
| 16K | v2 | 3 | 261.269320 | 62.709238 | 70.372899 | 1.804672 | 64.536698 | 62.7094 |
| 16K | v3 | 1 | 266.104867 | 61.569712 | 70.361475 | 1.804965 | 63.397352 | 61.5704 |
| 16K | v3 | 2 | 266.125091 | 61.565033 | 70.390841 | 1.804212 | 63.392265 | 61.5652 |
| 16K | v3 | 3 | 266.120167 | 61.566172 | 70.448318 | 1.802740 | 63.390847 | 61.5664 |
| 16K | v4 | 1 | 285.790548 | 57.328698 | 70.541722 | 1.800353 | 59.151813 | 57.3294 |
| 16K | v4 | 2 | 286.867840 | 57.113408 | 70.385925 | 1.804338 | 58.940444 | 57.1137 |
| 16K | v4 | 3 | 285.612724 | 57.364391 | 70.515127 | 1.801032 | 59.187310 | 57.3646 |
| 16K | v5 initial | 1 | 289.097116 | 56.672997 | 70.390178 | 1.804229 | 58.500454 | 56.6737 |
| 16K | v5 initial | 2 | 287.841762 | 56.920163 | 70.388110 | 1.804282 | 58.747531 | 56.9204 |
| 16K | v5 initial | 3 | 287.540532 | 56.979793 | 70.358513 | 1.805041 | 58.806529 | 56.9800 |
| 16K | v6 initial | 1 | 224.527201 | 72.971114 | 70.363541 | 1.804912 | 74.804241 | 72.9721 |
| 16K | v6 initial | 2 | 284.086491 | 57.672577 | 70.323800 | 1.805932 | 59.508043 | 57.6728 |
| 16K | v6 initial | 3 | 290.442341 | 56.410508 | 70.293711 | 1.806705 | 58.240014 | 56.4107 |
| 16K | v5 repeat | 1 | 288.398214 | 56.810338 | 70.396850 | 1.804058 | 58.636965 | 56.8111 |
| 16K | v5 repeat | 2 | 288.765392 | 56.738101 | 70.433549 | 1.803118 | 58.567444 | 56.7383 |
| 16K | v5 repeat | 3 | 287.247144 | 57.037991 | 70.464617 | 1.802323 | 58.862299 | 57.0383 |
| 16K | v6 repeat | 1 | 291.581271 | 56.190166 | 70.358201 | 1.805049 | 58.017561 | 56.1908 |
| 16K | v6 repeat | 2 | 290.144391 | 56.468436 | 70.360033 | 1.805002 | 58.295763 | 56.4687 |
| 16K | v6 repeat | 3 | 291.659783 | 56.175040 | 70.285892 | 1.806906 | 58.003919 | 56.1752 |
| 16K | v1 packing pilot | 1 | 246.870739 | 66.366715 | 70.102692 | 1.811628 | 68.200927 | 66.3674 |
| 16K | v5 down-share trial | 1 | 288.091999 | 56.870722 | 70.420427 | 1.803454 | 58.696759 | 56.8714 |
| 16K | v5 down-share trial | 2 | 287.075285 | 57.072137 | 70.351653 | 1.805217 | 58.900537 | 57.0724 |
| 16K | v5 down-share trial | 3 | 287.648555 | 56.958395 | 70.340003 | 1.805516 | 58.785900 | 56.9586 |
| 128K | llama.cpp saved | 1 | 133.766983 | 979.853153 | 15.390872 | 8.251644 | 988.175128 | — |
| 128K | v6 | 1 | 217.558946 | 602.466608 | 55.862875 | 2.273424 | 604.791315 | 602.4670 |
