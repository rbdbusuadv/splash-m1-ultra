# Muse Glimmer 1.5 at 128K on the M1 Ultra

Splash v6 processed **131,072 uncached input tokens in 602.47 seconds** on a 48-core Apple M1 Ultra with 64 GiB of unified memory. Generating 128 tokens brought the request to **604.79 seconds**. The original llama.cpp run took **988.18 seconds**.

## 128K measurements

| Metric | llama.cpp Metal | Splash v6 |
|---|---:|---:|
| Input tokens | 131,072 | 131,072 |
| Generated tokens | 128 | 128 |
| Prefill, tokens/s | 133.77 | 217.56 |
| Prefill time | 979.853 s | 602.467 s |
| Generation, tokens/s | 15.39 | 55.86 |
| Generation time | 8.252 s | 2.273 s |
| Wall time | 988.175 s | 604.791 s |
| Peak engine memory | Unrecorded | 19.40 GiB |

**One run per engine.** Prefill throughput was 62.64% higher on Splash and total wall time fell by 383.38 seconds. The two engines used different KV precision and speculation settings. No earlier Splash build was measured on this input, so these figures cannot isolate the effect of the v6 changes.

## Conditions and limits

- Both engines ran the Muse Glimmer 1.5 30B INT4 Q4_K GGUF target, revision `916bf4e6737f6e99751310a7d4c569f21da516aa`. Each allowed 132,096 tokens, leaving 1,024 beyond the input.
- Splash used BF16 KV and activations, original weights, the matching Q4_K DFlash draft with full verification of eight rows, one request lane, no disk cache and ANE disabled. CPU projection work used Accelerate. The engine accepted 106 of 154 proposals over 22 cycles.
- The llama.cpp reference used Metal, Flash Attention, F16 KV and one slot with DFlash disabled. The generation difference includes the effect of speculative decoding.
- Both requests used temperature zero and ignored EOS. Neither reported cache reuse or truncation. Generation timing covers 127 intervals following the first token. Wall time excludes tokenisation, model load and warm-up.
- Splash reported normal memory pressure, nominal thermals, no swap growth and no spilled KV reads. Whole-device GPU utilisation averaged 97.44%. This counter cannot measure per-core occupancy.

The synthetic input contains 5,741 complete station reports, the start of the next report and a 24-token Python coding instruction. The archived Splash token array is reproducible. Only a short answer excerpt survives from the llama.cpp run, so full output equivalence remains unverified. The test measures throughput and does not assess long-context retrieval or coding accuracy.

## Reproduce the 128K run

Run the [generator](../dev/benchmarks/muse_station.py) from the default branch with Python 3.10 or newer. It works offline. The token array is authoritative because the original benchmark tokenised the report body and instruction separately.

```sh
python3 dev/benchmarks/muse_station.py --size 128
python3 dev/benchmarks/muse_station.py --size 128 --text > muse-128k.txt
python3 dev/benchmarks/muse_station.py --size 128 --ids > muse-128k.json
python3 -m unittest dev.tests.tools.test_muse_station
```

The SHA-256 of the JSON array is `afadb4fa632b277068956e85e50dd5c46be7e6d4ac454ad9fd80d3968a4deb2e`.

The `benchmarks/muse-1.5` branch preserves the v6 source based on [Paperniuk PR #186](https://github.com/paperniuk/splash/pull/186). Commit `b05cae84` matches the production source identity recorded for this run. Build it in a separate worktree and keep the client on the default branch.

```sh
git fetch origin benchmarks/muse-1.5
git worktree add --detach ../muse-v6 b05cae84
make -C ../muse-v6 -j4 all
```

Serve the v6 engine with its own Metal libraries, the 1.8.2-m1 Python runtime and the matching target and draft. Set `SPLASH_MUSE_DRAFT_ROWS=8` and `SPLASH_MUSE_ACCELERATE=1`. Use `--max-context 132096 --weights original --kv-format bf16 --verify-rows all --max-concurrent-requests 1 --max-cache-disk 0 --idle-release off --disable-ane`.

Set `BENCH_URL` to the isolated test instance’s HTTP origin with a numeric loopback address and explicit port. Set `BENCH_MODEL` to its served model name. The client accepts an optional credential through `SPLASH_BENCH_KEY`. Keep credentials out of the checkout.

```sh
python3 dev/benchmarks/muse_station.py --size 128 --run "$BENCH_URL" --model "$BENCH_MODEL"
```

Each invocation sends one request with a fresh salt and rejects cache reuse. Monitor competing GPU activity, memory pressure, thermals and swap separately. Compare new builds across fresh starts in both orders.
