# Mistral 5 Nano Unbound at 128K on the M1 Ultra

This page preserves the first cold benchmark and its input generator. The [later Q8_0 and 2,048-row results](nano-prefill-128k.md) reached **917.85 input tokens/s** on the same prompt and include RAM replay checks.

In the original run, Splash processed **131,072 uncached input tokens at 763.81 tokens/s** and generated **128 tokens at 45.28 tokens/s**. The request took **174.48 seconds** on an Apple M1 Ultra with 48 GPU cores and 64 GiB of unified memory.

## 128K measurements

| Metric | Splash M1 Nano |
|---|---:|
| Input tokens | 131,072 |
| Cached input tokens | 0 |
| Generated tokens | 128 |
| Prefill, tokens/s | 763.81 |
| Prefill time | 171.602 s |
| Time to first token | 171.605 s |
| Generation, tokens/s | 45.28 |
| Generation time | 2.805 s |
| Wall time | 174.483 s |
| Peak engine memory | 50.47 GiB |

**One cold run.** Nano decoded directly without a speculative draft. The generation rate covers the 127 intervals after the first token. Time to first token includes server queueing. Wall time includes client and transport overhead and excludes tokenisation, model loading and warm-up. This is a throughput baseline. It does not establish a speedup or measure answer quality.

The engine processed the entire prompt and stopped at the requested output length. It reported one failure to save replay state for a future turn (`replay_state_publication_failures`). This request reused zero tokens. The original benchmark did not test cached follow-ups.

## Conditions and limits

- The model was Mistral 5 Nano 95B-A7B Unbound, two-shard MXFP4_MOE GGUF, from `nokeepai/Mistral-5-Nano-95B-A7B-Unbound-GGUF` at revision `b41572653d8f24d80f784654b3eb7c1d63f13447`.
- The Tekken v15 tokeniser came from `nokeepai/Mistral-5-Nano-95B-A7B-Unbound` at revision `920aa506d787b770c6d009807108a75e3861f3f4`. We tokenised the report body and the 24-token Python instruction separately without special tokens.
- The measured build added the [PR #181 Nano port](https://github.com/paperniuk/splash/pull/181), multi-shard loading and Unbound support to the tuned Splash 1.8.2-m1 engine based on [PR #186](https://github.com/paperniuk/splash/pull/186). It streamed Q8_0 input embedding rows and kept the output projection resident.
- The server allowed one request at a time and used full GPU share with the Neural Engine and disk cache disabled. Memory pressure was normal and thermals were nominal before and after the run. There were no Metal or capacity failures. Swap usage stayed flat with 0.55 MiB read and no swap writes.
- Whole-device GPU utilisation averaged 99.03% across samples after the first second. This counter cannot measure per-core occupancy.

## Reproduce the 128K run

The [offline generator](../dev/benchmarks/nano_station.py) requires Python 3.10 or newer. Its text matches the [Muse 128K input](muse-1.5.md) byte for byte, including 5,741 complete station reports and the start of the next report. The token IDs are specific to Nano. Use the JSON array for timing.

```sh
python3 dev/benchmarks/nano_station.py
python3 dev/benchmarks/nano_station.py --text > nano-128k.txt
python3 dev/benchmarks/nano_station.py --ids > nano-128k.json
python3 -m unittest dev.tests.tools.test_nano_station
```

The SHA-256 of the JSON array is `202cadf77ef42726a0e773a46f49423d7c6bc6a88edbb73dac8ec4cef7f6c431`.

The original run used a dedicated Nano build. This checkout includes Nano alongside Qwen4 and Muse. The [published settings](../README.md#settings-for-the-published-128k-runs) use 2,048 rows. Leave `SPLASH_NANO_PREFILL_ROWS` unset for the original 512-row size. Use a fresh, isolated instance with the model and settings above, `SPLASH_NANO_STREAM_EMBEDDINGS=1`, a server limit of `262144` tokens and the weights loaded. The timed input stays at 131,072 tokens.

Set `BENCH_URL` to the server's HTTP origin with a numeric loopback address and explicit port. Set `BENCH_MODEL` to its served model name. Supply an optional credential through `SPLASH_BENCH_KEY`.

```sh
python3 dev/benchmarks/nano_station.py --run "$BENCH_URL" --model "$BENCH_MODEL"
```

The client sends a three-token warm-up, waits three seconds, then times one request with a fresh cache salt, temperature zero and EOS ignored. It checks token counts, cache reuse, competing requests and direct decoding. It reports replay-state failures separately. Monitor GPU activity and swap independently.
