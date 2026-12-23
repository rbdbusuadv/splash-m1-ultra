# Qwen4 at 128K on the M1 Ultra

## 128K comparison

Both packages ran Qwen4-35B-A3B Unbound oQ45 with the Qwen4 DFlash2 draft on a 48-core M1 Ultra with 64 GiB of unified memory. The baseline was Paperniuk Splash 1.8.2-m1. The tuned build starts at [PR #186](https://github.com/paperniuk/splash/pull/186) with the M1 Ultra changes in commit `f2f945ed`. Each trial used **131,072 uncached input tokens and 128 greedy output tokens**. The 524,288-token limit was the server capacity.

| Run order | Package | Prefill tokens/s | Generated tokens/s | First token | Total | Accepted / proposed | Cycles |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | Baseline | 1,198.63 | 110.77 | 109.352 s | 110.557 s | 100 / 189 | 28 |
| 2 | Tuned | 1,318.20 | 134.71 | 99.434 s | 100.433 s | 101 / 187 | 27 |
| 3 | Tuned | 1,317.98 | 131.38 | 99.450 s | 100.475 s | 101 / 187 | 27 |
| 4 | Baseline | 1,196.56 | 116.63 | 109.542 s | 110.688 s | 100 / 189 | 28 |

## How to compare changes

1. Use the same model revision, DFlash2 weights, original weight format, NVFP4 KV, BF16 activations, FP32 recurrent state, automatic verification, one request at a time and a 524,288-token context limit.
2. Prepare a fixed sequence of 131,072 token IDs. This comparison used a synthetic series of numbered station reports ending in a request for a Python program. Reuse the exact IDs for both arms of a new comparison.
3. Restart between trials. Exclude initialisation from request timing. For the first completion, request 128 greedy tokens with a fresh salt, disk KV caching disabled and no reused or truncated prompt tokens. Splash accounts for the first output token during prefill and times the remaining 127 for generation.
4. Alternate order, exclude simultaneous GPU work and check memory pressure, swap and thermals. Compare output, first-token time, total time, peak engine memory, verification cycles and acceptance. Test a follow-up with a shared prefix separately.
5. Report individual results and medians. Recheck output equivalence when changing precision or positional encoding. A speed difference on a single prompt does not establish a general improvement.

These measurements compare complete versions. They cannot separate changes inherited from the source fork from individual local optimisations. No speed claim here applies to other Apple GPU families.

## Reproduce the 128K input

The [standalone generator and runner](../dev/benchmarks/qwen4_128k.py) needs Python 3.10 or newer. Its default mode runs offline without a model, server or third-party dependencies. Run these commands from the checkout root.

```sh
python3 dev/benchmarks/qwen4_128k.py
python3 dev/benchmarks/qwen4_128k.py --text > station-128k.txt
python3 dev/benchmarks/qwen4_128k.py --ids > station-128k.json
python3 -m unittest dev.tests.tools.test_qwen4_128k
```

The input contains 4,324 complete synthetic station reports and part of report 4,324. The first report is numbered zero. A 26-token instruction asks for a Python program with tests and comments. The original benchmark tokenised the reports and instruction separately, without a chat template. The JSON array is authoritative. Its SHA-256 is `58655876df2decfe1de7bbc04684114dc97fa9adf3bc77345ecc2d37a59a7fce`.

### Measure a request

Start a fresh, isolated Splash instance with the settings above, original weights, INT8 cached states, full GPU share and disk caching disabled. Set `BENCH_URL` to its HTTP origin with a numeric loopback address and explicit port. Set `BENCH_MODEL` to the name it serves. The runner reads an optional credential from `SPLASH_BENCH_KEY`. Keep credentials out of the repository.

```sh
python3 dev/benchmarks/qwen4_128k.py --run "$BENCH_URL" --model "$BENCH_MODEL" --follow-up
```

The runner checks the server settings, sends the pinned IDs to the completions endpoint with a fresh cache salt and rejects reuse on the first request. It prints JSON measurements, including an output checksum. The optional follow-up appends a 12-token instruction asking for totals per station and shares only that trial's salt. Read its timing separately.

The runner leaves process management and monitoring to the operator. Check competing GPU work and swap separately, restart only the isolated instance between trials and reverse the build order. The prompt is reproducible. Automatic verification choices, output and timing can vary. Generating 128 tokens measures the beginning of a coding response and cannot establish long-context reasoning accuracy.
