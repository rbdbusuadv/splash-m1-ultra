# Qwen4 performance on the M1 Ultra

## 128K comparison

Both packages ran Qwen4-35B-A3B Unbound oQ45 with the Qwen4 DFlash2 draft on a 48-core M1 Ultra with 64 GiB of unified memory. The baseline was Paperniuk Splash 1.8.2-m1. The tuned build starts at [PR #186](https://github.com/paperniuk/splash/pull/186) and includes the M1 Ultra changes in this branch.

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
