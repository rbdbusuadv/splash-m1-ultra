# Qwen4 and Muse reply speed at 128K

On 26 December 2026 we compared the previous and updated Splash builds on an Apple M1 Ultra with 48 GPU cores and 64 GB of unified memory. Both models generated the same answer bytes as their respective controls. After the first token, Qwen4 took **79 ms less** to finish its reply and Muse took **105 ms less**.

[Four uncached requests (CSV)](reply-128k.csv) · [Qwen4 source changes](https://github.com/rbdbusuadv/splash-m1-ultra/compare/e63db21ec5e4edadedb10501ebc85cd01b5e2df2...65075af5a1ba323953435fe8f1224c32b52c298b) · [Muse source changes](https://github.com/rbdbusuadv/splash-m1-ultra/compare/59ff8c532e16a3d960ed8d61c91ab7eb3fadeca4...2582ed1329dcb13d4380db60a7b57d73c1e16f2b)

## Measured results

| Model and source | Prefill (s) | Input tok/s | First token to finish (s) | Output tok/s | Server wall time (s) | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|
| Qwen4 before [`e63db21e`](https://github.com/rbdbusuadv/splash-m1-ultra/tree/e63db21ec5e4edadedb10501ebc85cd01b5e2df2) | 92.291 | 1,420.20 | 1.014 | 125.26 | 93.305 | 27.63 |
| Qwen4 after [`65075af5`](https://github.com/rbdbusuadv/splash-m1-ultra/tree/65075af5a1ba323953435fe8f1224c32b52c298b) | 92.349 | 1,419.31 | 0.934 | **135.90** | 93.284 | 27.63 |
| Muse before [`59ff8c53`](https://github.com/rbdbusuadv/splash-m1-ultra/tree/59ff8c532e16a3d960ed8d61c91ab7eb3fadeca4) | 604.844 | 216.70 | 2.521 | 50.38 | 607.365 | 20.54 |
| Muse after [`2582ed13`](https://github.com/rbdbusuadv/splash-m1-ultra/tree/2582ed1329dcb13d4380db60a7b57d73c1e16f2b) | 605.306 | 216.54 | 2.416 | **52.57** | 607.722 | 20.54 |

Generation throughput rose **8.50% for Qwen4** and **4.36% for Muse**. Splash counts the 127 intervals after the first output token. We divide 127 by the time from that token to completion. Percentages use unrounded rates.

Each build ran the station prompt once. The control ran first for each model. These observations do not establish repeatability. Prefill dominated total time and varied by less than 0.1% in each pair. The whole request finished 22 ms sooner for Qwen4 and 357 ms later for Muse. Server wall time includes queueing and excludes model loading and network transfer. Peak memory is the engine high-water mark for that server process.

## What changed

- **Both builds** group eight target layers per Metal command buffer during decoding. This reduces breaks between GPU submissions while preserving the per-layer prefill schedule. Both Qwen4 builds already include [AF8G64 preparation and the two-row GDN scan](qwen4-prefill-128k.md).
- **Muse** also uses eight-row Q4_K kernels for plain, fused and gate/up projections. The implementation adapts [Timmy Villaluz’s upstream work](https://github.com/paperniuk/splash/commit/9369522133af983265d0d1d866bbd045efb9c701) while keeping the original operand conversion, two rounding steps, K splits and summation order. Short views retain all eight storage rows. At startup, Muse prepares the direct Q4_K kernel for shorter full tiles as well as the prepared-weight path. The updated server created no pipelines while serving. The comparison measures these changes together.

## Output checks

| Model | Identical UTF-8 bytes | Draft tokens accepted / proposed | Decode cycles |
|---|---:|---:|---:|
| Qwen4-35B-A3B Unbound oQ45 | 514 | 101 / 187 | 27 |
| Muse Glimmer 1.5 30B Uncensored Q4_K_S v6 | 550 | 104 / 163 | 24 |

Both builds in each pair recorded the same draft counts and cycles. The [CSV](reply-128k.csv) includes each completion’s SHA-256. Use the Q4_K_S v6 reference for this Muse comparison. The [earlier Q4_K comparison](replay-128k-results.md) used different weights.

## Reproduce the request

Use the source revisions in the table above and build each in its own checkout with `make -j4 all`. Keep each engine with its matching Metal libraries. Start a separate isolated server per revision with the same model files within each pair. Use original weights, BF16 activations, FP32 recurrent state, one request lane, eight draft rows and full GPU share. Give each process its own empty persistent cache directory.

Use these options for each server, running one build at a time.

```sh
--max-context 524288 --max-concurrent-requests 1 --verify-rows all \
--max-cache-disk 32G --persistent-cache --cache-dir "$TEST_CACHE" --idle-release off
```

- **Qwen4** uses [Unbound oQ45 and DFlash2](qwen4-prefill-128k.md), resident experts, `--kv-format nvfp4 --cached-states exact` and `SPLASH_QWEN4_REPLAY_COLD_CHUNK=1`.
- **Muse** uses Uncensored Q4_K_S v6, `--weights original --kv-format bf16 --disable-ane`, `SPLASH_MUSE_ACCELERATE=1` and `SPLASH_MUSE_DRAFT_ROWS=8`.

The measurements used a warm server and an uncached prompt. Each server had completed nine other requests before the station request. A fresh salt forced a cache miss. Running the request first can change timing and peak memory. To measure variability, repeat with the build order reversed.

Run this example from the root of the `m1-ultra` checkout. Set `ORIGIN` to the isolated server’s numeric loopback HTTP origin with its port, `MODEL` to its served model name and `FAMILY` to `qwen4` or `muse`. The client reads `SPLASH_BENCH_KEY` if authentication is enabled. The generators verify the exact input IDs offline. Their standalone `--run` modes check earlier server profiles.

```sh
PYTHONPATH=dev/benchmarks python3 - <<'PY'
import hashlib, os, secrets
import muse_station, qwen4_128k
from station_client import call, require

family = os.environ["FAMILY"]
generator = {"qwen4": qwen4_128k, "muse": muse_station}[family]
target = {
    "qwen4": "d90aae1f85ba8c11d80133961837460b721915a02f19bf447aab0b22f24c5862",
    "muse": "f5d5b72d1dd4dcf46a4ba33a15489392e5f328fdf4225ed842ea58bef03a5ed9",
}[family]
origin = os.environ["ORIGIN"]
status = call(origin, "/status")
require(status["identity"]["kv"]["target_model_sha256"] == target, "Unexpected model")
require(status["maximum_context_tokens"] == 524288 and status["verify_rows"] == "all",
        "Check context and verification settings")
require(status["kv"]["format"] == {"qwen4": "nvfp4", "muse": "bf16"}[family],
        "Unexpected KV format")
require(status["draft_context"]["block_rows"] == 8 and
        status["memory_plan"]["budget"]["maximum_batch_width"] == 1,
        "Expected eight draft rows and one request lane")
_, ids, _ = generator.prompt()
require(len(ids) == 131072, "Unexpected prompt length")
reply = call(origin, "/v1/completions", dict(
    model=os.environ["MODEL"], prompt=ids, temperature=0, max_tokens=128,
    ignore_eos=True, cache_salt=secrets.token_hex(16)))
t = reply["timings"]
require(t["cache_n"] == 0 and t["prompt_n"] == 131072, "Expected uncached input")
require(t["predicted_n"] == 128 and reply["choices"][0]["finish_reason"] == "length",
        "Expected a full reply")
print(t["prompt_per_second"], t["predicted_per_second"])
digest = hashlib.sha256(reply["choices"][0]["text"].encode("utf-8")).hexdigest()
print(digest)
require(digest == {
    "qwen4": "5a00d1163e4b7ba260d89edf33eb4bc29aa655e0b8f0417178d4405a4815bac1",
    "muse": "839940d63c1c29d7d21623362aab380b01ebc2afdc021ae9d4b6d28ea8de56b7",
}[family], "Answer differs from the recorded reference")
PY
```
