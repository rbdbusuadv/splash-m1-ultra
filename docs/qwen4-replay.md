# Qwen4 replay consistency at 128K

[Issue #1](https://github.com/rbdbusuadv/splash-m1-ultra/issues/1) tracks differences between cold generation and regeneration of an identical prompt. These measurements use the [patched unified build](https://github.com/rbdbusuadv/splash-m1-ultra/commit/96e9696812ba29c14cfdcbb58b9a0c16e1dbd636) on an Apple M1 Ultra with 48 GPU cores and 64 GiB of unified memory.

**The same answer appeared in all 22 requests.** Two independent cold runs and 20 replays matched byte for byte, including two confirmed SSD restores and four weight reloads. Every replay reused 131,040 tokens and processed the remaining 32. The new answer matches the unmodified engine's exact-state replay and differs from the archived cold answer. This test measures consistency. It cannot tell which answer is more accurate.

## Why the answers changed

Automatic DFlash2 verification produced three different answers in eight replays of the same INT8 cache. Variation also occurred on RAM hits alone. Verifying every draft row gave one answer on those eight replays. With fixed verification, both INT8 and exact recurrent states still yielded a first byte different from cold generation.

A cold request can process the final tokens in a larger batch than a restored request. A restored draft also starts from a compressed window. The patch ends a prefill batch at the [existing replay boundary](https://github.com/rbdbusuadv/splash-m1-ultra/blob/bf220c749bb9bc7be62e580776f4ef4a470a7853/docs/models.md#L1102-L1119), rebuilds the draft from its saved window when capture succeeds and processes the suffix separately. It generates a fresh completion every time. We tested the two changes together.

## Measurements

Each request used the [standard prompt](../dev/benchmarks/qwen4_128k.py) with 131,072 input tokens and 128 greedy output tokens. Wall time excludes server startup and warm-up. The cold controls each ran once.

| Cold configuration | Prefill tokens/s | Generation tokens/s | Wall time |
|---|---:|---:|---:|
| Automatic verification, INT8 | 1,317.52 | 134.68 | 100.482 s |
| All rows, exact state, unpatched | 1,317.79 | 133.87 | 100.467 s |
| Aligned, all rows, exact state, first cache | 1,316.70 | 138.79 | 100.522 s |
| Aligned, all rows, exact state, second cache | 1,317.35 | 139.69 | 100.460 s |

Median cold time was **100.491 s** with the patch. The small sample, different answers and changed settings limit conclusions about speed. The historical benchmark remains separate.

Each row below covers eight requests after restarting the server with weights loaded. The first read from SSD. Three RAM hits followed, then three replays each after releasing the weights, then a final RAM hit. Generation is the median rate over eight responses. RAM time is the median wall time for the four memory hits with weights already loaded.

| Replay configuration | Distinct answers in eight | Generation tokens/s | RAM time | First SSD hit |
|---|---:|---:|---:|---:|
| Automatic verification, INT8 | 3 | 125.52 | 1.148 s | 1.384 s |
| All rows, INT8 | 1 | 128.37 | 1.139 s | 1.432 s |
| Aligned, all rows, exact state | 1 | 136.30 | 1.077 s | 1.333 s |

The first stored cache grew from 1,427.41 to 1,471.47 MiB with exact recurrent state. The model's reported memory charge rose from 27.06 to 27.28 GiB. Switching from INT8 starts a separate cache namespace. The test used one isolated model.

## Reproduce

Use `kelvincht/Qwen4-35B-A3B-Unbound-oQ45-Splash` with BF16 activations, FP32 running state, eight draft rows, automatic embedding streaming and 100% GPU share. Build from the source above and run the checkpoint regression test.

```sh
make -j4 build/splash build/engine-tests/engine
make verify-build-identity
build/engine-tests/engine --filter checkpoints/testAlignedReplayTail
```

Set `SPLASH_QWEN4_ALIGN_REPLAY=1` in the test server environment. Include these options in the launch command, using an empty dedicated cache directory for each independent cold series.

```sh
--max-context 524288 --max-concurrent-requests 1 --kv-format nvfp4 \
--verify-rows all --cached-states exact --idle-release off \
--persistent-cache --max-cache-disk 32G --cache-dir "$TEST_CACHE"
```

Confirm the startup log contains `Qwen4: aligned greedy replay tail enabled`. The alignment switch defaults to off and requires Qwen4, one lane, all rows and exact cached states. The split applies to greedy text generation. Image requests, scoring and sampled requests skip the split. The verification and precision options apply server-wide.

Run the following in Python from the repository root with `TEST_ORIGIN` set to the isolated server's numeric loopback HTTP origin. Use the served model alias if needed. The standard cold benchmark's `--run` mode intentionally requires a different cache policy.

```python
import os
import secrets
from dev.benchmarks import qwen4_128k as bench
from dev.benchmarks.station_client import call, require

origin = os.environ["TEST_ORIGIN"]
_, ids, _ = bench.prompt()
request = dict(model=bench.MODEL, prompt=ids, temperature=0, max_tokens=128,
               ignore_eos=True, cache_salt=secrets.token_hex(16))

def complete(source):
    before = call(origin, "/status")
    result = call(origin, "/v1/completions", request)
    after = call(origin, "/status")
    usage = result["usage"]
    details = usage["prompt_tokens_details"]
    cached = 131040 if source else 0
    require(usage["prompt_tokens"] == len(ids) and usage["completion_tokens"] == 128,
            "Wrong token counts")
    require(details["cached_tokens"] == result["timings"]["cache_n"] == cached
            and details.get("state_source") == source, "Unexpected cache hit")
    require(after["metrics"]["prefill_input_tokens"] - before["metrics"]["prefill_input_tokens"]
            == len(ids) - cached, "Unexpected prefill")
    if source == "disk":
        require(after["disk"]["read_bytes"] > before["disk"]["read_bytes"]
                and after["state"]["disk_hits"] == before["state"]["disk_hits"] + 1
                and after["cache"]["reused_disk_tokens"] - before["cache"]["reused_disk_tokens"]
                == cached, "SSD restore unconfirmed")
    return result["choices"][0]["text"].encode("utf-8")

cold = complete(None)
ram = [complete("memory") for _ in range(4)]
input("Restart the test server with the same cache, then press Enter when ready. ")
ssd = complete("disk")
answers = [cold, *ram, ssd]
print("Distinct answers", len(set(answers)))
require(len(set(answers)) == 1, "Completion bytes changed")
```

This is a minimal consistency check. To repeat the timing comparison, follow the eight-request sequence above after restart. A weight release alone can leave the prompt in RAM. Verify the actual state source. For the controls, unset the environment switch and select the verification and cache precision shown in the tables.

The new native test covers greedy replay, a longer generation prefix, disabled alignment, sampling and refused capture. The unified build and its [M1 Ultra backport](https://github.com/rbdbusuadv/splash-m1-ultra/commit/57e045261254001d4bd660a2d2186d67fa605081) each went from 499 to 500 passing engine tests with the same 70 pre-existing failures. The backport passed the build identity check and the native test. Only the unified build ran the 128K comparison. General determinism under memory pressure, concurrent traffic and other prompts remains unverified.
