# Muse Q4_K_S v6 at 128K with matched prefill

The [matched prefill option](../runtime/ops/MuseReplay.hpp) reproduced the archived 128-token answer on all six requests. The [existing cache](replay-128k-results.md#muse-q4_k_s-at-128k) also matched all six. Keeping the final replay at 32 tokens saved **23.72 seconds** on a median RAM hit compared with the [earlier 4,096-token experiment](muse-preserve-cold.md). It added **155 ms** compared with the existing 32-token cache.

## Performance

Each row covers one cold run, four RAM hits and one SSD hit after restarting a private server. All used the same 131,072 input IDs, 128 greedy output tokens with EOS ignored, and the same Muse Glimmer 1.5 30B Uncensored Q4_K_S v6 target. The original and earlier experiment are historical measurements. The earlier experiment entry uses the build made with the same SDK as the original. [Request-level CSV](muse-match-prefill.csv)

| Policy | Recomputed tokens | Cold prefill tokens/s | Cold generation tokens/s | Cold wall (s) | Median RAM (s) | SSD (s) | Matches archive |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original cache | 32 | 215.95 | 50.35 | 609.522 | 2.886 | 3.217 | 6/6 |
| Earlier full-command replay | 4,096 | 214.89 | 50.23 | 612.539 | 26.757 | 26.950 | 6/6 |
| Matched prefill | 32 | 216.61 | 50.38 | 607.666 | 3.041 | 3.369 | 6/6 |

The matched plan added 5.38% to RAM wall time and 4.75% to SSD wall time relative to the original cache. Most of the extra time was before the first token. Median time to first token rose from 313 to 469 ms in RAM, and from 638 to 796 ms after restart. Median RAM generation was 50.31 tokens/s originally and 50.33 with the option enabled. With one cold run per build, the small throughput differences do not establish a speed improvement.

The matched plan reused 131,040 tokens per hit. The new process adopted one checkpoint, read 1,833,861,120 bytes and restored all 131,040 tokens from SSD. The original and matched plans both used 1,748.91 MiB of disk cache after four RAM hits. Peak memory on the cold pass was 19.79 GiB in all three cases. The six new requests had no swap-outs, capacity failures or Metal errors. Each accepted 104 of 163 proposed draft tokens.

## Answer checks

The standard request asks for a Python program with tests and comments. The 128-token sample ends partway through an expression. Every measured response matched the original 550-byte sample by length and SHA-256. This checks reproducibility. The separate functional check below uses a longer output budget and contributes no timings to the table.

### Separate longer replies

The 128K input was unchanged. We first repeated the request twice from RAM with a stop at the closing code fence. Both initial snippets ended after 196 tokens. They gave the right result when provided the reports in a variable named `text`, but raised `NameError` on their own and did not include the requested tests.

For the full-answer series we started with an empty test cache and a fresh salt. We kept greedy decoding, allowed normal end-of-sequence stopping, removed the code-fence stop and set an output limit of 4,096. Cold and RAM agreed for the first **1,264 UTF-8 bytes**. The first difference came after the initial snippet. Their final programs also differed.

| Full reply | Reused tokens | Output tokens | UTF-8 bytes | Same as cold | Final program |
|---|---:|---:|---:|---|---|
| Cold | 0 | 3,262 | 13,982 | Reference | 6/6 tests passed |
| RAM | 131,040 | 3,558 | 15,112 | No | 6/6 tests passed |
| SSD after restart | 131,040 | 3,558 | 15,112 | No | Identical to RAM |

All three replies stopped naturally. The complete RAM and SSD replies matched byte for byte. To reproduce this separate check, submit the same [station input](../dev/benchmarks/muse_station.py) to the completions endpoint with temperature zero, `max_tokens=4096`, `ignore_eos=false` and no stop string. Keep the same salt for the cold request, the RAM repeat and the SSD repeat on a restarted server. Capture the raw response text privately and compare it before extracting the last Python block.

For the correctness check, we extracted the last Python block from each distinct answer and reviewed the code before testing it in an isolated process. The separate reference decoder read the archived token IDs and checked the 5,741 complete records against the source formulas. Both programs passed six of their own tests each. Their parsers, per-station totals, counts and averages agreed with the reference for all 71 stations. Both ignored the unfinished final line.

| Reference check | Value |
|---|---:|
| Morning | 2,404,667 |
| Afternoon | 1,854,148 |
| Combined | 4,258,815 |
| Highest total | Station 55, 61,993 units from 81 reports |

The final programs regenerate this particular input from formulas in their main routines. We also called their parsers directly on the decoded reports and checked every record. Regeneration would miss arbitrary edits to the data. The earlier incomplete snippet and extra prose also make the raw answers unsuitable for direct execution.

### Original cache at full answer length

We repeated the full-answer check on an isolated copy of the original Muse build with both experimental replay options disabled. The model, input IDs, server settings, output ceiling and stopping rules matched the longer trial above. Each final program had to run on its own, pass its tests and agree with the independent reference. Wording and implementation could differ.

| Source | Reused input tokens | Output tokens | Final program tests | Records matched | Stations matched |
|---|---:|---:|---:|---:|---:|
| Cold | 0 | 3,262 | 6/6 | 5,741/5,741 | 71/71 |
| RAM | 131,040 | 3,608 | 7/7 | 5,741/5,741 | 71/71 |
| SSD after restart | 131,040 | 3,608 | 7/7 | 5,741/5,741 | 71/71 |

All three answers stopped naturally. RAM and SSD produced the same final program. It differed from the cold program. All three returned **4,258,815 units** and correctly ranked station 55 first with 61,993 units. The restarted process read 1,833,861,120 bytes from disk and recomputed only 32 input tokens.

The final programs passed an additional input check. Changing one morning value from zero to one increased the overall total and the affected station total by one when we passed the edited text to the parser and analysis functions. The main routines still generate the original records from formulas. To analyse changed reports, use the parser. The opening snippet in each reply requires a variable named `text` and cannot run on its own.

Both the original cache and the experimental option returned correct final programs on this task. In the separate speed test with 128 output tokens, the original cache returned RAM and SSD replies about 0.15 seconds sooner. We saw no accuracy advantage for the option on this prompt.

## Reproduce the performance test

Use an M1 Ultra with 48 GPU cores and 64 GiB, the Q4_K_S v6 weights identified by `MUSE_TARGET_SHA256` in [the replay client](../dev/benchmarks/replay_128k.py), BF16 activations, BF16 KV and one request lane. Start a fresh, isolated server following the [standard procedure](replay-128k.md#run-one-model-at-a-time). Set the following environment on both starts.

```sh
unset SPLASH_MUSE_REPLAY_COLD_CHUNK
export SPLASH_MUSE_ACCELERATE=1
export SPLASH_MUSE_DRAFT_ROWS=8
export SPLASH_MUSE_MATCH_PREFILL=1
```

Use `--weights original --kv-format bf16 --verify-rows all --max-concurrent-requests 1 --max-context 524288 --disable-ane --idle-release off --persistent-cache --max-cache-disk 32G --cache-dir "$TEST_CACHE"`. Use an empty cache for each series. Confirm the server prints `Muse: prefill-matched replay enabled, rows=32` on both starts.

```sh
python3 dev/benchmarks/replay_128k.py muse --run "$ORIGIN" --ssd > muse-replay.json
python3 - <<'PY'
import json
from dev.benchmarks.replay_128k import MUSE_COLD_SHA256
with open("muse-replay.json") as results:
    run = json.load(results)
assert run["passed"] and run["ssd"] == "verified"
assert len(run["trials"]) == 6
assert all(t["output_sha256"] == MUSE_COLD_SHA256 for t in run["trials"])
PY
```

Restart when prompted, using the same test directory and loopback origin. The default client expects 32 recomputed tokens. The separate `--muse-cold-chunk` check expects 4,096. To measure the original behaviour in this build, unset both Muse replay options and use a new test directory.

The opt-in plan changes the projection and attention planning on an eligible greedy final page. It preserves the current checkpoint format and draft compression. It requires a full command boundary and does not cover arbitrary chat lengths, sampling or other weight variants. The evidence from this one prompt does not establish general accuracy or determinism. The option remains disabled by default.
