# 128K cache consistency check

Run this check alongside the cold speed benchmark for every candidate build. Each model uses its own published 131,072 token IDs and generates 128 tokens at temperature zero with EOS ignored. Compare the exact UTF-8 completion bytes within a series. Compare historical outputs separately because a change can be repeatable and still change the answer.

| Model | Required sequence | Server configuration |
|---|---|---|
| Qwen4 Unbound oQ45 | Cold, four RAM hits, one SSD restore | NVFP4 KV, eight draft rows. Record verification and recurrent state precision. |
| Muse Glimmer 1.5 Q4_K or Q4_K_S | Cold, four RAM hits, one SSD restore | BF16 KV, eight draft rows, full verification. |
| Mistral 5 Nano Unbound | Cold, four RAM hits | Direct decoding, FP8 or BF16 KV, 262,144-token limit, disk cache off. |

## Run one model at a time

Use Python 3.10 or newer from the repository root. Start a fresh, idle test server with weights loaded and full GPU share. Set `ORIGIN` to its numeric loopback HTTP origin with an explicit port. If the server requires authentication, supply the key through `SPLASH_BENCH_KEY`. The client reads the served model name from `/status`.

For Qwen4 and Muse use one request lane, `--idle-release off` and a separate empty directory for each series with `--persistent-cache --max-cache-disk 32G --cache-dir "$TEST_CACHE"`. Keep the directory through the restart. For the Qwen4 cold-chunk candidate, follow the [Qwen4 review instructions](qwen4-preserve-cold.md#reproduce) and add `--qwen-cold-chunk` to the client command below. For the [Muse Q4_K_S v6 candidate](muse-preserve-cold.md#reproduce), enable its own switch and add `--muse-cold-chunk` instead. The older 32-token check remains the default. Check the startup log on both starts because server status does not expose the replay switch.

Run the command for the loaded model.

```sh
python3 dev/benchmarks/replay_128k.py qwen4 --run "$ORIGIN" --ssd
python3 dev/benchmarks/replay_128k.py muse --run "$ORIGIN" --ssd
python3 dev/benchmarks/replay_128k.py nano --run "$ORIGIN"
```

With `--ssd`, the client pauses after the RAM checks. Restart the isolated test server on the same origin with unchanged weights, cache and settings. Press Enter once it is ready. The client checks that a new server instance adopted saved state. The first completion must restore the prefix from disk. Releasing weights alone can leave prompt state in RAM.

Nano requires a [Nano-capable unified build](https://github.com/rbdbusuadv/splash-m1-ultra/tree/review/qwen4-replay). The client uses the standard Nano warm-up with a separate salt. Nano cannot restore an SSD prefix across restarts.

## Interpret results

- Each series starts with a fresh random cache salt. The cold request must miss. Replays keep the salt, prompt IDs and generation settings unchanged.
- The default check requires 131,040 reused tokens and 32 new prefill tokens. The Qwen4 and Muse cold-chunk checks require 126,976 reused tokens and 4,096 new prefill tokens. Both generate 128 tokens. For an SSD pass the server must report a state hit, a positive disk read and the entire reused prefix attributed to SSD.
- For Qwen4, `--qwen-program` runs a separate functional regression using the same cold-chunk policy and 128K prompt. It requires the reviewed 1,509-token program with a normal stop. The client hashes the answer without running it. This diagnostic uses a different output length and is excluded from the 128-output speed benchmark.
- The command exits unsuccessfully on a mismatch, unexpected traffic, failed restore or invalid measurement. For completed series the JSON includes per-request timing, output digests, the distinct answer count and the SSD check status. The script omits response text, cache salts, server addresses and local model paths.
- A full pass requires `passed: true` and `ssd: verified` for Qwen4 and Muse. Omitting `--ssd` gives a partial RAM check labelled `untested` for SSD. Nano reports `unsupported`. A RAM-only pass cannot qualify an SSD restore.
- Report cold performance and replay wall time separately. Keep model, build and settings fixed for performance comparisons. Passing one synthetic prompt does not establish general determinism.

Run the offline client tests with `python3 -m unittest dev.tests.tools.test_replay_128k`. These tests use simulated responses and never contact a model.
