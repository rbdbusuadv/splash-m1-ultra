# 128K cache consistency check

Run this check alongside the cold speed benchmark for every candidate build. Each model uses its own published 131,072 token IDs and generates 128 tokens at temperature zero with EOS ignored. Compare the exact UTF-8 completion bytes within a series. Compare historical outputs separately because a change can be repeatable and still change the answer.

| Model | Required sequence | Server configuration |
|---|---|---|
| Qwen4 Unbound oQ45 | Cold, four RAM hits, one SSD restore | NVFP4 KV, eight draft rows, full verification and exact cached states. |
| Muse Glimmer 1.5 Uncensored Q4_K_S v6 | Cold, four RAM hits, one SSD restore | BF16 KV, eight draft rows, full verification. |
| Mistral 5 Nano Unbound | Cold, four RAM hits | Direct decoding, FP8 E4M3 KV, 262,144-token limit, disk cache off. |

## Run one model at a time

Use Python 3.10 or newer from the repository root. Start a fresh, idle test server with weights loaded and full GPU share. Set `ORIGIN` to its numeric loopback HTTP origin with an explicit port. If the server requires authentication, supply the key through `SPLASH_BENCH_KEY`. The client reads the served model name from `/status`.

Use the [published server settings](../README.md#settings-for-the-published-128k-runs) and a separate empty cache directory for each Qwen4 and Muse series. Keep it through the restart. For Qwen4 set `SPLASH_QWEN4_REPLAY_COLD_CHUNK=1` on both starts. Check the startup log for `Qwen4: cold chunk replay enabled`. The server status does not expose this switch. The [Qwen4 instructions](qwen4-preserve-cold.md#reproduce) include an optional program regression.

Run the command for the loaded model.

```sh
python3 dev/benchmarks/replay_128k.py qwen4 --run "$ORIGIN" --ssd --qwen-cold-chunk
python3 dev/benchmarks/replay_128k.py muse --run "$ORIGIN" --ssd
python3 dev/benchmarks/replay_128k.py nano --run "$ORIGIN"
```

With `--ssd`, the client pauses after the RAM checks. Restart the isolated test server on the same origin with unchanged weights, cache and settings. Press Enter once it is ready. The client checks that a new server instance adopted saved state. The first completion must restore the prefix from disk. Releasing weights alone can leave prompt state in RAM.

Nano uses the same binary. The client warms it up with a separate salt. Nano cannot restore an SSD prefix across restarts.

## Interpret results

- Each series starts with a fresh random cache salt. The cold request must miss. Replays keep the salt, prompt IDs and generation settings unchanged.
- Muse and Nano require 131,040 reused tokens and 32 new prefill tokens. The Qwen4 cold-chunk check requires 126,976 reused tokens and 4,096 new prefill tokens. Both generate 128 tokens. For an SSD pass the server must report a state hit, a positive disk read and the entire reused prefix attributed to SSD.
- For Qwen4, `--qwen-program` runs a separate functional regression using the same cold-chunk policy and 128K prompt. It requires the reviewed 1,509-token program with a normal stop. The client hashes the answer without running it. This diagnostic uses a different output length and is excluded from the 128-output speed benchmark.
- The command exits unsuccessfully on a mismatch, unexpected traffic, failed restore or invalid measurement. For completed series the JSON includes per-request timing, output digests, the distinct answer count and the SSD check status. The script omits response text, cache salts, server addresses and local model paths.
- Check the 128-token answer hashes against the [Qwen4 and Muse references](reply-128k.csv) or the [Nano reference](nano-prefill-128k.md#repeating-the-128k-check). The Qwen4 command checks its reference automatically. For Muse and Nano compare `output_sha256` separately.
- A full pass requires `passed: true` and `ssd: verified` for Qwen4 and Muse. Omitting `--ssd` gives a partial RAM check labelled `untested` for SSD. Nano reports `unsupported`. A RAM-only pass cannot qualify an SSD restore.
- Report cold performance and replay wall time separately. Keep model, build and settings fixed for performance comparisons. Passing one synthetic prompt does not establish general determinism.

Run the offline client tests with `python3 -m unittest dev.tests.tools.test_replay_128k`. These tests use simulated responses and never contact a model.
