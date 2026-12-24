# Preserving Qwen4’s cold answer at 128K

The [first alignment experiment](qwen4-replay.md) made cold and cached answers agree by changing cold prefill. It reproduced a program that tried to convert the word `station` to an integer and failed its own test. The standard 128 output tokens ended in the program’s docstring, before the error.

This review keeps the original cold prefill batches intact. It changes which checkpoint a new greedy text request can restore. The two acceptance criteria are agreement with the **original cold reference** and agreement across cold, RAM and SSD requests. Code changes are opt-in and specific to Qwen4.

## Standard benchmark on M1 Ultra

The standard benchmark used [the same 131,072 input IDs](../dev/benchmarks/qwen4_128k.py) and 128 greedy output tokens throughout. One new run is compared with the medians from the [two previous alignment runs](replay-128k-results.md). Lower times are better. Startup, weight loading and the restart itself are excluded.

| Qwen4 Unbound oQ45 | Cold | RAM median | SSD | Matches original cold bytes |
|---|---:|---:|---:|---:|
| Previous 32-token alignment | 100.487 s | 1.109 s | 1.345 s | 0/12 |
| Recompute the final batch | 100.688 s | 4.374 s | 4.696 s | 6/6 |

The new cold request measured **1,315.98 tokens/s prefill** and **122.84 tokens/s generation**. The earlier alignment median was 1,317.01 and 139.31 tokens/s respectively. The two modes generated different text and had different draft acceptance. The new cold wall time increased by 0.20 seconds, too small a sample to separate that difference from run variation. The extra prefill time on hits is material. Median RAM replay took 3.27 seconds longer and SSD replay took 3.35 seconds longer. Each hit still reused 96.875% of the input.

After the four RAM hits, saved cache data occupied 1,535.28 MiB against the earlier 1,471.47 MiB. The new cold run peaked at 26.31 GiB. The restarted instance read 1,448,411,136 bytes for the reused prefix. No swap-outs, Metal errors or capacity failures were recorded during that series.

## Complete program check

The [per-request measurements](qwen4-preserve-cold.csv) separate the standard speed series from this functional regression. The full-program run used the same 131,072 input tokens and allowed the answer to finish. A fresh cold request, four RAM hits and one verified SSD restore all matched the **1,509-token reference program byte for byte**. Cold time was 109.316 seconds, RAM median 12.819 seconds and SSD time 13.221 seconds.

The reference came from a separate cold request with full verification, exact recurrent checkpoints and both replay options off. The older 32-token alignment instead produced a 638-token program that failed on the first line of the supplied data. With the new policy the observed cold, RAM and disk outputs also matched the reference in a separate series that captured the actual programs for local validation.

The reviewed program passed its own parser and analysis tests. We checked the parsed records and all 71 station totals against the [station generator](../dev/benchmarks/qwen4_128k.py). The fixture deliberately ends mid-report, leaving 4,324 complete reports. Their morning and afternoon totals were 1,809,799 and 1,396,658 units, or **3,206,457 combined**. The benchmark client itself checks the reviewed hash and never executes a server response.

## How replay works

- A 131,072-token cold prompt runs in 32 batches of 4,096. Keep the ordinary state capture at 131,040, including the original recurrent scan and draft materialisation boundaries. Also retain a reusable checkpoint at 126,976. The final batch remains a single command.
- A repeat restores the earlier checkpoint. It recomputes the last 4,096 inputs with the original batch geometry, including enough rows to rebuild the 2,048-token draft window from target activations. The model generates every output token afresh. No answer text or benchmark-specific token IDs enter the engine.
- The scheduler’s probe, refresh, admission lookup and fallback lookup all apply the same checkpoint filter. They skip later and off-boundary states, including those published by other requests. If the desired state is missing they can use an earlier eligible state or process the prompt from scratch.
- For other lengths the limit is the last complete 4,096-token boundary at least one draft window before the ordinary replay point. Short prompts with no such boundary prefill from the beginning. With a one-token generation suffix this includes prompts of 6,144 tokens or fewer. This mode trades replay latency and an additional saved state for a closer match to cold computation.

## Reproduce

Use the 48-core M1 Ultra configuration with Qwen4 Unbound oQ45, NVFP4 KV, BF16 activations, FP32 running state, eight draft rows, full GPU share and a 524,288-token context limit. Start a fresh isolated server for each series using [the standard setup](replay-128k.md#run-one-model-at-a-time). Build and run the local checks first.

```sh
make -j4 build/splash build/engine-tests/engine
make verify-build-identity
build/engine-tests/engine --filter checkpoints/testAlignedReplayTail
build/engine-tests/engine --filter checkpoints/testColdReplayProbeRefresh
python3 -m unittest dev.tests.tools.test_replay_128k
```

Set `SPLASH_QWEN4_REPLAY_COLD_CHUNK=1` on **both** starts of the isolated server. This branch replaces the previous `SPLASH_QWEN4_ALIGN_REPLAY` switch. Use `--verify-rows all --cached-states exact --max-concurrent-requests 1`, and enable persistent storage with an empty dedicated cache for each series. Check the startup message `Qwen4: cold chunk replay enabled`. The option applies to greedy text prompts. Sampling, image and scoring requests retain the default lookup policy.

Run these as separate series with a new server and a fresh cache between commands. During each SSD pause, restart on the same origin and keep that series’ cache.

```sh
python3 dev/benchmarks/replay_128k.py qwen4 --run "$ORIGIN" --ssd --qwen-cold-chunk
python3 dev/benchmarks/replay_128k.py qwen4 --run "$ORIGIN" --ssd --qwen-program
```

The first command checks the original 128-token completion. The second uses the same input, temperature zero, a 4,096-output-token ceiling, normal EOS and a stop at the closing code fence. It requires the entire reviewed program and checks its digest without executing model-generated code. A different program can be valid and still fail this strict regression check. Review any changed output independently before accepting a new reference.

## Scope and test status

This is a correctness trade-off for one synthetic prompt. It does not show a general change in Qwen4 accuracy or make sampled chat deterministic. The numerical path can still depend on scheduling, other prefixes and memory pressure. Keep the ordinary 32-token results separate from the 4,096-token replay results.

Both targeted native tests passed, including checkpoint denial, short prompts, partial tails and the choice between overlapping saved prefixes. All 29 station and replay client tests passed. The full native suite reported 501 passing tests and 70 failures. The previous review recorded 500 passing tests and the same 70 failure lines. The suite remains unresolved.
