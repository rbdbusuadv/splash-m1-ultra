# Why Nano gave different greedy answers at 128K

**Two changes restored the original 600-byte answer on the M1 Ultra.** The GPU now returns sparse-attention keys in a fixed order. Nano also starts long isolated prefills with one aligned tile, so the speed of the previous warm-up cannot change the opening matrix multiplication. Both independent cold starts and both identical-prompt replays matched the archive byte for byte.

This is an FP8 result on the unified Splash review build. We held the model, weights, precision, prompt, server capacity and greedy settings constant. The controlled trials establish two mechanisms that can change the answer. They cannot reconstruct the exact GPU execution order of a run recorded before tracing was available.

## Where the first answer changed

Nano uses sparse attention. During greedy decode it selects 2,048 positions, sums their contributions, then scores the possible next tokens. In the old GPU kernel, threadgroups claimed output slots as they finished. The selected positions could be identical while their order changed. Floating-point addition rounds intermediate results, so a different order can change the attention vector. Later layers can amplify that difference.

In the 64-row experiment, the three executions of the old selector started with identical recurrent state and identical first-token score vectors. **All three gave different answers.** The first difference in attention values appeared while scoring output token 2, at the sixth of Nano's eight sparse-attention layers. Up to and including that layer, the selected positions matched exactly after sorting. Their order differed.

Two runs agreed for 19 generated tokens. Here are the model's raw scores for the two leading candidates after the word `Tuple` in a Python import. Higher scores win.

| 64-row test, output token 20 | Comma (1044) | Two newlines (1266) | Winner |
|---|---:|---:|---|
| Original gather, first trial | 20.229679 | 20.200470 | Comma |
| Original gather, third trial | 20.158787 | 20.158997 | Two newlines |
| Original gather, sorted afterward | 20.151054 | 20.152721 | Two newlines |
| Ordered count and scatter | 20.151054 | 20.152721 | Two newlines |

The third trial's winning margin was only 0.000210. Another pair of original-kernel runs agreed for 89 tokens before choosing different tokens at position 90. Once the model selects a different token, later steps have different inputs.

**The decisive check was to leave the old selector intact and sort only its output.** Both sorted trials reproduced every one of the patched kernel's 128 full score vectors and all 128 winning IDs. Adding a synchronisation barrier alone left two different score traces in two trials even though those trials returned the same text.

The [ordered selector](../runtime/metal/kernels/shared/dsa_attention.metal) counts winners and ties per group before writing each group's fixed range. It emits ascending logical positions, breaking ties by lower position. It avoids a separate sort in the serving path. This follows the [deterministic top-k work in the community fork](https://github.com/UtmostMaker/splash/commit/f8ac6c8aa53ffa9ba7d266451f0b65349f005ba6). The [earlier synthetic tests](nano-stability.md#what-changed) exposed the same sensitivity in one operation.

## Why sorting alone did not recover the archive

The first long prefill inherited a timing sample from the preceding three-token warm-up. At the default two-buffer limit, Nano estimated the next command size from `3 × 2,000 ms × 2 / warm-up wall time`. That puts a boundary at **93.75 ms**. Just below the boundary it picked 128 rows. Just above it, the minimum of 64. A change in startup time could therefore change the answer even when the model, prompt and decoding settings stayed fixed.

The original runs had warm-up times of about 67 and 73 ms. The earlier unified runs took over 93.75 ms. The [projection planner](../runtime/ops/KernelSelection.cpp) can split a matrix multiplication differently at those two sizes. This changes the grouping of floating-point sums. The saved pipeline logs for the fresh original and unified runs also show a different first projection. We inferred the older opening sizes from those measurements. The earlier runs did not save complete execution traces.

We then held ordered decode fixed and changed the first command on the same executable. The score vectors already differed at the **first output position**, before the first one-token sparse decode. The first 32 winning tokens matched. At token 33 the two prefill schedules chose different words in a docstring.

| First rows | Score for ` from` | Score for ` of` | Winner | Full output |
|---:|---:|---:|---|---|
| 64 | 21.293064 | 21.747477 | ` of` | The 624-byte answer from the previous ordering review |
| 128 | 21.586773 | 21.468626 | ` from` | The 600-byte original archive |

Starting at 128 also changes the remaining tail. The experiment isolates the prefill schedule as a whole. It does not single out a particular projection as the only numerical source. The original atomic selector still produced three different answers in three trials at **each** opening size. Both fixes matter.

| Opening size | Decode path | Requests | Distinct score traces | Distinct answers |
|---|---|---:|---:|---:|
| 64 rows | Original | 3 | 3 | 3 |
| 64 rows | Added barrier | 2 | 2 | 1 |
| 64 rows | Original then sort | 2 | 1 | 1 |
| 64 rows | Ordered scatter | 3 | 1 | 1 |
| 128 rows | Original | 3 | 3 | 3 |
| 128 rows | Added barrier | 2 | 2 | 1 |
| 128 rows | Original then sort | 2 | 1 | 1 |
| 128 rows | Ordered scatter | 3 | 1 | 1 |

For each opening size, both ways of ordering the keys gave the same answer and the same score trace. At 128 rows those five requests all matched the original archive. The diagnostic also recovered the earlier unified answer in both barrier-only trials at 64 rows.

## What the review build does

The [Nano GPU decoder](../runtime/model/ResidentDecoder.cpp) now asks the [scheduler](../runtime/engine/Scheduler.cpp) to begin long, isolated prefills with one aligned tile. That means 128 rows when more than 512 uncached inputs remain and the normal per-buffer bound applies. The rule depends on the model's alignment. It contains no prompt text, output token IDs or benchmark-length check.

The scheduler can still cut a command at a cache boundary and adjust later commands to protect responsiveness. Short tails, tighter bounds, whole-command limits, unbounded mode, competing work, ANE execution and other models retain their existing scheduling rules. Different cache histories and different operating conditions may still change the numerical path. This experiment concerns one greedy 128K prompt.

The [scheduler regression test](../dev/tests/engine/ragged_scheduler_test.cpp) checks no prior measurement and five warm-up times on either side of the threshold. It also covers a slow first command, a saved prefix, a capture cut, a resource restart, tighter limits and other targets.

## How the causes were separated

The diagnostic used the [same two Unbound shards and 128K station token array](mistral-5-nano.md) on the 48-core M1 Ultra with 64 GiB of unified memory. The settings were FP8 KV, 262,144 server capacity, streamed Q8_0 input embeddings, no ANE, no disk cache and no speculative decoder. The GPU wired limit was 54 GiB. All requests used 131,072 input IDs, temperature zero, EOS ignored and exactly 128 output tokens.

We built an isolated diagnostic from `b8b47c45` with the prior gather from `c7b11372`. Each of two fresh processes used a three-token warm-up and a distinct cache salt. We set only the first long prefill command to 64 or 128 rows. The GPU ran 255 subsequent commands of 512 rows, then 416 or 352 rows and the final 32 rows. We verified the executed row counts.

Within each process, request 1 was cold and nine repeated requests reused 131,040 tokens and processed the final 32 again. Each started decode with the same recurrent-state digest and the same first-token scores within its group. We ran the ordered selector on requests 1, 5 and 10, the old selector on 2, 6 and 9, the extra barrier on 3 and 8, and the old selector with a diagnostic sort on 4 and 7.

We compared SHA-256 digests of all 128 FP32 score vectors and recorded the winning IDs. For output positions 2 through 34 we also compared the raw key sequence, the sorted key set and the BF16 attention vector at each sparse layer. The diagnostic traces and experimental selectors are excluded from the serving build. Timings below come from an independent build without tracing.

## Clean build at 128K

The comparison uses **131,072 uncached input tokens and 128 greedy outputs**, one request at a time. Each cold run used a new process, empty data root and unique cache salt. The archived Nano run used the original automatic GPU budget. The first ordering review and this follow-up both used a 54 GiB wired limit and a 52.92 GiB Splash budget. Each server kept 262,144 tokens of capacity.

| FP8 build | Cold runs | Prefill tokens/s | Generation tokens/s | First token (s) | Wall (s) | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|
| Original Nano | 1 | 763.81 | 45.28 | 171.61 | 174.48 | 50.47 |
| Prior unified control | 1 | 763.48 | 44.82 | 171.68 | 174.55 | 50.47 |
| First ordering review | 2 | 764.16 | 44.95 | 171.53 | 174.39 | 50.41 |
| Ordered keys and aligned prefill | 2 | 763.79 | 45.07 | 171.61 | 174.46 | 50.41 |

Against the original archive, median prefill changed by -0.003%, generation by -0.46% and total wall time by -0.01%. Against the first ordering review the changes were -0.05%, +0.27% and +0.04% respectively. The small sample supports similar wall time. It cannot establish a speedup.

| Clean run | Warm-up (ms) | Prefill tokens/s | Generation tokens/s | First token (s) | Wall (s) | Peak GiB | GPU % | Replay wall (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 509.50 | 763.78 | 45.00 | 171.61 | 174.47 | 50.41 | 99.07 | 2.951 |
| 2 | 9987.85 | 763.80 | 45.15 | 171.60 | 174.45 | 50.41 | 99.07 | 2.946 |

Each cold run saved a replay point without errors. Each replay reused 131,040 inputs from memory and processed the final 32. Both returned the same 128 tokens. The median cached request took 2.95 seconds. The cold wall times exclude initial loading, warm-up and replay. Generation measures the 127 intervals after the first output token. GPU figures are whole-device samples. The trials reported normal memory pressure and nominal thermals, with no swap writes. Across the two cold requests the system read 8.47 MiB from swap.

**Output SHA-256 for all four clean responses and the [original archive](mistral-5-nano.md)**

`f3a2b4a80cca5dc1cdf5d5c0c56978083b888c6c357aa2181efc7f5c893130d5`

### Reproduction and limits

Build revision `59ff8c53` or this branch. Use the [FP8 reproduction steps](nano-stability.md#reproduction), leaving the default bounded per-buffer scheduling in place. Run the client with `--replay` once per fresh server. Compare both response hashes with the archive. The prompt and measurement client are unchanged. The two Metal libraries are byte-identical to the first ordering review.

The [scheduler tests](../dev/tests/engine/ragged_scheduler_test.cpp), [attention probe](../dev/tests/engine/nano_order_probe.mm) and [recurrent-state probe](../dev/tests/engine/nano_gdp_probe.mm) cover separate parts of the issue. All 74 scheduler tests passed, including under AddressSanitizer and UndefinedBehaviorSanitizer. All 21 benchmark-client and 1,442 server tests passed. The [eight previously failing native CPU groups](unified-m1.md#test-coverage-and-open-issues) remain unresolved. Qwen4 and Muse were not retimed in this Nano-only comparison. The same-answer result is specific to this input and setup. It does not establish general model accuracy.

| Clean build file | SHA-256 |
|---|---|
| `splash` | `c6e38a6ace1f1850a35bde0d793e485b9b949d3d0962dad1d283a906c963d2f6` |
| `splash.metallib` | `7cb52853ed7388b84bbd970b1d958135cf6df97364ef48f8dbd73f3c53e645e7` |
| `host-step.metallib` | `9f94af73a1a7ab440d381268281989cb80698b3921ebec95772e2b889fc54ffb` |
