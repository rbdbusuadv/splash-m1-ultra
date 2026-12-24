# 128K cold and cached results on the unified M1 build

**Qwen4 and Nano passed. Muse Glimmer 1.5 Q4_K failed the answer comparison.** All five Muse replays agreed with one another. Only the cold run matched the original answer.

Tested [the unified review build](https://github.com/rbdbusuadv/splash-m1-ultra/tree/c0cb69aa50fc06fa6e594e232f46cbe87d606ec2) on an Apple M1 Ultra with 48 GPU cores and 64 GiB of unified memory. The same executable and Metal libraries served all three models. Startup checks confirmed that replay alignment was active only for Qwen4. The [per-request results](replay-128k-results.csv) include both benchmark and control runs.

## Cold performance

Each cell shows the [previous unified build](https://github.com/rbdbusuadv/splash-m1-ultra/blob/bf220c749bb9bc7be62e580776f4ef4a470a7853/docs/unified-m1.md#verified-build-at-128k) followed by this review. Lower wall time is better. Percentages use unrounded measurements.

| Model | Prefill tokens/s | Generation tokens/s | Wall time (s) |
|---|---:|---:|---:|
| Qwen4 Unbound oQ45 | 1,317.35 → 1,317.01 (-0.03%) | 125.18 → 139.31 (+11.29%) | 100.575 → 100.487 (-0.09%) |
| Muse Glimmer 1.5 Q4_K | 218.17 → 218.84 (+0.31%) | 55.82 → 55.89 (+0.13%) | 603.119 → 601.256 (-0.31%) |
| Mistral 5 Nano Unbound | 763.79 → 762.43 (-0.18%) | 45.07 → 45.12 (+0.09%) | 174.461 → 174.787 (+0.19%) |

The current results use two independent Qwen4 series and one each for Muse and Nano. The previous unified benchmark measured Qwen4 and Muse once each and Nano twice. Where multiple measurements exist, the tables show medians. No cold wall time changed by more than 0.4%. These samples cannot rule out small regressions.

### Comparison with the original tuned builds

| Model | Original prefill tokens/s | Current prefill tokens/s | Original generation tokens/s | Current generation tokens/s | Original wall (s) | Current wall (s) |
|---|---:|---:|---:|---:|---:|---:|
| Qwen4 Unbound oQ45 | 1,318.09 | 1,317.01 | 133.05 | 139.31 | 100.454 | 100.487 |
| Muse Glimmer 1.5 Q4_K | 217.56 | 218.84 | 55.86 | 55.89 | 604.791 | 601.256 |
| Mistral 5 Nano Unbound | 763.81 | 762.43 | 45.28 | 45.12 | 174.483 | 174.787 |

## Replay consistency

Every hit reused **131,040** tokens and processed **32**. RAM and SSD figures are full request times, excluding server startup. Each SSD hit followed a fresh process start with the same persistent cache. The checks required a state hit, positive disk reads and the expected SSD token count.

| Model | Cold runs | RAM hits | SSD restores | Replays matching cold | Median RAM (s) | Median SSD (s) |
|---|---:|---:|---:|---:|---:|---:|
| Qwen4 Unbound oQ45 | 2 | 8 | 2 | 10/10 | 1.109 | 1.345 |
| Muse Glimmer 1.5 Q4_K | 1 | 4 | 1 | 0/5 | 2.739 | 3.080 |
| Mistral 5 Nano Unbound | 1 | 4 | Unsupported | 4/4 | 2.941 | — |

**Qwen4.** All 12 responses matched the [previous patched answer](qwen4-replay.md). The original unpatched cold answer differs. The prior patched median was 139.24 generation tokens/s and 100.491 s cold. Comparing four RAM hits after each cold start, the median rose from 1.076 to 1.109 s (+3.0%). The earlier automatic INT8 control took 1.183 s. The two SSD restores had a median of 1.345 s compared with 1.346 s for the earlier patch. Different answers change speculative acceptance, so the generation difference against the old unified build cannot establish an isolated speedup.

**Nano.** All five responses matched the archive. Median RAM time was 2.941 s against 2.948 s previously. The resident engine supports in-process replay only.

**Muse.** All four RAM hits and the SSD restore produced the same alternate answer. The difference appeared before the restart. This experiment uses the archived Q4_K checkpoint. Results for Q4_K_S use different weights and cannot be substituted.

### Matched Muse control

The pre-patch unified executable ran with the same Q4_K target, BF16 KV, eight draft rows, full verification, 132,096-token server limit, disk budget and client. Each series used a separate empty cache.

| Executable | Cold prefill tokens/s | Cold generation tokens/s | Cold wall (s) | RAM (s) | SSD (s) | Distinct answers |
|---|---:|---:|---:|---:|---:|---:|
| Before Qwen4 change | 218.53 | 55.86 | 602.111 | 2.744 | 3.073 | 2 |
| With Qwen4 change | 218.84 | 55.89 | 601.256 | 2.739 | 3.080 | 2 |

Each of the six responses matched its counterpart on the other build. The cold versus cached difference therefore predates the Qwen4 change for this checkpoint and prompt. Its precise cause remains unresolved.

## Memory and test conditions

| Model | Previous peak GiB | Cold peak GiB | Time to first token (s) |
|---|---:|---:|---:|
| Qwen4 Unbound oQ45 | 25.35 | 26.31 | 99.523 |
| Muse Glimmer 1.5 Q4_K | 19.37 | 19.40 | 598.936 |
| Mistral 5 Nano Unbound | 50.41 | 50.41 | 171.916 |

The previous unified cold benchmark disabled SSD caching. These Qwen4 and Muse tests used 32 GiB persistent cache budgets. Qwen4 changed from automatic verification and INT8 checkpoints to full verification, exact state and aligned replay. Cold peak engine memory rose by 0.95 GiB on Qwen4. The benchmark does not isolate the memory effect of each setting.

The system recorded 53,716 swap-out pages (839.3 MiB) in Nano's full window, including startup and warm-up. These are machine-wide counters. Nano reported normal memory pressure. Qwen4 and Muse recorded no swap-outs in their patched test windows. All three completed without reported Metal or capacity errors.

Follow the [128K replay procedure](replay-128k.md) using one isolated server per series. Each request used the model's published 131,072 input IDs and 128 greedy output tokens. Generation throughput measures the 127 intervals after the first token. Server startup, warm-up and restart are excluded from wall time. Time to first token is reported by the engine. The CSV leaves replay prefill rates blank because only 32 tokens were recomputed. Output labels A and B identify distinct byte sequences within a model, in order of first appearance. The completion comparison covers the full UTF-8 text. Each model used one synthetic prompt. This tests repeatability and leaves answer quality unassessed.

## Muse Q4_K_S at 128K

**All five replays matched the cold answer byte for byte** for Muse Glimmer 1.5 Uncensored Q4_K_S v6. This separate series used the [pre-patch unified engine](https://github.com/rbdbusuadv/splash-m1-ultra/tree/bf220c749bb9bc7be62e580776f4ef4a470a7853), a 524,288-token context limit, BF16 KV, eight draft rows, full verification, Accelerate, one request lane and a 32 GiB persistent cache. The [standard replay client](replay-128k.md) sent the published 131,072 input tokens and requested 128 greedy output tokens each time.

| Request | Count | Tokens reused per request | Wall time |
|---|---:|---:|---:|
| Cold | 1 | 0 | 609.522 s |
| RAM | 4 | 131,040 | 2.886 s median |
| SSD after restart | 1 | 131,040 | 3.217 s |

Cold prefill reached **215.95 tokens/s** and generation reached **50.35 tokens/s**. Peak engine memory was 19.79 GiB. Each response accepted 104 of 163 draft proposals. The new server process read 1.71 GiB from SSD and recomputed 32 tokens. The [CSV](replay-128k-results.csv) labels this series as a control and compares it with the earlier cold answer for the same Q4_K_S checkpoint.

The earlier Q4_K series used different target weights and a 132,096-token limit. The two series cannot isolate the effect of quantisation or predict consistency on other prompts. The Qwen4 replay option applies only to Qwen4.
