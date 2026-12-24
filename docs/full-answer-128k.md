# Qwen4 and Nano full answers at 128K

All five programs passed their own tests and matched the independent reference for every complete report and all 71 station totals. Each model reproduced its own cold reply on every supported replay path. We graded the programs separately, so different implementations could also have passed. This covers one station prompt per model.

| Model | Source | Reused input tokens | Output tokens | Full reply time | Program tests | Records matched | Stations matched |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen4 | Cold | 0 | 1,699 | 110.80 s | 2/2 | 4,324/4,324 | 71/71 |
| Qwen4 | RAM | 126,976 | 1,699 | 14.54 s | 2/2 | 4,324/4,324 | 71/71 |
| Qwen4 | SSD after restart | 126,976 | 1,699 | 15.02 s | 2/2 | 4,324/4,324 | 71/71 |
| Nano | Cold | 0 | 1,312 | 200.91 s | 4/4 | 5,741/5,741 | 71/71 |
| Nano | RAM | 131,040 | 1,312 | 29.16 s | 4/4 | 5,741/5,741 | 71/71 |

## What the programs did

### Qwen4

All three replies were byte-identical and finished naturally. The Python program matched the [earlier reviewed program](qwen4-preserve-cold.md#complete-program-check). Allowing the explanation after the code fence increased the reply from 1,509 to 1,699 tokens. The example uses three reports. We passed the entire prompt body to the supplied parser and analysis functions and verified all 4,324 complete records. Morning and afternoon totals were 1,809,799 and 1,396,658 units, for **3,206,457 units** overall. The program handled a one-unit change to the first report correctly.

### Mistral 5 Nano

The cold and RAM replies were byte-identical and finished naturally. Each supplied a class for processing individual reports and four tests. The main routine runs the tests. We called the class on every line and verified the means, minima, maxima and sums for both periods at all 71 stations. Summing its station results gave 2,404,667 morning units and 1,854,148 afternoon units, or **4,258,815 units** overall. The anomaly counts matched a separate calculation at one and two population standard deviations. Changing the first record by one unit changed the correct station total by one.

The input ends with an incomplete `Report 5741:` line. Nano's parser raises `ValueError` on that line before modifying its data. Our test caught the exception and confirmed that all 5,741 complete reports remained intact. A caller that passes the whole input line by line must handle the exception. Qwen4 skips its incomplete line automatically.

## How to repeat the check

1. Use the [Qwen4](../dev/benchmarks/qwen4_128k.py) or [Nano](../dev/benchmarks/nano_station.py) station prompt. Verify the archived input digest and submit the 131,072 token IDs unchanged. Both prompts ask for a Python program with comments and tests. The tokenizers fit different numbers of complete reports.
2. Start an isolated server with an empty cache. For Qwen4 Unbound oQ45 use the [cold chunk setting](qwen4-preserve-cold.md), 512K capacity, NVFP4 KV, full DFlash2 verification, exact cached states and persistent storage. For Mistral 5 Nano Unbound MXFP4_MOE use 256K capacity, FP8 KV, direct decoding and the benchmark's separate warm-up.
3. Use temperature zero, a 4,096-token output ceiling and normal end-of-sequence handling. Allow the reply to continue past the closing code fence. Use a fresh cache salt per model and retain it across requests. Run one uncached request and one RAM repeat. For Qwen4, restart the server with its saved cache and repeat once more.
4. Confirm the cache source and token counts from both request usage and server counters. Require the restarted server to read the saved state from disk. Qwen4 read 1,448,411,136 bytes and recomputed 4,096 input tokens. Nano has RAM replay only and recomputed 32.
5. Review each answer before running any code in isolation. Run the program's tests and check its analysis against an independent reading of the data. Count complete reports only. Each input ends partway through another report. For report number `i`, the expected station is `i % 71`, morning units are `(37 * i) % 839` and afternoon units are `(53 * i) % 647`. Cross-check the station sums separately.

The times measure complete requests on a 48-core M1 Ultra with 64 GiB of memory. They exclude server startup, model loading and restart time. Each row is one observation. The [128-token speed benchmark](../README.md#128k-context) and [byte-for-byte replay check](replay-128k.md) answer different questions.
