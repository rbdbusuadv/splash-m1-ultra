# Muse Glimmer 1.5 Q4_K_S v6 replay at 128K

The original engine matched the archived answer in **6/6 requests**. The experimental replay policy matched it in **12/12 requests** across two builds. With the same compiler and SDK, the experimental option took 23.87 seconds more per RAM hit and 23.73 seconds more on the SSD restore. Keep the default for latency-sensitive workloads.

## Results

All three runs used an M1 Ultra with 48 GPU cores and 64 GiB of unified memory, the [same 131,072 token IDs](../dev/benchmarks/muse_station.py), and 128 greedy output tokens with EOS ignored. The baseline is the [archived Q4_K_S v6 series](replay-128k-results.md#muse-q4_k_s-at-128k). Each series includes one cold prefill, four in-process repeats and one SSD restore after restarting the server. Times exclude weight loading and the restart itself.

| Policy | Cold prefill tokens/s | Cold generation tokens/s | Cold wall (s) | RAM median (s) | SSD wall (s) | Cold peak GiB |
|---|---:|---:|---:|---:|---:|---:|
| Default, 32 tokens recomputed | 215.95 | 50.35 | 609.522 | 2.886 | 3.217 | 19.79 |
| Experimental, 4,096 recomputed | 214.89 | 50.23 | 612.539 | 26.757 | 26.950 | 19.79 |
| Experimental, older SDK | 216.56 | 50.36 | 607.826 | 26.536 | 26.807 | 19.79 |

The first two rows use the same compiler and SDK. Median time to first token on a RAM hit changed from 0.313 to 24.177 seconds. After the four RAM hits, disk cache usage changed from 1,748.91 to 1,834.22 MiB. The new process read 1,779,761,152 bytes from disk to restore 126,976 tokens. All three series had zero swap-outs, Metal errors and capacity failures. See the [individual requests](muse-preserve-cold.csv).

This is a consistency check. One cold run per build cannot establish a speed improvement. The 128 output tokens are the beginning of a Python program. A byte match alone cannot establish whether the complete program would be correct or whether other prompts will match.

## What the switch does

Muse Glimmer with Accelerate processes at most 2,048 rows per command. For this 131,072-token prompt the cold run uses 64 commands. The usual last cache boundary is 131,040. Restoring there leaves only 32 prompt tokens to process.

The candidate keeps the cold run's normal final boundary and saves an earlier checkpoint. On a repeat it selects a command boundary at least one 2,048-token draft window before the final boundary. Subtracting 2,048 from 131,040 and rounding down to the previous 2,048-row boundary gives **126,976**. The server repeats two full commands, rebuilding the draft window from the prompt. This retains 96.875% of the prefix. The policy can reuse fewer tokens if the best checkpoint is missing. Short prompts without an eligible checkpoint run cold.

The option defaults to off. The engine checks for Glimmer, Accelerate, a 2,048-row command limit, BF16 KV, one request lane and full verification. It applies to greedy text only. Sampled chat, image and scoring requests retain the default cache policy. [Qwen4](qwen4-preserve-cold.md) has its own switch and uses its own 4,096-row stride. These results cover the exact Q4_K_S v6 profile below. The engine can accept other Glimmer weights, context limits, activation settings and draft row counts. Those configurations have not been validated here.

## Reproduce

Use the [standard test instructions](replay-128k.md#run-one-model-at-a-time) with the original Muse Glimmer 1.5 30B Uncensored Q4_K_S v6 target, BF16 activations, BF16 KV, eight draft rows, one request lane and a 524,288-token server limit. The client verifies the model basename and target identity against the archived profile. Start the isolated server with the following environment on both starts.

```sh
export SPLASH_MUSE_ACCELERATE=1
export SPLASH_MUSE_DRAFT_ROWS=8
export SPLASH_MUSE_REPLAY_COLD_CHUNK=1
```

Use `--weights original --kv-format bf16 --verify-rows all --max-concurrent-requests 1 --max-context 524288 --disable-ane --idle-release off --persistent-cache --max-cache-disk 32G --cache-dir "$TEST_CACHE"`. Begin with a new empty test directory. Check for the startup message `Muse: cold chunk replay enabled`. Run the following in a separate shell using the same loopback origin for both server instances.

```sh
python3 dev/benchmarks/replay_128k.py muse --run "$ORIGIN" --ssd --muse-cold-chunk
```

Restart when prompted, retaining the same test cache. Confirm the startup message again before continuing. The client requires a cold miss, four RAM hits and a disk hit from a new process. It checks the cached and recomputed token counts, the disk read counters and the digest of the original 128-token response. For a control, unset the Muse replay option, use another empty directory and omit `--muse-cold-chunk`. The default client checks agreement within that series. Compare the cold digest separately.

## Test coverage

The native checkpoint tests exercise both model strides, unavailable checkpoints, partial final commands, overlapping prefixes, the 128K prompt and the default path. Both focused native tests and all 32 station and replay client tests passed. The engine suite recorded 501 passes and 70 failures with the same failing test names as the preceding review. The broader CPU run passed 49 of 57 suites. Its eight failing suites also failed previously. These failures remain unresolved.

The primary comparison uses engines built with Apple Clang 21 and the macOS 27.2 SDK. A separate build of the same candidate used Apple Clang 17 and the 26.2 SDK for the native engine, with the same Metal libraries. Rebuilding both Metal libraries with the newer toolchain produced byte-identical files. Both executables passed the source identity check.
