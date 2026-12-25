# Qwen4 prepared projection check

Use a 48-core Apple7 M1 Ultra in an idle GPU reservation. Build from this
checkout. Set `ASSEMBLY` to the local Qwen4 Unbound oQ45 resolved assembly,
`GGUF_DIR` to the directory with both Qwen4 UD-Q4_K_M GGUF parts, and
`PRIVATE` to a private scratch directory outside the checkout.
The export contains real model weights. Keep those files local.

```sh
make -j4 build/engine-tests/q80-prepared build/engine-tests/gguf-prepared-projection build/host-step.metallib
python3 dev/tests/engine/export_prepared_weights.py "$ASSEMBLY" "$GGUF_DIR" "$PRIVATE/weights"
build/engine-tests/q80-prepared build/splash.metallib
build/engine-tests/gguf-prepared-projection build/splash.metallib check "$PRIVATE/weights"
```

The standalone Q8_0 test covers six original offset and guard cases. The
second test checks the dispatch sequence and BF16 output for synthetic and
real weights against the ordinary MMA path. It tests 1,024, 2,048 and 4,096
rows and checks the 4,095-row and one-byte-short fallbacks. An isolated
segment keeps the original offset and stride. The other columns serve as
guards. The two large GDN input segments end at column 12,288 in a 12,544
column output. The alpha/beta segment and padding remain outside the test.

After both checks pass, time the four real AF8G64 projections at 4,096 rows.

```sh
build/engine-tests/gguf-prepared-projection build/splash.metallib time "$PRIVATE/weights"
```

Each GPU command runs one complete projection on the same input and weights.
Preparation includes activation packing, weight expansion and multiplication
per segment. The test discards six warm-up pairs and alternates order for ten
timed pairs. The three reported statistics are the sixth, third and eighth
ordered samples. Multiply the difference of the median GPU milliseconds by
the call count per chunk (30, 10, 40 and 81 in output order) and by 32,
then divide by 1,000 to project seconds saved over 131,072 input tokens.
Check spread before including any gain. This extrapolation needs an
independent end-to-end comparison.

For an isolated same-binary comparison, set
`SPLASH_FORCE_ORDINARY_PREFILL=1` on the control process and remove it from
the candidate environment. The switch bypasses the unsplit Q8_0 and
AF8G64 prepared paths. It leaves Q4_K, split-K and decode unchanged.
Keep model settings identical. Use fresh processes and private cache
directories for each arm. Compare cold, RAM and restarted disk replay
using `dev/benchmarks/replay_128k.py`.
