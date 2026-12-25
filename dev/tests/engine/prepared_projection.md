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

## All target layers and teacher logits

Use a new directory for the all-layer weights. The exporter checks the
eligible segments against the model index. This mode needs only the
Unbound assembly. It covers all 40 target layers and the final mixer.

```sh
make -j4 build/engine-tests/gguf-prepared-projection build/engine-tests/teacher-logits build/host-step.metallib
python3 dev/tests/engine/export_prepared_weights.py --all-layers "$ASSEMBLY" "$PRIVATE/all"
build/engine-tests/gguf-prepared-projection build/splash.metallib all-layers "$PRIVATE/all"
```

For each teacher input set `NAME` to a unique input name, `END` to the
window endpoint and `IDS` to a
little-endian uint32 file with exactly `END + 1` token IDs. Keep the first
131,072 station IDs unchanged. Append token 464 from the reference program
as the final label. A window of `131072:64` prefills 131,008 tokens and
scores 65 rows, including the next-token prediction after the full prompt.
Use a fresh private output directory for each input.

```sh
set -eu
mkdir "$PRIVATE/$END-$NAME"
out="$PRIVATE/$END-$NAME"
for arm in A1 A2 B; do
  flag=1
  if [ "$arm" = B ]; then flag=0; fi
  SPLASH_FORCE_ORDINARY_PREFILL=$flag build/engine-tests/teacher-logits \
    build/splash.metallib "$ASSEMBLY" "$IDS" "$out/teacher" --window "$END:64" \
    --weights original --kv-format nvfp4 --state-format fp32 --activations bf16 \
    --expert-memory off --trace-af8g64 yes > "$out/$arm.log"
  mv "$out/teacher-$END.f32" "$out/$arm.f32"
  grep -E '^(trace|window) ' "$out/$arm.log"
  if [ "$arm" != A1 ]; then cmp "$out/A1.f32" "$out/$arm.f32"; fi
done
```

Check that the controls report zero
`gguf_af8g64_prepare` dispatches. For this assembly and full eligible tiles,
expect 211 per chunk in B. Check the reduction in ordinary dispatches
matches that count. The trace counts submissions during prefill only.
If the two controls disagree, investigate repeatability before interpreting
B. Any changed logit bit with matching controls fails the test.
