// Compare the production code conversion with the original staged conversion.
// Each thread reads a pair of unsigned codes, and a pair of six-bit coefficients.
#pragma clang fp reassociate(off)
#include "metal/kernels/common/gguf_column_tile.h"

kernel void qwen4_code_pairs(device uint2 *out [[buffer(0)]], constant uint &header [[buffer(1)]],
                             uint tid [[thread_position_in_grid]]) {
  const uint bits = (tid & 31u) | (((tid >> 5) & 31u) << 16);
  const float s = float(as_type<half>(ushort(header))) * float((tid >> 10) & 63u);
  const float m = -float(as_type<half>(ushort(header >> 16))) * float((tid >> 16) & 63u);
  const half2 baseline = staged_linear<FmtQ5K>(bits, s, m);
  const half2 candidate = column_k_pair(bits, s * 0x1p24f, m);
  out[tid] = uint2(as_type<uint>(baseline), as_type<uint>(candidate));
}
