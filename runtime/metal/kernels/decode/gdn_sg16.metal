// The GDN decode kernels of sixteen simdgroups a threadgroup (_sg16,
// GDN::decodeSimdgroups), gdn.metal's of eight: a library module of their
// own, so that gdn.metal's kernels, and the helpers they leave for the other
// modules' (gguf_sg::write_input), compile as they do without them.
#include "metal/kernels/common/gdn_decode.h"

#define GDN_DECODE_ENTRY(Name, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, W) \
  GDN_DECODE_STATES(GDN_DECODE_KERNEL, Name##_sg16, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, 16, W)
#define GDN_DECODE_TABLE_ENTRY(Name, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, Layout, W) \
  GDN_DECODE_STATES(GDN_DECODE_TABLE_KERNEL, Name##_sg16, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, 16, \
                    Layout, W)
GDN_DECODE_SHAPES(GDN_DECODE_ENTRY, GDN_DECODE_TABLE_ENTRY)

// The 48-core Apple7 comparison: only Qwen4-35B's one-lane, narrow
// Table16F decode with float norms and state. Keep Table16F's four rows
// in flight and the same per-row reductions as its eight-simdgroup entry.
GDN_DECODE_TABLE_KERNEL(verify_gdn_fused_table16f_vh32_f32_sg16, 16, 32, 128, 8192, 12544,
                        SPLASH_GDN_NARROW_ROWS, gguf_sg::Table16F, float, float, 16)

#undef GDN_DECODE_ENTRY
#undef GDN_DECODE_TABLE_ENTRY
#undef GDN_DECODE_SHAPES
#undef GDN_DECODE_STATES
#undef GDN_DECODE_KERNEL
#undef GDN_DECODE_TABLE_KERNEL
#undef GDN_DECODE_BODY
#undef GDN_DECODE_THREADS
#undef GDN_DECODE_BUFFERS
