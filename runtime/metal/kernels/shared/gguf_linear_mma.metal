// GGUF quantized GEMMs for Apple7/8 (M1/M2) on simdgroup MMAs (kernels/common/gguf_mma_tile.h): the bindings,
// grids and outputs of the staged kernels of gguf_linear.metal, which run MPP matmul2d there. Decode tiles hold 8, 16
// or 32 rows (and 24, for prefill chunks of 17 to 24 rows) in two simdgroups of 32 columns, each over its own stage;
// prefill chunks of more than 32 rows run 64-row tiles of four simdgroups over a shared stage.
#pragma clang fp reassociate(off)
#include "metal/kernels/common/gguf_mma_tile.h"

using namespace gguf_mma;

// The decode kernels: grid (column tiles, K partitions), two simdgroups, as gguf_decode.
template <class F, ushort Rows, GgufEpilogue Ep, class Out>
kernel void gguf_decode_mma(device bfloat *input [[buffer(0)]], device uchar *w0 [[buffer(1)]], device uchar *w1 [[buffer(2)]],
                            device uchar *meta [[buffer(3)]], device Out *output [[buffer(4)]],
                            device coherent(device) float *partials [[buffer(5)]], device atomic_uint *counters [[buffer(6)]],
                            device bfloat *aux [[buffer(7)]], constant GgufDecodeParams &p [[buffer(8)]],
                            uint2 group [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],
                            uint simd_group [[simdgroup_index_in_threadgroup]]) {
  constexpr uint FM = Rows / 8;
  threadgroup half2 tl[F::Kind == QuantCodebook ? kQuantPairTableEntries : 1];
  const uint thread_index = simd_group * 32 + simd_lane;
  quant_pair_table<F>(tl, thread_index, GGUF_STAGED_THREADS);
  threadgroup half stage[GGUF_TILE_COLUMNS * kStride];
  threadgroup uint arrival;
  const uint per = p.input_size / kStep / p.splits, origin = group.x * GGUF_TILE_COLUMNS + simd_group * kColumns,
             column0 = p.out_offset + origin;
  float2 acc[FN][FM];
  zero(acc);
  accumulate<F, FM>(input, w0, w1, meta, p.input_size, origin, stage + simd_group * kSimdgroupStage, tl, simd_lane,
                    group.y * per, (group.y + 1) * per, acc);
  store_sums<Rows>(acc, sgmatrix::lane_map(simd_lane), p.splits, group.y, partials,
                   counters + p.out_offset / GGUF_TILE_COLUMNS + group.x, p.out_stride, column0, thread_index, &arrival,
                   [&](uint row, uint column, float v) {
                     const ulong o = ulong(row) * p.out_stride + column0 + column;
                     if constexpr (Ep == EpResidual) v += float(aux[o]);
                     if constexpr (Ep == EpUpWithGate) v = float(bfloat(v)) * splash_silu(float(aux[o]));
                     output[o] = Out(v);
                   });
}
template <class Out>
using GgufDecodeMmaKernel = void(device bfloat *, device uchar *, device uchar *, device uchar *, device Out *,
                                 device coherent(device) float *, device atomic_uint *, device bfloat *,
                                 constant GgufDecodeParams &, uint2, uint, uint);
#define GGUF_DECODE_MMA(F, f, R, ep, Ep, Out)                                                                    \
  template [[host_name("gguf_decode_mma_" #f "_m" #R "_" #ep)]] kernel GgufDecodeMmaKernel<Out>                 \
      gguf_decode_mma<F, R, Ep, Out>;
#define GGUF_DECODE_MMA_ROWS(F, f, ep, Ep, Out)                                                                   \
  GGUF_DECODE_MMA(F, f, 8, ep, Ep, Out) GGUF_DECODE_MMA(F, f, 16, ep, Ep, Out) GGUF_DECODE_MMA(F, f, 24, ep, Ep, Out) \
  GGUF_DECODE_MMA(F, f, 32, ep, Ep, Out)
#define GGUF_DECODE_MMA_FORMAT(F, f)                                                                           \
  GGUF_DECODE_MMA_ROWS(F, f, a, EpNone, bfloat) GGUF_DECODE_MMA_ROWS(F, f, a_f32, EpNone, float)               \
  GGUF_DECODE_MMA_ROWS(F, f, r, EpResidual, bfloat) GGUF_DECODE_MMA_ROWS(F, f, g, EpUpWithGate, bfloat)
QUANT_FORMATS(GGUF_DECODE_MMA_FORMAT)
#undef GGUF_DECODE_MMA_FORMAT
#undef GGUF_DECODE_MMA_ROWS
#undef GGUF_DECODE_MMA

// Fused projections: up to three column segments of any formats in one dispatch, as gguf_decode_fused_m*. The
// segments' formats are function constants 0-2, each once in ascending order and the last repeated
// (ops::Linear::addGgufStaged, CommandGraph::specialize), so a pipeline compiles only their paths; a segment picks
// its own among them by p.fmt.
constant uint kMmaFusedFormat0 [[function_constant(0)]];
constant uint kMmaFusedFormat1 [[function_constant(1)]];
constant uint kMmaFusedFormat2 [[function_constant(2)]];
#define GGUF_SEGMENT(i, w0, w1, m) device uchar *w0 [[buffer(i)]], device uchar *w1 [[buffer(i + 1)]], device uchar *m [[buffer(i + 2)]]
#define GGUF_DECODE_MMA_FUSED(R)                                                                                   \
  kernel void gguf_decode_mma_fused_m##R(device bfloat *input [[buffer(0)]], GGUF_SEGMENT(1, w0a, w1a, ma),      \
                                         GGUF_SEGMENT(4, w0b, w1b, mb), GGUF_SEGMENT(7, w0c, w1c, mc),            \
                                         device bfloat *output [[buffer(10)]],                                    \
                                         device coherent(device) float *partials [[buffer(11)]],                  \
                                         device atomic_uint *counters [[buffer(12)]],                             \
                                         constant GgufDecodeFusedParams &p [[buffer(13)]],                        \
                                         uint2 group [[threadgroup_position_in_grid]],                            \
                                         uint simd_lane [[thread_index_in_simdgroup]],                            \
                                         uint simd_group [[simdgroup_index_in_threadgroup]]) {                    \
    threadgroup half stage[GGUF_TILE_COLUMNS * kStride]; threadgroup half2 tl[kQuantPairTableEntries];            \
    threadgroup uint arrival;                                                                                     \
    const uint t0 = p.cols[0] / GGUF_TILE_COLUMNS, t1 = t0 + p.cols[1] / GGUF_TILE_COLUMNS;                        \
    const uint s = group.x < t0 ? 0 : group.x < t1 ? 1 : 2;                                                       \
    device uchar *w0 = s == 0 ? w0a : s == 1 ? w0b : w0c;                                                         \
    device uchar *w1 = s == 0 ? w1a : s == 1 ? w1b : w1c;                                                         \
    device uchar *meta = s == 0 ? ma : s == 1 ? mb : mc;                                                          \
    const uint local = group.x - (s == 0 ? 0 : s == 1 ? t0 : t1), per = p.input_size / kStep / p.splits;          \
    const uint origin = local * GGUF_TILE_COLUMNS + simd_group * kColumns, column0 = p.offset[s] + origin;         \
    const uint thread_index = simd_group * 32 + simd_lane;                                                        \
    float2 acc[FN][R / 8];                                                                                        \
    zero(acc);                                                                                                    \
    const uint3 formats(kMmaFusedFormat0, kMmaFusedFormat1, kMmaFusedFormat2);                                    \
    accumulate_any<R / 8>(p.fmt[s], formats, input, w0, w1, meta, p.input_size, origin,                         \
                          stage + simd_group * kSimdgroupStage, tl, thread_index, GGUF_STAGED_THREADS, simd_lane,  \
                          group.y * per, (group.y + 1) * per, acc);                                               \
    store_sums<R>(acc, sgmatrix::lane_map(simd_lane), p.splits, group.y, partials,                                \
                  counters + p.offset[s] / GGUF_TILE_COLUMNS + local, p.out_stride, column0, thread_index, &arrival, \
                  [&](uint row, uint column, float v) { output[ulong(row) * p.out_stride + column0 + column] = bfloat(v); }); \
  }
GGUF_DECODE_MMA_FUSED(8) GGUF_DECODE_MMA_FUSED(16) GGUF_DECODE_MMA_FUSED(24) GGUF_DECODE_MMA_FUSED(32)
#undef GGUF_DECODE_MMA_FUSED
#undef GGUF_SEGMENT

// The prefill kernels: grid (64-row tiles of the chunk, column tiles of the segment), four simdgroups; the residual
// and gate kernels read aux at buffer 5, the plain one binds none (as gguf_prefill_*).
template <class F, GgufEpilogue Ep, class Out = bfloat>
inline void gguf_prefill_mma(device bfloat *input, device uchar *w0, device uchar *w1, device uchar *meta,
                             device Out *output, device bfloat *aux, constant GgufPrefillParams &p, uint2 group,
                             uint simd_lane, uint simd_group, threadgroup half *stage, threadgroup half2 *tl) {
  quant_pair_table<F>(tl, simd_group * 32 + simd_lane, kPrefillThreads);
  const uint stride = p.out_stride;
  const uint first = group.x * kPrefillRows, rows = p.rows > first ? p.rows - first : 0;
  const uint origin = group.y * GGUF_TILE_COLUMNS;
  prefill_tile<F>(input + ulong(first) * p.input_size, w0, w1, meta, p.input_size, origin, rows, stage, tl, simd_lane,
                  simd_group, [&](uint row, uint column, float v) {
                    const ulong o = ulong(first + row) * stride + p.out_offset + origin + column;
                    output[o] = gguf_epilogue<Ep, Out>(v, aux, o);
                  });
}
#define GGUF_PREFILL_MMA_BUFFERS(Out)                                                                              \
  device bfloat *input [[buffer(0)]], device uchar *w0 [[buffer(1)]], device uchar *w1 [[buffer(2)]],             \
      device uchar *meta [[buffer(3)]], device Out *output [[buffer(4)]]
#define GGUF_PREFILL_MMA_THREAD                                                                                    \
  uint2 group [[threadgroup_position_in_grid]], uint simd_lane [[thread_index_in_simdgroup]],                      \
      uint simd_group [[simdgroup_index_in_threadgroup]]
#define GGUF_PREFILL_MMA_TABLES(F)                                                                                 \
  threadgroup half2 tl[F::Kind == QuantCodebook ? kQuantPairTableEntries : 1];                                     \
  threadgroup half stage[2 * kPrefillStage]
// Full Q4_K prompt tiles on the 48-core M1 Ultra. Each lane stages the four
// half2 pairs of a chunk together (8*c + 2*j). The consumer takes chunk
// fn/2 and walks j, keeping the original MMA order and fp32 accumulation.
// Issue activation reads before staging, and fetch a new 256-weight header
// with its first payload instead of waiting for the next iteration.
template <GgufEpilogue Ep>
inline void q4k_full_tile(device bfloat *input, device uchar *w0, device uchar *w1, device uchar *meta,
                          device bfloat *output, device bfloat *aux, constant GgufPrefillParams &p,
                          uint2 group, uint lane, uint sg, threadgroup half *stage, threadgroup half2 *tl) {
  using F = FmtQ4K;
  static_assert(QUANT_TILE_ROWS == GGUF_TILE_COLUMNS);
  constexpr uint FM = kPrefillSimdgroupRows / 8;
  const uint steps = p.input_size / kStep;
  const uint row = group.x * kPrefillRows + (sg >> 1) * kPrefillSimdgroupRows;
  const uint col = p.out_offset + group.y * GGUF_TILE_COLUMNS + (sg & 1) * kColumns;
  const uint column = (sg & 1) * kColumns + lane;
  const auto l = sgmatrix::lane_map(lane);
  const uint offset = (sg & 1) * kSimdgroupStage + l.fm * kStride + 4 * l.fn;
  input += ulong(row) * p.input_size;
  w0 += (ulong(group.y) * steps * QUANT_TILE_ROWS + column) * F::P0;
  meta += (ulong(group.y) * (steps / F::MetaGroups) * QUANT_TILE_ROWS + column) * F::MetaBytes;
  float2 acc[FN][FM];
  zero(acc);
  F::Payload packed;
  F::Meta hdr;
  if (sg < 2) {
    packed = F::load(w0, w1);
    hdr = F::loadMeta(meta);
  }
  for (uint step = 0; step < steps; ++step) {
    uint2 v[FM][2];
    load_inputs<FM>(input, p.input_size, step * kStep, l, v);
    threadgroup half *buffer = stage + (step & 1) * kPrefillStage;
    if (sg < 2) {
      threadgroup half *dst = buffer + column * kStride;
      dequant32_chunks<F>(packed, hdr, ushort(step % F::MetaGroups), tl, [&](ushort c, half4 lo, half4 hi) {
#pragma unroll
        for (ushort j = 0; j < 4; ++j)
          *reinterpret_cast<threadgroup half2 *>(dst + 8 * c + 2 * j) = half2(lo[j], hi[j]);
      });
      if (step + 1 < steps) {
        packed = F::load(plane_group(w0, step + 1, F::P0), w1);
        if ((step + 1) % F::MetaGroups == 0)
          hdr = F::loadMeta(plane_group(meta, (step + 1) / F::MetaGroups, F::MetaBytes));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mma_group<FM>(v, [&](uint i, uint j) {
      return *reinterpret_cast<threadgroup const half2 *>(buffer + offset + 8 * i * kStride + 2 * j);
    }, acc);
  }
  elements(acc, l, [&](uint r, uint c, float value) {
    const ulong index = ulong(row + r) * p.out_stride + col + c;
    output[index] = gguf_epilogue<Ep>(value, aux, index);
  });
}

kernel void gguf_prefill_mma_q4k_full_a(GGUF_PREFILL_MMA_BUFFERS(bfloat),
                                        constant GgufPrefillParams &p [[buffer(5)]], GGUF_PREFILL_MMA_THREAD) {
  GGUF_PREFILL_MMA_TABLES(FmtQ4K);
  q4k_full_tile<EpNone>(input, w0, w1, meta, output, nullptr, p, group, simd_lane, simd_group, stage, tl);
}
kernel void gguf_prefill_mma_q4k_full_g(GGUF_PREFILL_MMA_BUFFERS(bfloat), device bfloat *aux [[buffer(5)]],
                                        constant GgufPrefillParams &p [[buffer(6)]], GGUF_PREFILL_MMA_THREAD) {
  GGUF_PREFILL_MMA_TABLES(FmtQ4K);
  q4k_full_tile<EpUpWithGate>(input, w0, w1, meta, output, aux, p, group, simd_lane, simd_group, stage, tl);
}

// Inputs in the K order of Apple's 8x8 matrix tiles.
kernel void muse_cpu_input(device const bfloat *input [[buffer(0)]], device float2 *dest [[buffer(1)]],
                   constant GgufPrefillParams &p [[buffer(2)]], uint2 group [[threadgroup_position_in_grid]],
                   uint lane [[thread_index_in_threadgroup]]) {
  uint pos=group.y*p.input_size+group.x*256+lane/4*32;
  uint c=lane%4;
  auto lo=*reinterpret_cast<device const bfloat4 *>(input+pos+c*4);
  auto hi=*reinterpret_cast<device const bfloat4 *>(input+pos+c*4+16);
#pragma unroll
  for(uint j=0;j<4;++j)dest[pos/2+j*4+c]=float2(float(lo[j]),float(hi[j]));
}
kernel void muse_cpu_weights(device uchar *weights [[buffer(0)]], device uchar *meta [[buffer(1)]],
                   device float2 *dest [[buffer(2)]], constant GgufPrefillParams &p [[buffer(3)]],
                   uint2 group [[threadgroup_position_in_grid]], uint col [[thread_index_in_threadgroup]]) {
  using F=FmtQ4K;
  threadgroup half2 tl[1];
  const uint block=group.y*(p.input_size/32)+group.x;
  const uint pos=(group.y*64+col)*(p.input_size/2)+group.x*16;
  const auto raw=F::load(weights+(block*64+col)*F::P0,nullptr);
  const auto hdr=F::loadMeta(meta + (block / F::MetaGroups * 64 + col) * F::MetaBytes);
  dequant32_chunks<F>(raw,hdr,ushort(group.x%F::MetaGroups),tl,[&](ushort c, half4 lo, half4 hi){
#pragma unroll
    for(uint j=0;j<4;++j)dest[pos+j*4+c]=float2(float(lo[j]),float(hi[j]));
  });
}
kernel void muse_cpu_output(device const float *input [[buffer(0)]], device bfloat *output [[buffer(1)]],
                   device const bfloat *aux [[buffer(2)]], constant GgufPrefillParams &p [[buffer(3)]],
                   uint2 at [[thread_position_in_grid]]) {
  const uint index=at.y*p.out_stride+p.out_offset+at.x;
  float v=input[at.y*p.input_size+at.x];
  output[index] = p.rows ? gguf_epilogue<EpUpWithGate>(v,aux,index) : bfloat(v);
}

// A 32-row input block is shared by all its column tiles. Widen each
// bfloat exactly once, using the original load_inputs lane map. A float4
// contains two rows at two successive MMA steps. The second pair of
// steps follows the first by 4 fragments x 32 lanes.
kernel void gguf_q4k_activations(device const bfloat *src [[buffer(0)]], device float4 *tiles [[buffer(1)]],
                                 constant GgufPrefillParams &p [[buffer(2)]],
                                 uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                                 uint r [[simdgroup_index_in_threadgroup]]) {
  uint2 v[1][2];
  const uint row = group.y * 32 + 8 * r;
  load_inputs<1>(src + ulong(row) * p.input_size, p.input_size, group.x * kStep, sgmatrix::lane_map(lane), v);
  const uint offset = (group.y * (p.input_size / kStep) + group.x) * 256 + 32 * r + lane;
#pragma unroll
  for (uint j = 0; j < 4; j += 2) {
    tiles[offset + (j / 2) * 128] = float4(bf16_at(v[0][0], j), bf16_at(v[0][1], j),
                                            bf16_at(v[0][0], j + 1), bf16_at(v[0][1], j + 1));
  }
}

// Expand one 64-column tile of 32 inputs (Q4_K, Q8_0 or AF8G64). Each uint2
// holds the half2 weights for the same two steps as one activation
// float4. All row tiles consume these weights before scratch is reused.
template <class F>
kernel void gguf_prepare(device uchar *weights [[buffer(0)]], device uchar *meta [[buffer(1)]],
                             device uint2 *tiles [[buffer(2)]], constant GgufPrefillParams &p [[buffer(3)]],
                             uint2 group [[threadgroup_position_in_grid]],
                             uint column [[thread_index_in_threadgroup]]) {
  threadgroup half2 tl[1];
  const uint steps = p.input_size / kStep;
  const uint block = group.y * steps + group.x;
  const auto raw = F::load(weights + (block * GGUF_TILE_COLUMNS + column) * F::P0, nullptr);
  const auto hdr = F::loadMeta(meta + (block / F::MetaGroups * GGUF_TILE_COLUMNS + column) * F::MetaBytes);
  dequant32_chunks<F>(raw, hdr, ushort(group.x % F::MetaGroups), tl, [&](ushort c, half4 lo, half4 hi) {
    const half4 a(lo.x, hi.x, lo.y, hi.y), b(lo.z, hi.z, lo.w, hi.w);
    const uint address = block * 512 + (column / 8) * 32 + c * 8 + column % 8;
    tiles[address] = as_type<uint2>(a);
    tiles[address + 256] = as_type<uint2>(b);
  });
}

using PrepareGgufTile = void(device uchar *, device uchar *, device uint2 *, constant GgufPrefillParams &, uint2, uint);
template [[host_name("gguf_q4k_prepare")]] kernel PrepareGgufTile gguf_prepare<FmtQ4K>;
template [[host_name("gguf_q80_prepare")]] kernel PrepareGgufTile gguf_prepare<FmtQ80>;
template [[host_name("gguf_af8g64_prepare")]] kernel PrepareGgufTile gguf_prepare<FmtAF8G64>;

template <GgufEpilogue Ep>
inline void q4k_prepared_tile(device const float4 *input, device const uint2 *weights, device bfloat *output,
                              device bfloat *aux, constant GgufPrefillParams &p, uint2 group, uint lane, uint sg) {
  constexpr uint FM = kPrefillSimdgroupRows / 8;
  const uint steps = p.input_size / kStep;
  // The grid visits four adjacent column tiles per row tile.
  group = uint2(group.x / 4, group.y * 4 + (group.x & 3));
  const uint row = group.x * kPrefillRows + (sg >> 1) * kPrefillSimdgroupRows;
  const uint col = p.out_offset + group.y * GGUF_TILE_COLUMNS + (sg & 1) * kColumns;
  const auto l = sgmatrix::lane_map(lane);
  input += ulong(row) * (p.input_size / 4) + lane;
  weights += group.y * steps * 512 + (sg & 1) * 128 + (l.fn / 2) * 8 + l.fm;
  float2 acc[FN][FM];
  zero(acc);
  // Process 16 inputs per iteration. Pair the iterations without
  // changing the four MMA steps or their FP32 accumulation order.
#pragma unroll 2
  for (uint step = 0; step < steps * 2; ++step) {
    float4 v[FM];
    uint2 a[FN];
#pragma unroll
    for (uint r = 0; r < FM; ++r) v[r] = input[step * 128 + r * 32];
#pragma unroll
    for (uint i = 0; i < FN; ++i) a[i] = weights[step * 256 + 32 * i];
#pragma unroll
    for (uint j = 0; j < 2; ++j) {
      simdgroup_half8x8 m[FN];
#pragma unroll
      for (uint i = 0; i < FN; ++i) sgmatrix::te(m[i]) = as_type<half2>(a[i][j]);
#pragma unroll
      for (uint r = 0; r < FM; ++r) {
        simdgroup_float8x8 b;
        sgmatrix::te(b) = j ? v[r].zw : v[r].xy;
#pragma unroll
        for (uint i = 0; i < FN; ++i) {
          simdgroup_float8x8 c, d;
          sgmatrix::te(c) = acc[i][r];
          simdgroup_multiply_accumulate(d, m[i], b, c);
          acc[i][r] = sgmatrix::te(d);
        }
      }
    }
  }
  elements(acc, l, [&](uint r, uint c, float value) {
    const ulong index = ulong(row + r) * p.out_stride + col + c;
    output[index] = gguf_epilogue<Ep>(value, aux, index);
  });
}

kernel void gguf_q4k_prepared_a(device const float4 *input [[buffer(0)]], device const uint2 *weights [[buffer(1)]],
                                device bfloat *output [[buffer(2)]], constant GgufPrefillParams &p [[buffer(3)]],
                                GGUF_PREFILL_MMA_THREAD) {
  q4k_prepared_tile<EpNone>(input, weights, output, nullptr, p, group, simd_lane, simd_group);
}

kernel void gguf_q4k_prepared_g(device const float4 *input [[buffer(0)]], device const uint2 *weights [[buffer(1)]],
                                device bfloat *output [[buffer(2)]], device bfloat *aux [[buffer(3)]],
                                constant GgufPrefillParams &p [[buffer(4)]], GGUF_PREFILL_MMA_THREAD) {
  q4k_prepared_tile<EpUpWithGate>(input, weights, output, aux, p, group, simd_lane, simd_group);
}

#define GGUF_PREFILL_MMA(F, f, suffix, Out)                                                                        \
  kernel void gguf_prefill_mma_##f##_##suffix(GGUF_PREFILL_MMA_BUFFERS(Out),                                       \
                                              constant GgufPrefillParams &p [[buffer(5)]],                         \
                                              GGUF_PREFILL_MMA_THREAD) {                                           \
    GGUF_PREFILL_MMA_TABLES(F);                                                                                    \
    gguf_prefill_mma<F, EpNone, Out>(input, w0, w1, meta, output, nullptr, p, group, simd_lane, simd_group, stage, \
                                     tl);                                                                          \
  }
#define GGUF_PREFILL_MMA_EPILOGUE(F, f, ep, Ep)                                                                    \
  kernel void gguf_prefill_mma_##f##_##ep(GGUF_PREFILL_MMA_BUFFERS(bfloat), device bfloat *aux [[buffer(5)]],      \
                                          constant GgufPrefillParams &p [[buffer(6)]], GGUF_PREFILL_MMA_THREAD) {  \
    GGUF_PREFILL_MMA_TABLES(F);                                                                                    \
    gguf_prefill_mma<F, Ep>(input, w0, w1, meta, output, aux, p, group, simd_lane, simd_group, stage, tl);         \
  }
#define GGUF_PREFILL_MMA_FORMAT(F, f)                                                                              \
  GGUF_PREFILL_MMA(F, f, a, bfloat) GGUF_PREFILL_MMA(F, f, a_f32, float)                                           \
      GGUF_PREFILL_MMA_EPILOGUE(F, f, r, EpResidual) GGUF_PREFILL_MMA_EPILOGUE(F, f, g, EpUpWithGate)
QUANT_FORMATS(GGUF_PREFILL_MMA_FORMAT)
#undef GGUF_PREFILL_MMA_FORMAT

// The residual kernels over a view of the leading inputs of wider weight rows, for the Neural Engine FFN split's down
// projection, one per format: the planes advance past the groups and meta units the view leaves unread in the rows of
// the plane tiles before the column tile, as gguf_prefill_*_r_leading_inputs does for the MPP tile.
#define GGUF_PREFILL_MMA_LEADING_INPUTS(F, f)                                                                      \
  kernel void gguf_prefill_mma_##f##_r_leading_inputs(GGUF_PREFILL_MMA_BUFFERS(bfloat),                            \
                                                      device bfloat *aux [[buffer(5)]],                            \
                                                      constant GgufPrefillLeadingParams &leading [[buffer(6)]],    \
                                                      GGUF_PREFILL_MMA_THREAD) {                                   \
    GGUF_PREFILL_MMA_TABLES(F);                                                                                    \
    constant GgufPrefillParams &p = leading.prefill;                                                               \
    const ulong before = ulong(group.y * GGUF_TILE_COLUMNS / QUANT_TILE_ROWS) * QUANT_TILE_ROWS;                   \
    const uint groups = p.input_size / 32, plane_groups = leading.plane_input_size / 32;                           \
    const ulong unread = before * (plane_groups - groups),                                                         \
                unread_units = before * (plane_groups / F::MetaGroups - groups / F::MetaGroups);                   \
    gguf_prefill_mma<F, EpResidual>(input, w0 + unread * F::P0, w1 + unread * F::P1,                               \
                                    meta + unread_units * F::MetaBytes, output, aux, p, group, simd_lane,          \
                                    simd_group, stage, tl);                                                        \
  }                                                                                                                \
  kernel void gguf_prefill_mma_##f##_a_leading_inputs(GGUF_PREFILL_MMA_BUFFERS(bfloat),                            \
                                                      constant GgufPrefillLeadingParams &leading [[buffer(5)]],    \
                                                      GGUF_PREFILL_MMA_THREAD) {                                   \
    GGUF_PREFILL_MMA_TABLES(F);                                                                                    \
    constant GgufPrefillParams &p = leading.prefill;                                                               \
    const ulong before = ulong(group.y * GGUF_TILE_COLUMNS / QUANT_TILE_ROWS) * QUANT_TILE_ROWS;                   \
    const uint groups = p.input_size / 32, plane_groups = leading.plane_input_size / 32;                           \
    const ulong unread = before * (plane_groups - groups),                                                         \
                unread_units = before * (plane_groups / F::MetaGroups - groups / F::MetaGroups);                   \
    gguf_prefill_mma<F, EpNone>(input, w0 + unread * F::P0, w1 + unread * F::P1,                                   \
                                meta + unread_units * F::MetaBytes, output, nullptr, p, group, simd_lane,          \
                                simd_group, stage, tl);                                                            \
  }
QUANT_FORMATS(GGUF_PREFILL_MMA_LEADING_INPUTS)
#undef GGUF_PREFILL_MMA_LEADING_INPUTS

// Four-way Qwen4 8192 -> 256 projection. Keep inputs in BF16 while
// arranging each pair of rows for two consecutive MMA instructions.
// Widening here would double both the scratch size and the store traffic.
kernel void gguf_q80_split_inputs(device const bfloat *src [[buffer(0)]], device uint2 *tiles [[buffer(1)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]], uint r [[simdgroup_index_in_threadgroup]]) {
  constexpr uint K = 8192;
  uint2 v[1][2];
  const uint row = group.y * 32 + 8 * r;
  load_inputs<1>(src + row * K, K, group.x * kStep, sgmatrix::lane_map(lane), v);
  const uint offset = (group.y * (K / kStep) + group.x) * 256 + 32 * r + lane;
  tiles[offset] = uint2(v[0][0].x, v[0][1].x);
  tiles[offset + 128] = uint2(v[0][0].y, v[0][1].y);
}

// Same split and partial layout as prefill_tile_split for four fully live
// 2048-input partitions. A separate reduce pass replaces device-scope
// fences and atomic arrivals. No counter state is read or modified here.
kernel void gguf_q80_split_matrix(device const uint2 *input [[buffer(0)]], device const uint2 *weights [[buffer(1)]],
                                  device float *partials [[buffer(2)]], uint3 group [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint FM = kPrefillSimdgroupRows / 8, K = 8192, splits = 4;
  constexpr uint tile = kPrefillRows * GGUF_TILE_COLUMNS, per = K / (16 * splits);
  const uint row = (sg >> 1) * kPrefillSimdgroupRows, col = (sg & 1) * kColumns;
  const uint t = group.x * 4 + group.y;
  const auto l = sgmatrix::lane_map(lane);
  input += (group.x * kPrefillRows + row) * (K / 4) + group.z * per * 128 + lane;
  weights += (group.y * splits + group.z) * per * 256 + (sg & 1) * 128 + (l.fn / 2) * 8 + l.fm;
  float2 acc[FN][FM];
  zero(acc);
#pragma unroll 2
  for (uint step = 0; step < per; ++step) {
    uint2 v[FM], a[FN];
#pragma unroll
    for (uint r = 0; r < FM; ++r) v[r] = input[step * 128 + r * 32];
#pragma unroll
    for (uint i = 0; i < FN; ++i) a[i] = weights[step * 256 + 32 * i];
#pragma unroll
    for (uint j = 0; j < 2; ++j) {
      simdgroup_half8x8 m[FN];
#pragma unroll
      for (uint i = 0; i < FN; ++i) sgmatrix::te(m[i]) = as_type<half2>(a[i][j]);
#pragma unroll
      for (uint r = 0; r < FM; ++r) {
        simdgroup_float8x8 b;
        sgmatrix::te(b) = as_type<float2>(j ? v[r] & 0xffff0000u : v[r] << 16);
#pragma unroll
        for (uint i = 0; i < FN; ++i) {
          simdgroup_float8x8 c, d;
          sgmatrix::te(c) = acc[i][r];
          simdgroup_multiply_accumulate(d, m[i], b, c);
          acc[i][r] = sgmatrix::te(d);
        }
      }
    }
  }
  partials += (t * splits + group.z) * tile + row * GGUF_TILE_COLUMNS + col;
  elements(acc, l, [&](uint r, uint c, float value) { partials[r * GGUF_TILE_COLUMNS + c] = value; });
}

// Each thread reads four adjacent output columns from every partition.
// Preserve split_sum's initial zero, addition order and one BF16 rounding.
kernel void gguf_q80_split_reduce(device const float4 *partials [[buffer(0)]], device bfloat4 *output [[buffer(1)]],
                                  uint2 pos [[thread_position_in_grid]]) {
#pragma clang fp reassociate(off)
  constexpr uint width = GGUF_TILE_COLUMNS / 4, tile = kPrefillRows * width;
  const uint t = (pos.y / kPrefillRows) * 4 + pos.x / width;
  const uint at = t * 4 * tile + (pos.y % kPrefillRows) * width + pos.x % width;
  float4 total(0.0f);
#pragma unroll
  for (uint split = 0; split < 4; ++split) total += partials[at + split * tile];
  output[pos.y * (256 / 4) + pos.x] = bfloat4(total);
}

// Split-K prefill kernels: grid (64-row tiles, column tiles of the segment, K partitions), uniform 8-buffer binding
// with `aux` unused for plain projections.
template <class F, GgufEpilogue Ep, class Out = bfloat>
inline void gguf_prefill_mma_split(device bfloat *input, device uchar *w0, device uchar *w1, device uchar *meta,
                                   device Out *output, device coherent(device) float *partials,
                                   device atomic_uint *counters, device bfloat *aux,
                                   constant GgufPrefillSplitParams &sp, uint3 group, uint simd_lane,
                                   uint simd_group, threadgroup half *stage, threadgroup half2 *tl,
                                   threadgroup uint *arrival) {
  quant_pair_table<F>(tl, simd_group * 32 + simd_lane, kPrefillThreads);
  constant GgufPrefillParams &p = sp.prefill;
  const uint stride = p.out_stride, first = group.x * kPrefillRows, rows = p.rows > first ? p.rows - first : 0;
  const uint origin = group.y * GGUF_TILE_COLUMNS;
  const uint col_tiles = stride / GGUF_TILE_COLUMNS;
  const ulong tile_index = ulong(group.x) * col_tiles + p.out_offset / GGUF_TILE_COLUMNS + group.y;
  device coherent(device) float *tile_partials =
      partials + tile_index * ulong(sp.splits) * (kPrefillRows * GGUF_TILE_COLUMNS);
  prefill_tile_split<F>(input + ulong(first) * p.input_size, w0, w1, meta, p.input_size, origin, rows, sp.splits,
                        group.z, tile_partials, counters + tile_index, stage, tl, arrival, simd_lane, simd_group,
                        [&](uint row, uint column, float v) {
                          const ulong o = ulong(first + row) * stride + p.out_offset + origin + column;
                          output[o] = gguf_epilogue<Ep, Out>(v, aux, o);
                        });
}
#define GGUF_PREFILL_MMA_SPLIT(F, f, ep, Ep, Out)                                                                  \
  kernel void gguf_prefill_mma_split_##f##_##ep(                                                                   \
      GGUF_PREFILL_MMA_BUFFERS(Out), device coherent(device) float *partials [[buffer(5)]],                        \
      device atomic_uint *counters [[buffer(6)]], device bfloat *aux [[buffer(7)]],                                \
      constant GgufPrefillSplitParams &sp [[buffer(8)]], uint3 group [[threadgroup_position_in_grid]],             \
      uint simd_lane [[thread_index_in_simdgroup]], uint simd_group [[simdgroup_index_in_threadgroup]]) {          \
    GGUF_PREFILL_MMA_TABLES(F);                                                                                    \
    threadgroup uint arrival;                                                                                      \
    gguf_prefill_mma_split<F, Ep, Out>(input, w0, w1, meta, output, partials, counters, aux, sp, group, simd_lane, \
                                       simd_group, stage, tl, &arrival);                                           \
  }
#define GGUF_PREFILL_MMA_SPLIT_FORMAT(F, f)                                                                        \
  GGUF_PREFILL_MMA_SPLIT(F, f, a, EpNone, bfloat) GGUF_PREFILL_MMA_SPLIT(F, f, a_f32, EpNone, float)               \
      GGUF_PREFILL_MMA_SPLIT(F, f, r, EpResidual, bfloat) GGUF_PREFILL_MMA_SPLIT(F, f, g, EpUpWithGate, bfloat)
QUANT_FORMATS(GGUF_PREFILL_MMA_SPLIT_FORMAT)
#undef GGUF_PREFILL_MMA_SPLIT_FORMAT
#undef GGUF_PREFILL_MMA_SPLIT
#undef GGUF_PREFILL_MMA_EPILOGUE
#undef GGUF_PREFILL_MMA
#undef GGUF_PREFILL_MMA_TABLES
#undef GGUF_PREFILL_MMA_THREAD
#undef GGUF_PREFILL_MMA_BUFFERS
