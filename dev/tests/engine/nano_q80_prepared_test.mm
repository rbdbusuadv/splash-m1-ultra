// 48-core M1 Ultra. Run build/engine-tests/nano-q80-prepared build/splash.metallib [NANO_GGUF_DIR].
// Compare the actual Nano graph with the ordinary executor, including short
// prompts, the opening tile, partial last chunks, and a one-byte-short arena.
#include "GgufFormatReference.hpp"
#include "model/GgufFile.hpp"
#include "model/NemoChonk.hpp"
#include "ops/Linear.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

using namespace splash;
using namespace splash::ops;
using metal::MetalBackend;
using metal::MetalBuffer;

namespace {

MetalBuffer allocate(MetalBackend &backend, uint64_t bytes) {
  if (!bytes) return {};
  return backend.allocateBuffer(bytes, metal::BufferStorage::Shared, "nano-q80-test");
}

struct Shape {
  uint32_t k, n;
  std::vector<const char *> tensors;
};

Projection weights(MetalBackend &backend, const Shape &shape, std::mt19937 &rng, const model::GgufFile *file) {
  using namespace gguf_reference;
  const auto &[k, n, tensors] = shape;
  std::vector<uint8_t> source;
  if (file) {
    // Match NemoChonkModel::loadWeights concatenation order without bringing
    // the other layers or any routed experts into memory.
    source.resize(uint64_t{n} * rowBytes(Q80, k));
    auto remaining = std::span<uint8_t>(source);
    for (const auto *name : tensors) {
      const auto &t = file->require(name);
      if (t.type != model::ggml::kQ8_0 || t.columns() != k || !t.bytes || t.bytes > remaining.size())
        throw std::runtime_error("unexpected projection tensor " + t.name);
      file->source(t.file).readData(t.offset, remaining.first(t.bytes));
      remaining = remaining.subspan(t.bytes);
    }
    if (!remaining.empty()) throw std::runtime_error("incomplete projection weights");
  } else {
    source = makeNative(Q80, n, k, rng);
    for (size_t start = 0; start < source.size(); start += kQuantFormats[Q80].block_bytes) {
      source[start + 2] = 0x80;
      source[start + 33] = 0x7f;
    }
  }
  const auto packed = repack(Q80, source, n, k, nullptr);
  const auto upload = [&](const std::vector<uint8_t> &v) {
    auto buf = allocate(backend, v.size());
    std::memcpy(buf.contents(), v.data(), v.size());
    return buf;
  };
  auto segment = QuantizedSegment::planes(Q80, n, k, upload(packed.w0), {}, upload(packed.meta));
  return Projection(n, k, BlockWeights{{std::move(segment)}});
}

// Poison the live output with NaNs and keep guards outside the storage rows.
struct Output {
  static constexpr size_t guard = 128;
  static constexpr uint16_t poison = 0x7fc1;
  MetalBuffer storage, view;
  Output(MetalBackend &backend, size_t elements)
      : storage(allocate(backend, (elements + 2 * guard) * sizeof(uint16_t))),
        view(storage.view(guard * sizeof(uint16_t), elements * sizeof(uint16_t))) {
    std::fill_n(static_cast<uint16_t *>(storage.contents()), elements + 2 * guard, poison);
  }
  const uint16_t *data() const { return static_cast<const uint16_t *>(view.contents()); }
  void checkGuards() const {
    const auto *before = static_cast<const uint16_t *>(storage.contents());
    const auto *after = data() + view.sizeBytes() / sizeof(uint16_t);
    for (size_t i = 0; i < guard; ++i)
      if (before[i] != poison || after[i] != poison) throw std::runtime_error("overwritten output guard");
  }
};

using Names = std::vector<std::string>;

Names dispatch(MetalBackend &backend, const Linear &op, const Projection &p, uint32_t rows,
               const MetalBuffer &input, const Output &output, const MetalBuffer &arena) {
  const auto plan = op.plan(p, rows);
  const auto size = plan.scratchSize();
  LinearScratch scratch{allocate(backend, size.input), allocate(backend, size.sums), arena,
                        allocate(backend, size.counters)};
  if (size.counters) std::memset(scratch.counters.contents(), 0, size.counters);
  metal::CommandGraph graph;
  op.add(graph, {.input = input, .output = output.view, .scratch = scratch}, p, plan);
  Names names;
  for (const auto &dispatch : graph.dispatches()) names.push_back(dispatch.pipelineName);
  if (names.empty()) throw std::runtime_error("empty projection graph");
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  output.checkGuards();
  return names;
}

size_t checkShape(MetalBackend &backend, const Linear &original, const Linear &nano,
                  const Shape &shape, const model::GgufFile *file) {
  const uint32_t k = shape.k, n = shape.n;
  std::mt19937 rng(k * 31 + n);
  const auto p = weights(backend, shape, rng, file);
  constexpr uint32_t maxRows = 2048;
  const auto arena = allocate(backend, nano.scratchSize(p.shape(), maxRows).partials);
  const auto input = allocate(backend, uint64_t{maxRows} * k * sizeof(uint16_t));
  std::uniform_real_distribution<float> sample(-1.f, 1.f);
  auto *x = static_cast<uint16_t *>(input.contents());
  for (size_t i = 0; i < maxRows * k; ++i) x[i] = gguf_reference::f2bf(sample(rng));

  size_t comparisons = 0;
  for (const uint32_t rows : {32, 33, 128, 368, 384, 511, 512, 1023, 1024, 2047, 2048}) {
    @autoreleasepool {
      const bool full = rows == 512 || rows == 1024 || rows == 2048;
      const uint64_t needed = uint64_t{k} * (n * sizeof(uint16_t) + rows * sizeof(float));
      if (full && (nano.scratchSize(p.shape(), rows).partials < needed || arena.sizeBytes() < needed))
        throw std::runtime_error("insufficient Nano projection scratch");
      const uint64_t storage = uint64_t{original.plan(p, rows).storageRows()} * n;
      const Output expected(backend, storage);
      // The older fullQ80 guard also prepares 4096x3072 at >=1024 rows.
      // Force the reference onto the ordinary kernel even for that shape.
      const auto referenceArena = full ? arena.view(0, needed - 1) : arena;
      const Names ordinary = dispatch(backend, original, p, rows, input, expected, referenceArena);
      if (std::ranges::find(ordinary, "gguf_q80_prepare") != ordinary.end() ||
          (full && ordinary != Names{"gguf_prefill_mma_q80_a"}))
        throw std::runtime_error("incorrect reference dispatch");
      const auto compare = [&](const MetalBuffer &scratch, const Names &required) {
        const Output actual(backend, storage);
        const Names chosen = dispatch(backend, nano, p, rows, input, actual, scratch);
        if (chosen != required) throw std::runtime_error("wrong dispatch at rows=" + std::to_string(rows));
        const auto *reference = expected.data(), *result = actual.data();
        for (size_t i = 0; i < uint64_t{rows} * n; ++i) {
          if ((reference[i] & 0x7f80) == 0x7f80 || result[i] != reference[i])
            throw std::runtime_error("nonfinite or mismatched BF16 at rows=" + std::to_string(rows) +
                                     " index=" + std::to_string(i));
        }
      };
      if (full) {
        compare(arena.view(0, needed), {"gguf_q4k_activations", "gguf_q80_prepare", "gguf_q4k_prepared_a"});
        compare(arena.view(0, needed - 1), ordinary);
        ++comparisons;
      } else {
        compare(arena, ordinary);
      }
    }
  }
  return comparisons;
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc != 2 && argc != 3) return 2;
    try {
      MetalBackend backend(argv[1]);
      const auto &device = backend.capabilities();
      if (device.appleGpuFamily != 7 || device.gpuCoreCount != 48)
        throw std::runtime_error("requires a 48-core Apple7 GPU");
      const Linear original(device, Int8Activations::Off, StepKind::Prefill);
      const Linear nano(device, Int8Activations::Off, StepKind::Prefill, {}, LinearRole::NanoPreparedQ80);
      const Shape shapes[] = {
        {3072, 18432, {"blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight", "blk.0.attn_gate.weight"}},
        {1536, 3072, {"blk.0.attn_output.weight"}},
        {3072, 4608, {"blk.3.attn_q.weight", "blk.3.attn_k.weight", "blk.3.attn_v.weight"}},
        {4096, 3072, {"blk.3.attn_output.weight"}},
        {3072, 12288, {"blk.0.ffn_up.weight"}},
        {12288, 3072, {"blk.0.ffn_down.weight"}},
        {768, 3072, {"blk.3.ffn_latent_up.weight"}},
        {3072, 4096, {"blk.3.ffn_up_shexp.weight"}},
      };
      size_t comparisons = 0;
      const auto run = [&](const model::GgufFile *file) {
        for (const auto &shape : shapes) {
          @autoreleasepool {
            std::printf("Q8_0 weights=%s k=%u n=%u ", file ? "GGUF" : "synthetic", shape.k, shape.n);
            std::fflush(stdout);
            comparisons += checkShape(backend, original, nano, shape, file);
            std::puts("PASS prepared=512,1024,2048 fallback=32,33,128,368,384,511,1023,2047,scratch-1 guards=ok mismatches=0");
          }
        }
      };
      run(nullptr);
      if (argc == 3) {
        const model::OpenGguf source(model::NemoChonkModel::findGgufsInDirectory(argv[2]));
        if (source.file().metadata().architecture() != "nemochonk") throw std::runtime_error("expected Nano");
        run(&source.file());
        source.checkUnchanged();
      }
      std::printf("PASS Nano Q8_0 shapes=%zu weights=%d comparisons=%zu\n", std::size(shapes), argc - 1, comparisons);
    } catch (const std::exception &error) {
      std::fprintf(stderr, "Nano Q8_0 test failed: %s\n", error.what());
      return 1;
    }
  }
  return 0;
}
