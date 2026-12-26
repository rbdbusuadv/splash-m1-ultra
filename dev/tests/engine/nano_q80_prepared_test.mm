// 48-core M1 Ultra. Run build/engine-tests/nano-q80-prepared build/splash.metallib.
// Compare the actual Nano graph with the ordinary executor, including short
// prompts, the opening tile, partial last chunks, and a one-byte-short arena.
#include "GgufFormatReference.hpp"
#include "ops/Linear.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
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

Projection weights(MetalBackend &backend, uint32_t k, uint32_t n, std::mt19937 &rng) {
  using namespace gguf_reference;
  auto source = makeNative(Q80, n, k, rng);
  for (size_t start = 0; start < source.size(); start += kQuantFormats[Q80].block_bytes) {
    source[start + 2] = 0x80;
    source[start + 33] = 0x7f;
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

void checkShape(MetalBackend &backend, const Linear &original, const Linear &nano, uint32_t k, uint32_t n) {
  std::mt19937 rng(k * 31 + n);
  const auto p = weights(backend, k, n, rng);
  const uint64_t needed = uint64_t{k} * (n * sizeof(uint16_t) + 512 * sizeof(float));
  const auto size = nano.scratchSize(p.shape(), 512);
  if (size.partials < needed) throw std::runtime_error("insufficient Nano projection scratch");
  const auto arena = allocate(backend, size.partials);
  const auto input = allocate(backend, uint64_t{512} * k * sizeof(uint16_t));
  std::uniform_real_distribution<float> sample(-1.f, 1.f);
  auto *x = static_cast<uint16_t *>(input.contents());
  for (size_t i = 0; i < 512 * k; ++i) x[i] = gguf_reference::f2bf(sample(rng));

  for (const uint32_t rows : {32, 33, 128, 368, 384, 511, 512}) {
    @autoreleasepool {
      const uint64_t storage = uint64_t{original.plan(p, rows).storageRows()} * n;
      const Output expected(backend, storage);
      const Names ordinary = dispatch(backend, original, p, rows, input, expected, arena);
      if (std::ranges::find(ordinary, "gguf_q80_prepare") != ordinary.end() ||
          (rows == 512 && ordinary != Names{"gguf_prefill_mma_q80_a"}))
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
      if (rows == 512) {
        compare(arena.view(0, needed), {"gguf_q4k_activations", "gguf_q80_prepare", "gguf_q4k_prepared_a"});
        compare(arena.view(0, needed - 1), ordinary);
      } else {
        compare(arena, ordinary);
      }
    }
  }
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc != 2) return 2;
    try {
      MetalBackend backend(argv[1]);
      const auto &device = backend.capabilities();
      if (device.appleGpuFamily != 7 || device.gpuCoreCount != 48)
        throw std::runtime_error("requires a 48-core Apple7 GPU");
      const Linear original(device, Int8Activations::Off, StepKind::Prefill);
      const Linear nano(device, Int8Activations::Off, StepKind::Prefill, {}, NanoQ80::Prepare);
      constexpr uint32_t shapes[][2] = {{3072, 18432}, {1536, 3072}, {3072, 4608}, {4096, 3072},
                                        {3072, 12288}, {12288, 3072}, {768, 3072}, {3072, 4096}};
      for (const auto &[k, n] : shapes) {
        @autoreleasepool {
          std::printf("Q8_0 k=%u n=%u ", k, n);
          std::fflush(stdout);
          checkShape(backend, original, nano, k, n);
          std::puts("PASS prepared=512 fallback=32,33,128,368,384,511,scratch-1 guards=ok mismatches=0");
        }
      }
      std::printf("PASS Nano Q8_0 shapes=%zu\n", std::size(shapes));
    } catch (const std::exception &error) {
      std::fprintf(stderr, "Nano Q8_0 test failed: %s\n", error.what());
      return 1;
    }
  }
  return 0;
}
