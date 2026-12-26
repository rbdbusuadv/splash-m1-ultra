// CPU-only. Link against libsplash.a with the engine test link flags.
#include "ops/Linear.hpp"
#include "model/NemoChonk.hpp"

#include <cstdlib>

#include <array>
#include <cstdio>
#include <stdexcept>

using namespace splash;
using namespace splash::ops;

void checkServingOptions() {
  using Nano = model::NemoChonkModel;
  constexpr uint64_t budget = 56822417327ULL;
  constexpr uint32_t ctx = 262144;
  constexpr auto key = "SPLASH_NANO_PREFILL_ROWS";
  DeviceCapabilities dev{.deviceName = "Apple M1 Ultra", .appleGpuFamily = 7, .gpuCoreCount = 48};
  unsetenv("SPLASH_ANE_MIXER");
  unsetenv("SPLASH_ANE_NEMO_FFN");
  unsetenv("SPLASH_NANO_BF16_KV");
  setenv("SPLASH_NANO_STREAM_EMBEDDINGS", "1", 1);
  unsetenv(key);
  const auto base = Nano::requiredBytes(ctx, false, dev);
  const auto check = [&](uint32_t rows) {
    const auto opts = Nano::optionsForServing(ctx, false, &dev);
    const auto size = Nano::requiredBytes(ctx, false, dev);
    if (opts.maxChunkRows != rows || Nano::autoContext(budget, false, dev) != ctx ||
        size != base + (rows / 512 - 1) * (192ULL << 20) ||
        Nano::optionsForServing(ctx, true, &dev).maxChunkRows != 512)
      throw std::runtime_error("Nano rows, admission, ANE or automatic context changed");
  };
  check(512);
  for (const char *invalid : {"", "0", "512", "1536", "2048x", "4096"}) {
    setenv(key, invalid, 1);
    check(512);
  }
  setenv(key, "1024", 1);
  check(1024);
  setenv(key, "2048", 1);
  check(2048);
  dev.gpuCoreCount = 64;
  check(512);
  dev.gpuCoreCount = 48;
  dev.appleGpuFamily = 8;
  check(512);
  dev.appleGpuFamily = 7;
  dev.deviceName = "unknown";
  check(512);
  unsetenv(key);
}

int main() {
  checkServingOptions();
  const DeviceCapabilities ultra{.appleGpuFamily = 7, .gpuCoreCount = 48};
  const Linear ordinary(ultra, Int8Activations::Off, StepKind::Prefill);
  const Linear nano(ultra, Int8Activations::Off, StepKind::Prefill, {}, LinearRole::NanoPreparedQ80);
  const Linear decode(ultra, Int8Activations::Off, StepKind::Decode);
  const Linear optDecode(ultra, Int8Activations::Off, StepKind::Decode, {}, LinearRole::NanoPreparedQ80);
  // The default planner still selects the old grid tiers, including for
  // these shapes if a model other than Nano uses them.
  struct Shape {
    uint32_t k, n;
    std::array<uint32_t, 4> prior{1, 1, 1, 1};
  };
  constexpr Shape shapes[] = {
      {3072, 18432}, {1536, 3072}, {3072, 4608}, {4096, 3072},
      {3072, 12288}, {12288, 3072}, {768, 3072}, {3072, 4096},
      {3072, 128, {4, 4, 4, 4}}, {3072, 768, {4, 2, 2, 1}}, {3072, 512, {4, 4, 2, 2}},
  };
  for (const auto &[k, n, prior] : shapes) {
    const LinearMatrix matrix{n, k};
    const ProjectionShape shape{.outputSize = n, .inputSize = k, .weightBits16 = 136};
    const auto block = ordinary.plan({matrix, 512}).configuration();
    for (uint32_t rows = 1; rows <= 512; ++rows) {
      const LinearWorkload work{matrix, rows};
      if (nano.plan(work).configuration() != ordinary.plan(work).configuration() ||
          optDecode.plan(work).configuration() != decode.plan(work).configuration())
        throw std::runtime_error("changed a short prefill or decode plan");
    }
    for (uint32_t rows = 512; rows <= 2048; rows += 512) {
      const auto old = ordinary.plan({matrix, rows}).configuration();
      const auto joined = nano.plan({matrix, rows});
      const auto actual = joined.configuration();
      std::printf("k=%u n=%u rows=%u prior=%u joined=%u\n", k, n, rows, old.splits, actual.splits);
      if (old.splits != prior[rows / 512 - 1] || actual != block || !actual.mmaPrefill ||
          joined.workload().rows != rows || joined.storageRows() < rows)
        throw std::runtime_error("wrong prefill tier or row count");
      const auto arena = nano.scratchSize(shape, rows);
      const auto split = nano.prefillSplitScratchSize(shape, rows);
      const auto req = joined.scratchSize();
      if (req.partials > split.partials || req.counters > split.counters || req.partials > arena.partials ||
          req.counters > arena.counters)
        throw std::runtime_error("split workspace too small");
      if (actual.splits == 1 && arena.partials < uint64_t{k} * (n * sizeof(uint16_t) + rows * sizeof(float)))
        throw std::runtime_error("prepared workspace too small");
    }
  }
  std::puts("PASS Nano prefill split tiers, storage, scratch, tails and decode");
}
