// M1 Ultra regression test. Run "check" before the optional "time" mode.
// Each <format>-<shape>-<column offset>.bin holds unmodified, native row-major
// blocks, Q8_0 (half scale + 32 codes) or AF8G64 (bf16 scale and bias + 64 codes).
// The GDN case leaves its final 256 columns alone, including alpha/beta.
#include "GgufFormatReference.hpp"
#include "ops/Linear.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace splash;
using namespace splash::ops;
using namespace gguf_reference;
using metal::CommandGraph;
using metal::MetalBackend;
using metal::MetalBuffer;

namespace {

struct Shape {
  const char *name;
  uint32_t stride, k;
  std::vector<uint32_t> widths;
};

const Shape shapes[] = {{"gdn", 12544, 2048, {8192, 4096}}, {"attn", 9216, 2048, {8192, 512, 512}},
                        {"out", 2048, 4096, {2048}}, {"up", 8192, 256, {8192}}};

MetalBuffer allocate(MetalBackend &backend, size_t bytes) {
  return backend.allocateBuffer(bytes, metal::BufferStorage::Shared, "prepared projection test");
}

MetalBuffer upload(MetalBackend &backend, const std::vector<uint8_t> &src) {
  MetalBuffer buf = allocate(backend, src.size());
  std::memcpy(buf.contents(), src.data(), src.size());
  return buf;
}

Projection weights(MetalBackend &backend, const Shape &shape, Fmt f, const std::string &dir,
                   const std::string &prefix = {}) {
  BlockWeights blocks;
  uint32_t offset = 0;
  std::mt19937 rng(981);
  for (const uint32_t width : shape.widths) {
    std::vector<uint8_t> native;
    if (dir.empty()) {
      native = makeNative(f, width, shape.k, rng);
      // Put both extremes on either side of the 32-code and group boundaries.
      for (size_t i = 0; i < native.size(); i += kQuantFormats[f].block_bytes) {
        if (f == Q80) {
          native[i + 2] = 0;
          native[i + 33] = 255;
        } else {
          const uint16_t bias = f2bf(-0.015625f);
          std::memcpy(native.data() + i + 2, &bias, sizeof(bias));
          native[i + 4] = native[i + 36] = 0;
          native[i + 35] = native[i + 67] = 255;
        }
      }
    } else {
      const std::string name =
          std::string(fmtName(f)) + "-" + prefix + shape.name + "-" + std::to_string(offset) + ".bin";
      std::ifstream file(dir + "/" + name, std::ios::binary);
      native.resize(size_t(width) * rowBytes(f, shape.k));
      if (!file.read(reinterpret_cast<char *>(native.data()), native.size()) || file.peek() != EOF)
        throw std::runtime_error("missing or wrong-sized native weight file " + name);
    }
    const Packed packed = repack(f, native, width, shape.k, nullptr);
    auto segment = QuantizedSegment::planes(f, width, shape.k, upload(backend, packed.w0), {},
                                           upload(backend, packed.meta));
    segment.columnOffset = offset;
    blocks.segments.push_back(std::move(segment));
    offset += width;
  }
  return Projection(shape.stride, shape.k, std::move(blocks));
}

size_t bytes(const Projection &p, uint32_t rows) {
  uint32_t width = 0;
  for (const auto &s : p.blocks().segments) width = std::max(width, s.outputSize);
  return size_t(p.inputSize) * (2 * width + 4 * rows);
}

// Poison ordinary and candidate outputs differently. Extra rows guard both
// ends of the output view even on projections without any internal padding.
struct Output {
  MetalBuffer storage, view;
  uint16_t poison;
  Output(MetalBackend &backend, uint32_t stride, uint32_t rows, uint16_t sentinel)
      : storage(allocate(backend, size_t(rows + 2) * stride * 2)),
        view(storage.view(2 * stride, size_t(rows) * stride * 2)), poison(sentinel) {}
  void reset() const { std::fill_n(words(), storage.sizeBytes() / 2, poison); }
  uint16_t *words() const { return static_cast<uint16_t *>(storage.contents()); }
};

void verify(const Projection &p, uint32_t rows, const Output &reference, const Output &candidate) {
  const auto &segments = p.blocks().segments;
  const uint32_t begin = segments.front().columnOffset;
  const uint32_t end = segments.back().columnOffset + segments.back().outputSize;
  const auto *a = reference.words(), *b = candidate.words();
  for (uint32_t r = 0; r < rows + 2; ++r) {
    const bool live = r > 0 && r <= rows;
    const size_t base = size_t(r) * p.outputSize;
    for (uint32_t col = 0; col < p.outputSize; ++col) {
      const bool inside = live && col >= begin && col < end;
      const auto x = a[base + col], y = b[base + col];
      if (inside ? (x != y || (x & 0x7f80) == 0x7f80) : (y != candidate.poison))
        throw std::runtime_error(std::string(inside ? "BF16 mismatch/nonfinite" : "guard overwritten") +
                                 " row=" + std::to_string(int(r) - 1) + " column=" + std::to_string(col) +
                                 " ordinary=" + std::to_string(x) + " actual=" + std::to_string(y));
    }
  }
}

CommandGraph encode(const Linear &linear, const Projection &p, uint32_t rows, const MetalBuffer &input,
                    const Output &output, const MetalBuffer &workspace, bool force, bool prepared) {
  constexpr const char *key = "SPLASH_FORCE_ORDINARY_PREFILL";
  if (force ? setenv(key, "1", 1) : unsetenv(key)) throw std::runtime_error("cannot set ordinary-path switch");
  const auto plan = linear.plan(p, rows);
  if (!plan.configuration().mmaPrefill || plan.configuration().splits != 1)
    throw std::runtime_error("expected the production unsplit MMA plan");
  if (plan.storageRows() != rows || linear.scratchSize(p.shape(), rows).partials < bytes(p, rows))
    throw std::runtime_error("production storage or scratch reservation changed");
  CommandGraph graph;
  static_cast<void>(linear.add(graph, {.input = input, .output = output.view, .scratch = {.partials = workspace}},
                               p, plan));
  const auto dispatches = graph.dispatches();
  size_t next = 0;
  const auto expect = [&](const std::string &name) {
    if (next >= dispatches.size() || dispatches[next].pipelineName != name)
      throw std::runtime_error("expected " + name + ", got " +
                               (next < dispatches.size() ? dispatches[next].pipelineName : "<end>"));
    ++next;
  };
  for (const auto &s : p.blocks().segments) {
    if (prepared) {
      expect("gguf_q4k_activations");
      expect(s.formatId == GGUF_FMT_Q80 ? "gguf_q80_prepare" : "gguf_af8g64_prepare");
      expect("gguf_q4k_prepared_a");
    } else {
      expect("gguf_prefill_mma_" + std::string(s.name()) + "_a");
    }
  }
  if (next != dispatches.size()) throw std::runtime_error("unexpected extra dispatches");
  return graph;
}

// Graph-only exclusions. Use the same valid weights and a large enough arena
// for each case, so running out of scratch cannot mask a bad eligibility rule.
void exclusions(MetalBackend &backend, const Linear &linear, const Projection &p) {
  if (unsetenv("SPLASH_FORCE_ORDINARY_PREFILL")) throw std::runtime_error("cannot enable prepared path");
  const uint32_t rows = 1024;
  const auto input = allocate(backend, size_t(rows) * p.inputSize * 2);
  const auto output = allocate(backend, size_t(rows) * p.outputSize * 4);
  const auto partials = allocate(backend, bytes(p, rows));
  const auto check = [&](const Linear &op, const Projection &projection, const LinearPlan &plan,
                         const char *pipeline) {
    const auto size = plan.scratchSize();
    const auto counters = size.counters ? allocate(backend, size.counters) : MetalBuffer{};
    CommandGraph graph;
    static_cast<void>(op.add(graph, {.input = input, .output = output, .residual = input,
                                    .scratch = {.partials = partials, .counters = counters}}, projection, plan));
    const auto dispatches = graph.dispatches();
    if (dispatches.size() != 1 || dispatches.front().pipelineName != pipeline)
      throw std::runtime_error(std::string("exclusion expected ") + pipeline);
  };
  const char *ordinary = "gguf_prefill_mma_af8g64_a";
  const auto plan = linear.plan(p, rows);
  if (p.inputSize == 2048) {
    // The PLE projections have ordinary strides of 8192 and 2048.
    const Projection key(8192, 2048, {{p.blocks().segments.front()}});
    const Projection value = key.rows(backend, {{0, 2048}});
    check(linear, key, linear.plan(key, rows), ordinary);
    check(linear, value, linear.plan(value, rows), ordinary);
    // Same width and stride, but a non-production segment offset.
    auto shifted = p.blocks().segments.front();
    shifted.columnOffset = 64;
    const auto sparse = Projection::sparsePasses(p.outputSize, p.inputSize, {{shifted}});
    check(linear, sparse.front(), plan, ordinary);
    return;
  }
  const auto &device = backend.capabilities();
  const auto off = Int8Activations::Off;
  const auto prefill = StepKind::Prefill;
  check(Linear(device, off, prefill, {}, LinearRole::Draft), p, plan, ordinary);
  check(Linear(device, off, StepKind::Decode), p, plan, ordinary);
  auto other = device;
  other.appleGpuFamily = 8;
  check(Linear(other, off, prefill), p, plan, ordinary);
  other = device;
  other.gpuCoreCount = 32;
  check(Linear(other, off, prefill), p, plan, ordinary);
  const LinearConfig mma{.tile = LinearTile::GgufPrefill, .mmaPrefill = true};
  const LinearWorkload work{{p.outputSize, p.inputSize}, rows, LinearEpilogue::None};
  check(linear, p, Linear::plan({work.matrix, 960, work.epilogue}, mma, p.destination), ordinary);
  check(linear, p, Linear::plan(work, mma, FloatOutput::Float32), "gguf_prefill_mma_af8g64_a_f32");
  auto split = mma;
  split.splits = 2;
  check(linear, p, Linear::plan(work, split, p.destination), "gguf_prefill_mma_split_af8g64_a");
  check(linear, p, linear.plan(p, rows, LinearEpilogue::Residual), "gguf_prefill_mma_af8g64_r");
  const auto leading = p.leadingInputs(2048);
  check(linear, leading, linear.plan(leading, rows, LinearEpilogue::Residual),
        "gguf_prefill_mma_af8g64_r_leading_inputs");
}

double submit(MetalBackend &backend, const CommandGraph &graph) {
  return 1000 * backend.submitCommandAsync(graph.dispatches()).wait().gpuSeconds;
}

void measure(MetalBackend &backend, const Shape &shape, const CommandGraph &ordinary, const CommandGraph &prepared) {
  // Single complete projection per GPU command. The timed path includes
  // input expansion and weight preparation for every segment on every run.
  std::array<double, 10> a{}, b{};
  for (int i = -6; i < int(a.size()); ++i) {
    const bool reverse = i % 2 != 0;
    const double first = submit(backend, reverse ? prepared : ordinary);
    const double second = submit(backend, reverse ? ordinary : prepared);
    if (i < 0) continue;
    a[i] = reverse ? second : first;
    b[i] = reverse ? first : second;
    std::printf("pair %s %d %s %.6f %.6f\n", shape.name, i + 1, reverse ? "BA" : "AB", a[i], b[i]);
  }
  std::sort(a.begin(), a.end());
  std::sort(b.begin(), b.end());
  std::printf("ms %s ordinary %.6f (%.6f-%.6f) prepared %.6f (%.6f-%.6f)\n",
              shape.name, a[5], a[2], a[7], b[5], b[2], b[7]);
}

void run(MetalBackend &backend, const Linear &linear, const Shape &shape, const Projection &p, uint32_t rows,
         bool timing) {
  const auto input = allocate(backend, size_t(rows) * shape.k * 2);
  auto *x = static_cast<uint16_t *>(input.contents());
  std::mt19937 rng(425);
  std::uniform_real_distribution<float> sample(-1.f, 1.f);
  for (size_t i = 0; i < size_t(rows) * shape.k; ++i) x[i] = f2bf(sample(rng));
  const auto workspace = allocate(backend, bytes(p, rows));
  const Output ref(backend, shape.stride, rows, 0x7fc1), test(backend, shape.stride, rows, 0x7fc2);
  const auto ordinary = encode(linear, p, rows, input, ref, workspace, true, false);
  const auto candidate = encode(linear, p, rows, input, test, workspace, false, rows != 4095);
  ref.reset();
  test.reset();
  submit(backend, ordinary);
  submit(backend, candidate);
  verify(p, rows, ref, ref);
  verify(p, rows, ref, test);
  if (timing) {
    measure(backend, shape, ordinary, candidate);
    verify(p, rows, ref, test);
    return;
  }
  if (rows == 4095) return;
  // Isolate each segment with its original stride and offset. All other
  // columns become guards. A one-byte-short view forces ordinary dispatch
  // even for the small K/V segments that fit the complete projection's arena.
  for (const auto &segment : p.blocks().segments) {
    auto isolated = Projection::sparsePasses(shape.stride, shape.k, BlockWeights{{segment}});
    const auto &single = isolated.front();
    for (const size_t shortage : {0, 1}) {
      if (!shortage && p.blocks().segments.size() == 1) continue;
      test.reset();
      const auto scratch = workspace.view(0, bytes(single, rows) - shortage);
      const auto graph = encode(linear, single, rows, input, test, scratch, false, !shortage);
      submit(backend, graph);
      verify(single, rows, ref, test);
    }
  }
}

// Compare real target segments one projection at a time. All checks use the
// same production stride and offsets as the smaller "check" suite, including
// the isolated passes, one-byte-short scratch fallbacks and poisoned guards.
void allLayers(MetalBackend &backend, const Linear &linear, const std::string &dir) {
  uint32_t projections = 0, segments = 0;
  uint64_t compared = 0;
  const auto check = [&](const std::string &prefix, const Shape &shape) {
    @autoreleasepool {
      std::printf("af8g64 real %s%s K%u stride%u ", prefix.c_str(), shape.name, shape.k, shape.stride);
      std::fflush(stdout);
      const auto projection = weights(backend, shape, fmtNamed("af8g64"), dir, prefix);
      for (const uint32_t rows : {1024, 2048, 4096}) {
        @autoreleasepool {
          std::printf("R%u ", rows);
          std::fflush(stdout);
          run(backend, linear, shape, projection, rows, false);
          for (const auto &segment : projection.blocks().segments) compared += uint64_t{rows} * segment.outputSize;
        }
      }
      ++projections;
      segments += projection.blocks().segments.size();
      std::printf("PASS segments=%zu mismatches=0\n", projection.blocks().segments.size());
    }
  };
  const auto &[gdn, attention, output, up] = shapes;
  for (uint32_t layer = 0; layer < 40; ++layer) {
    const std::string prefix = "layer-" + std::to_string(layer) + "-";
    check(prefix, layer % 4 == 3 ? attention : gdn);
    check(prefix, output);
    check(prefix + "attn-", up);
    check(prefix + "mlp-", up);
  }
  check("final-", up);
  if (projections != 161 || segments != 211) throw std::runtime_error("incomplete AF8G64 layer coverage");
  std::printf("PASS AF8G64 all-layers layers=40 final=1 projections=%u segments=%u rows=1024,2048,4096 "
              "BF16_outputs=%llu mismatches=0\n",
              projections, segments, static_cast<unsigned long long>(compared));
}

}  // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    const std::string mode = argc == 4 ? argv[2] : "";
    if (argc != 4 || (mode != "check" && mode != "time" && mode != "all-layers") || !*argv[3]) {
      std::fprintf(stderr, "usage: gguf-prepared-projection <metallib> check|time|all-layers <native-weights-dir>\n");
      return 2;
    }
    try {
      MetalBackend backend(argv[1]);
      const auto &device = backend.capabilities();
      if (device.appleGpuFamily != 7 || device.gpuCoreCount != 48)
        throw std::runtime_error("requires a 48-core Apple7 GPU");
      const bool timing = mode == "time";
      const Linear linear(device, Int8Activations::Off, StepKind::Prefill);
      std::printf("%s %u cores %s, ordinary/prepare/activation/multiply dispatch names asserted\n",
                  device.deviceName.c_str(), device.gpuCoreCount, argv[2]);
      if (mode == "all-layers") {
        allLayers(backend, linear, argv[3]);
        return 0;
      }
      for (const Fmt f : {fmtNamed("af8g64"), Q80}) {
        for (const bool real : {false, true}) {
          if (timing && (f == Q80 || !real)) continue;
          for (const auto &shape : shapes) {
            @autoreleasepool {
              const auto p = weights(backend, shape, f, real ? argv[3] : "");
              if (!real && f != Q80 && (shape.stride == 12544 || shape.stride == 2048)) {
                exclusions(backend, linear, p);
                std::printf("PASS AF8G64 graph exclusions %s\n", shape.name);
              }
              for (const uint32_t rows : {1024, 2048, 4096, 4095}) {
                if (timing && rows != 4096) continue;
                @autoreleasepool {
                  std::printf("%s %s %s K%u stride%u R%u ", fmtName(f), real ? "real" : "synthetic",
                              shape.name, shape.k, shape.stride, rows);
                  std::fflush(stdout);
                  if (timing) std::printf("GPU ms ordinary prepared\n");
                  run(backend, linear, shape, p, rows, timing);
                  std::printf("PASS %s\n", rows == 4095 ? "partial fallback" :
                                               timing ? "timed" : "bitwise, guards, scratch-1 fallback");
                }
              }
            }
          }
        }
      }
    } catch (const std::exception &e) {
      std::fprintf(stderr, "prepared projection test: %s\n", e.what());
      return 1;
    }
    return 0;
  }
}
