// Compile this test translation unit only with -fno-access-control. Define
// NANO_JOIN_CHECK for the candidate's device-aware options API. The engine
// archives being compared need no instrumentation to read their live KV pages.
// Arguments: metallib, model directory, station token file (u32), schedule,
// destination, and optionally a reference directory to compare as we go.
#include "model/NemoChonk.hpp"
#include "engine/MemoryPlan.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>

using namespace splash;
namespace fs = std::filesystem;

namespace {
void require(bool ok, const char *why) {
  if (!ok) throw std::runtime_error(why);
}

void phase(uint32_t n) {
  std::printf("PHASE %u\n", n);
  std::fflush(stdout);
  if (std::getenv("NANO_EXACT_MONITOR"))
    require(std::getchar() == 'g', "VM monitor closed");
}

struct Snapshot {
  fs::path dst, reference;
  uint64_t kv = 0, recurrent = 0, logits = 0, differences = 0;

  void bytes(const std::string &name, const void *ptr, size_t length, uint64_t &total) {
    require(ptr && length, "missing state");
    total += length;
    const auto *current = static_cast<const char *>(ptr);
    std::ofstream out(dst / name, std::ios::binary);
    out.write(current, length);
    out.close();
    require(bool(out), "snapshot write failed");
    if (reference.empty()) return;
    require(fs::file_size(reference / name) == length, "state size mismatch");
    std::ifstream stream(reference / name, std::ios::binary);
    std::vector<char> expected(length);
    stream.read(expected.data(), length);
    require(bool(stream), "reference read failed");
    if (std::memcmp(current, expected.data(), length)) {
      const auto first = std::mismatch(expected.begin(), expected.end(), current).first - expected.begin();
      ++differences;
      std::cerr << "DIFFER " << name << " first_byte=" << first << " reference="
                << unsigned(static_cast<uint8_t>(expected[first])) << " joined="
                << unsigned(static_cast<uint8_t>(current[first])) << '\n';
    }
  }

  void collect(model::NemoChonkModel &m, std::span<const uint8_t> capture) {
    const auto n = m.length();
    require(!m.options().bf16Kv, "expected FP8 pages");
    fs::create_directory(dst);
    for (size_t i = 0; i < m.layers_.size(); ++i) {
      const auto &l = m.layers_[i];
      const auto prefix = std::to_string(i) + ".";
      if (l.isDsa) {
        const auto &s = m.dsaStates_[l.dsaIndex];
        const auto field = [&](const char *name, const metal::MetalBuffer &buf) {
          require(buf.sizeBytes() % m.totalPositions_ == 0, "invalid KV stride");
          const size_t stride = buf.sizeBytes() / m.totalPositions_;
          bytes(prefix + name, buf.contents(), stride * n, kv);
          // The 6,000-token extension finishes halfway through a cleared page.
          // Compare all live rows and require its unused bytes to remain zero.
          if (const uint32_t tail = n % kv::kPageTokens) {
            const auto *end = static_cast<const uint8_t *>(buf.contents()) + stride * n;
            require(std::all_of(end, end + stride * (kv::kPageTokens - tail), [](uint8_t x) { return !x; }),
                    "unexpected write beyond final KV row");
          }
        };
        field("key", s.kCache);
        field("key-scale", s.kScales);
        field("value", s.vCache);
        field("value-scale", s.vScales);
        field("index-key", s.ikCache);
        field("index-scale", s.ikScales);
      } else {
        const auto &s = m.gdpStates_[l.gdpIndex];
        bytes(prefix + "conv", s.convState.contents(), s.convState.sizeBytes(), recurrent);
        bytes(prefix + "ssm", s.ssmState.contents(), s.ssmState.sizeBytes(), recurrent);
      }
    }
    uint64_t captured = 0;
    bytes("capture", capture.data(), capture.size_bytes(), captured);
    require(captured == m.stateSnapshotBytes(), "incomplete capture");
    const auto output = m.logits();
    require(std::ranges::all_of(output, [](float f) { return std::isfinite(f); }), "nonfinite logit");
    bytes("logits.f32", output.data(), output.size_bytes(), logits);
    require(kv * kv::kPageTokens == uint64_t{n} * m.pageBytes() && recurrent == m.stateSnapshotBytes() &&
            logits == 262144 * sizeof(float), "incomplete snapshot");
    std::cout << "SNAP tokens=" << n << " logits=" << logits << " kv=" << kv << " state=" << recurrent
              << " differing_files=" << differences << std::endl;
    require(!differences, "byte mismatch, stop");
  }
};
} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      require(argc == 6 || argc == 7, "expected metallib model ids layout output [reference]");
      std::ifstream ids(argv[3], std::ios::binary);
      constexpr uint32_t prefix = 2048, prefixPages = prefix / kv::kPageTokens;
      std::vector<uint32_t> tokens(prefix + 16000);
      ids.read(reinterpret_cast<char *>(tokens.data()), tokens.size() * sizeof(uint32_t));
      require(bool(ids), "short fixture");
      std::ifstream plan(argv[4]);
      metal::MetalBackend backend(argv[1], metal::kResidencyKeepAliveSeconds, metal::kCommandTimeoutSeconds,
                                  metal::MetalBackend::BusyResidency::RenewWithinBudget);
      require(backend.capabilities().appleGpuFamily == 7 && backend.capabilities().gpuCoreCount == 48,
              "requires 48-core Apple7");
#ifdef NANO_JOIN_CHECK
      const auto &gpu = backend.capabilities();
      const auto budget = engine::EngineMemoryPolicy::hardBudgetBytes(
          gpu.recommendedMaxWorkingSetBytes, 0, gpu.physicalMemoryBytes);
      const auto ctx = model::NemoChonkModel::autoContext(budget, false, gpu);
      const auto estimate = model::NemoChonkModel::requiredBytes(ctx, false, gpu);
      std::cout << "AUTO budget=" << budget << " context=" << ctx << " required=" << estimate << std::endl;
      require(ctx == 262144 && estimate <= budget, "unexpected automatic context or admission");
      const auto opts = model::NemoChonkModel::optionsForServing(ctx, false, &gpu);
#else
      const auto opts = model::NemoChonkModel::optionsForServing(262144, false);
#endif
      require(opts.maxChunkRows == (argc == 6 ? 512 : 2048) && !opts.bf16Kv && !opts.aneMixer && !opts.aneFfn,
              "unexpected Nano options");
      model::NemoChonkModel m(backend, argv[2], opts);
      require(bool(m.tokenStore_), "not streaming token rows");
      std::vector<uint32_t> pages(m.totalPages_);
      std::iota(pages.begin(), pages.end(), 0);
      const uint32_t warm[] = {1010, 1327, 1010};
      (void)m.prefill(warm);
      std::vector<uint8_t> capture(m.stateSnapshotBytes()), saved;
      const uint32_t firstSaved = m.totalPages_ - prefixPages;
      require(firstSaved * kv::kPageTokens >= tokens.size(), "overlapping saved KV pages");
      for (const uint32_t n : {2048u, 6144u, 16384u, prefix + 6000, prefix + 16000}) {
        const uint32_t cached = n == prefix + 6000 || n == prefix + 16000 ? prefix : 0;
        const uint32_t boundary = (n - 1) / kv::kPageTokens * kv::kPageTokens;
        uint32_t length = 0, rows = 0;
        require(bool(plan >> length) && n == length, "wrong plan length");
        phase(n);
        m.reset();
        // Follow ResidentDecoder::resume and beginRestore. The cache retains
        // the prefix KV pages separately from the recurrent snapshot.
        if (cached) {
          for (uint32_t i = 0; i < prefixPages; ++i) m.copyPage(firstSaved + i, i);
          m.restoreState(cached, saved);
          m.captureState(capture);
          require(m.length() == cached && capture == saved, "failed to restore cached state");
        }
        if (n % kv::kPageTokens) m.clearPage(n / kv::kPageTokens);
        uint32_t joined = 0, largest = 0;
        bool captured = false;
        while (m.length() < n) {
          require(bool(plan >> rows) && rows > 0 && rows <= n - m.length(), "invalid command");
          if (rows > 512) {
            require(rows % 512 == 0 && rows <= 2048, "joined partial block");
            ++joined;
          }
          largest = std::max(largest, rows);
          const auto span = std::span<const uint32_t>(tokens).subspan(m.length(), rows);
          auto command = m.submitChunk(span, m.length() + rows == n, pages);
          (void)m.finishChunk(command);
          if (m.length() == boundary) {
            m.captureState(capture);
            captured = true;
          }
        }
        require(captured, "missing replay capture");
        require((joined > 0) == (argc == 7), "unexpected joined path");
        std::cout << "JOIN tokens=" << n << " cached=" << cached << " added=" << n - cached
                  << " joined=" << joined << " max_rows=" << largest << std::endl;
        const auto name = std::to_string(n);
        Snapshot snap{fs::path(argv[5]) / name, argc == 7 ? fs::path(argv[6]) / name : fs::path{}};
        snap.collect(m, capture);
        if (n == prefix) {
          saved.resize(m.stateSnapshotBytes());
          m.captureState(saved);
          for (uint32_t i = 0; i < prefixPages; ++i) m.copyPage(i, firstSaved + i);
        }
      }
      phase(0);
      return 0;
    } catch (const std::exception &e) {
      std::cerr << "Nano exact: " << e.what() << '\n';
      return 1;
    }
  }
}
