// Compile this test translation unit only with -fno-access-control. The engine
// archives being compared need no instrumentation to read their live KV pages.
// Arguments: metallib, model directory, station token file (u32), schedule,
// destination, and optionally a reference directory to compare as we go.
#include "model/NemoChonk.hpp"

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
    require(n % kv::kPageTokens == 0 && !m.options().bf16Kv, "expected complete FP8 pages");
    fs::create_directory(dst);
    for (size_t i = 0; i < m.layers_.size(); ++i) {
      const auto &l = m.layers_[i];
      const auto prefix = std::to_string(i) + ".";
      if (l.isDsa) {
        const auto &s = m.dsaStates_[l.dsaIndex];
        const auto field = [&](const char *name, const metal::MetalBuffer &buf) {
          require(buf.sizeBytes() % m.totalPositions_ == 0, "invalid KV stride");
          bytes(prefix + name, buf.contents(), (buf.sizeBytes() / m.totalPositions_) * n, kv);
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
    require(kv == (n / kv::kPageTokens) * m.pageBytes() && recurrent == m.stateSnapshotBytes() &&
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
      std::vector<uint32_t> tokens(16384);
      ids.read(reinterpret_cast<char *>(tokens.data()), tokens.size() * sizeof(uint32_t));
      require(bool(ids), "short fixture");
      std::ifstream plan(argv[4]);
      const auto opts = model::NemoChonkModel::optionsForServing(262144, false);
      require(opts.maxChunkRows == (argc == 6 ? 512 : 2048) && !opts.bf16Kv && !opts.aneMixer && !opts.aneFfn,
              "unexpected Nano options");
      metal::MetalBackend backend(argv[1], metal::kResidencyKeepAliveSeconds, metal::kCommandTimeoutSeconds,
                                  metal::MetalBackend::BusyResidency::RenewWithinBudget);
      require(backend.capabilities().appleGpuFamily == 7 && backend.capabilities().gpuCoreCount == 48,
              "requires 48-core Apple7");
      model::NemoChonkModel m(backend, argv[2], opts);
      require(bool(m.tokenStore_), "not streaming token rows");
      std::vector<uint32_t> pages(m.totalPages_);
      std::iota(pages.begin(), pages.end(), 0);
      const uint32_t warm[] = {1010, 1327, 1010};
      (void)m.prefill(warm);
      std::vector<uint8_t> capture(m.stateSnapshotBytes());
      for (const uint32_t n : {2048, 6144, 16384}) {
        uint32_t length = 0, rows = 0;
        require(bool(plan >> length) && n == length, "wrong plan length");
        phase(n);
        m.reset();
        bool captured = false;
        while (m.length() < n) {
          require(bool(plan >> rows) && rows > 0 && rows <= n - m.length(), "invalid command");
          const auto span = std::span<const uint32_t>(tokens).subspan(m.length(), rows);
          auto command = m.submitChunk(span, m.length() + rows == n, pages);
          (void)m.finishChunk(command);
          if (m.length() == n - kv::kPageTokens) {
            m.captureState(capture);
            captured = true;
          }
        }
        require(captured, "missing replay capture");
        const auto name = std::to_string(n);
        Snapshot snap{fs::path(argv[5]) / name, argc == 7 ? fs::path(argv[6]) / name : fs::path{}};
        snap.collect(m, capture);
      }
      phase(0);
      return 0;
    } catch (const std::exception &e) {
      std::cerr << "Nano exact: " << e.what() << '\n';
      return 1;
    }
  }
}
