// Standalone Nano BF16 cache checks. No model files required.
#include "LinearNumerics.hpp"
#include "TestBuffers.hpp"
#include "model/NemoChonk.hpp"
#include "ops/ResidentOps.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>

using namespace splash;
using namespace splash::metal;
using namespace splash::test;

namespace {
void checkAdmission() {
  using Model = model::NemoChonkModel;
  constexpr uint32_t Context = 262144;
  constexpr uint64_t Reserve = 1ULL << 30; // autoContext leaves 1 GiB free.
  static_assert(Model::pageBytes(false) == 165120 && Model::pageBytes(true) == 327680);
  constexpr auto Flag = "SPLASH_NANO_BF16_KV";
  require(unsetenv(Flag) == 0, "cannot clear Nano KV setting");
  require(!Model::optionsForServing(Context, false).bf16Kv, "expected FP8 by default");
  const auto fp8 = Model::requiredBytes(Context, false);
  require(Model::autoContext(fp8 + Reserve, false) == Context, "FP8 admission mismatch");

  require(setenv(Flag, "1", 1) == 0, "cannot enable BF16");
  require(Model::optionsForServing(Context, false).bf16Kv, "BF16 opt-in ignored");
  const auto bf16 = Model::requiredBytes(Context, false);
  require(bf16 - fp8 == Model::pageCount(Context) * (Model::pageBytes(true) - Model::pageBytes(false)),
          "wrong BF16 storage charge");
  require(Model::autoContext(fp8 + Reserve, false) == Context / 2, "BF16 admitted over budget");
  require(Model::autoContext(bf16 + Reserve, false) == Context, "BF16 admission mismatch");
}

void checkCache(MetalBackend &backend) {
  using namespace ops::resident;
  // Cross a page boundary and leave a partial query tile at the end of prefill.
  constexpr uint32_t N = 131072, Rows = 33, First = N - Rows, Page = kv::kPageTokens, Top = 2048;
  constexpr uint32_t Dim = 256, Heads = 16, Index = 128, Outputs = Heads * Dim;
  constexpr uint32_t Stride = Outputs + 2 * Dim, Splits = 32;
  auto zeros = [&](size_t count, size_t width = sizeof(uint16_t)) {
    auto buf = sharedBuffer(backend, count * width);
    std::memset(buf.contents(), 0, count * width);
    return buf;
  };
  auto pages = zeros(N / Page, sizeof(uint32_t));
  auto *table = static_cast<uint32_t *>(pages.contents());
  for (uint32_t p = 0; p < N / Page; ++p) table[p] = N / Page - 1 - p;
  auto k = zeros(N * Dim), v = zeros(N * Dim), ik = zeros(N * Index);
  auto qkv = zeros(Rows * Stride), raw = zeros(Rows * Index), iq = zeros(Rows * 4 * Index);
  auto w = zeros(Index, sizeof(float)), b = zeros(Index, sizeof(float)), iw = zeros(Rows * 8, sizeof(float));
  std::fill_n(static_cast<float *>(w.contents()), Index, 1.0f);
  for (uint32_t r = 0; r < Rows; ++r) {
    auto *key = static_cast<uint16_t *>(qkv.contents()) + r * Stride + Outputs;
    std::fill_n(key, Dim, floatToBf16(r + 0.125f));
    std::fill_n(key + Dim, Dim, floatToBf16(1));
    for (uint32_t d = 0; d < Index; ++d)
      static_cast<uint16_t *>(raw.contents())[r * Index + d] = floatToBf16(d % 2 ? -1 : 3); // Mean 1, standard deviation 2.
    static_cast<uint16_t *>(iq.contents())[r * 4 * Index] = floatToBf16(2);
    static_cast<float *>(iw.contents())[r * 8] = 1;
  }

  auto scores = zeros(Rows * N, sizeof(float)), keys = zeros(Rows * Top, sizeof(uint32_t));
  auto scratch = zeros(2120, sizeof(uint32_t)), output = zeros(Rows * Outputs);
  auto m = zeros(Heads * Splits, sizeof(float)), l = zeros(Heads * Splits, sizeof(float));
  auto partial = zeros(Outputs * Splits, sizeof(float));
  CommandGraph prefill;
  addDsaWriteCacheBf16(prefill, qkv, raw, w, b, k, v, ik, pages, {Rows, First, Stride, Dim, Index, 1e-6f});
  addDsaIndexerChunkBf16(prefill, iq, ik, iw, scores, pages, scratch, keys, {Rows, First, N, Top, 4, Index, N, 8, 1});
  addDsaMqaPrefillBf16(prefill, qkv, k, v, keys, output, pages, {Rows, First, N, Top, Heads, Dim, Stride, 1, 1.f / 16});
  (void)backend.submitCommandAsync(prefill.dispatches()).wait();

  // Written rows score 2, earlier rows tie at 0. Zero attention queries give
  // every selected value weight 1/Top, so the exact output is visible / Top.
  auto checkRow = [&](uint32_t row, uint32_t visible, bool decode) {
    const auto *score = static_cast<float *>(scores.contents()) + row * N;
    require(score[First - 1] == 0 && score[First + visible - 1] == 2, "wrong BF16 index score");
    if (!decode && visible < Rows)
      require(score[First + visible] == -std::numeric_limits<float>::infinity(), "future key not masked");
    auto *ids = static_cast<uint32_t *>(keys.contents()) + row * Top;
    if (!decode) std::sort(ids, ids + Top); // Only decode promises logical order.
    for (uint32_t j = 0; j < Top; ++j)
      require(ids[j] == (j < Top - visible ? j : First + j - (Top - visible)), "wrong keys at tied cutoff");
    const auto *out = static_cast<uint16_t *>(output.contents()) + row * Outputs;
    for (uint32_t d = 0; d < Outputs; ++d)
      require(out[d] == floatToBf16(float(visible) / Top), "BF16 attention mismatch");
  };
  for (uint32_t r = 0; r < Rows; ++r) {
    const uint32_t pos = table[(First + r) / Page] * Page + (First + r) % Page;
    require(static_cast<uint16_t *>(k.contents())[pos * Dim] == floatToBf16(r + 0.125f), "wrong K page");
    require(static_cast<uint16_t *>(v.contents())[pos * Dim] == floatToBf16(1), "wrong V page");
    const auto *indexKey = static_cast<uint16_t *>(ik.contents()) + pos * Index;
    require(indexKey[0] == floatToBf16(1) && indexKey[1] == floatToBf16(-1), "wrong normalized index key");
    checkRow(r, r + 1, false);
  }
  for (uint32_t visible : {1u, 17u, Rows}) {
    const uint32_t length = First + visible;
    std::memset(keys.contents(), 0, Top * sizeof(uint32_t));
    std::memset(scores.contents(), 0, N * sizeof(float));
    std::memset(output.contents(), 0, Outputs * sizeof(uint16_t));
    CommandGraph decode;
    addDsaIndexerChunkBf16(decode, iq, ik, iw, scores, pages, scratch, keys,
                           {1, length - 1, length, Top, 4, Index, N, 8, 1});
    addDsaMqaDecodeBf16(decode, qkv, k, v, keys, m, l, partial, pages, output,
                        {1, length - 1, length, Top, Heads, Dim, Stride, Splits, 1.f / 16});
    (void)backend.submitCommandAsync(decode.dispatches()).wait();
    checkRow(0, visible, true);
  }
}
} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc != 2) {
      std::cerr << "Usage: nano-bf16 splash.metallib\n";
      return 2;
    }
    checkAdmission();
    MetalBackend backend(argv[1]);
    checkCache(backend);
    std::cout << "Nano BF16 admission, reversed pages, prefill, decode and tied cutoffs passed\n";
  }
}
