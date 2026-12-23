// Repeated Nano decode over a synthetic 128K context. Compare the selected set,
// its order, and the BF16 attention result. Replay each observed order and then
// compare with a stable ordering. This standalone diagnostic uses no model files.
#include "LinearNumerics.hpp"
#include "TestBuffers.hpp"
#include "ops/ResidentOps.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <vector>
using namespace splash;
using namespace splash::metal;
using namespace splash::test;
int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc != 2) {
      std::cerr << "Usage: nano-order splash.metallib\n";
      return 2;
    }
    MetalBackend backend(argv[1]);
    auto buf = [&](size_t bytes, int fill = 0) {
      auto b = sharedBuffer(backend, bytes);
      std::memset(b.contents(), fill, bytes);
      return b;
    };
    constexpr uint32_t N = 131072, Top = 2048, Rows = 1, Splits = 32, Heads = 16, Dim = 256;
    constexpr uint32_t Stride = N + 32, Qstride = (Heads + 2) * Dim, Outs = Heads * Dim;
    constexpr size_t Reps = 100;
    auto ik = buf(N * 128), is = buf(N, 127), page = buf((N / 32) * 4), iq = buf(4 * 128 * 2), iw = buf(8 * 4),
         scores = buf(Stride * 4);
    auto scratch = buf(2120 * 4), found = buf(Top * 4, 255);
    auto qkv = buf(Qstride * 2), k = buf(N * Dim), v = buf(N * Dim), scale = buf(N * 2, 127);
    auto m = buf(Heads * Splits * 4), l = buf(Heads * Splits * 4), partial = buf(Heads * Splits * Dim * 4),
         output = buf(Outs * 2);
    std::iota((uint32_t *)page.contents(), (uint32_t *)page.contents() + N / 32, 0);
    std::mt19937 rng(1234);
    for (uint32_t i = 0; i < Outs; ++i)
      ((uint16_t *)qkv.contents())[i] = floatToBf16((int(rng() % 2049) - 1024) / 1024.0f);
    for (uint32_t i = 0; i < 12; ++i)
      ((uint16_t *)iq.contents())[i] = floatToBf16(1u << i);
    ((float *)iw.contents())[0] = 1;
    std::vector<uint32_t> expected;
    // Give each winner an exactly representable score, from 1 to 2048.
    // The other keys score zero. Spread the winners across all threadgroups.
    for (uint32_t j = 0; j < Top; ++j) {
      uint32_t i = j * 64 + 17;
      expected.push_back(i);
      for (uint32_t d = 0; d < 12; ++d)
        ((uint8_t *)ik.contents())[i * 128 + d] = ((j + 1) >> d & 1) ? 0x38 : 0;
      for (uint32_t d = 0; d < Dim; ++d)
        for (auto b : {&k, &v}) {
          const auto sign = rng() & 128u;
          ((uint8_t *)b->contents())[i * Dim + d] = uint8_t(sign + 0x20 + rng() % 32);
        }
    }
    CommandGraph graph, attn;
    ops::resident::addDsaIndexerChunk(graph, iq, ik, is, iw, scores, page, scratch, found,
                                      NemoDsaIndexerParams{Rows, N - 1, N, Top, 4, 128, Stride, 8, 1.0f});
    ops::resident::addDsaMqaDecode(
        attn, qkv, k, scale, v, scale, found, m, l, partial, page, output,
        NemoDsaMqaParams{Rows, N - 1, N, Top, Heads, Dim, Qstride, Splits, 1.0f / 16});
    std::cout << "Apple GPU family " << backend.capabilities().appleGpuFamily << " n=" << N << " top=" << Top
              << " splits=" << Splits << " BF16 outputs=" << Outs << std::endl;
    using Ids = std::vector<uint32_t>;
    using Output = std::vector<uint16_t>;
    auto attention = [&]() {
      (void)backend.submitCommandAsync(attn.dispatches()).wait();
      auto *o = (uint16_t *)output.contents();
      for (uint32_t j = 0; j < Outs; ++j)
        require(std::isfinite(bf16ToFloat(o[j])), "non-finite attention");
      return Output(o, o + Outs);
    };
    std::map<Ids, Output> cases;
    std::set<Output> outputs, sortedOutputs, replays;
    uint32_t changed = 0, maxChanged = 0;
    float maxAbs = 0;
    Output first;
    // Hold Q, K and V fixed. Change only the order of the same selected keys.
    for (size_t rep = 0; rep < Reps; ++rep) {
      std::memset(found.contents(), 0xff, Top * 4);
      (void)backend.submitCommandAsync(graph.dispatches()).wait();
      auto *ids = (uint32_t *)found.contents();
      Ids raw(ids, ids + Top), sorted = raw;
      std::sort(sorted.begin(), sorted.end());
      require(sorted == expected, "set mismatch");
      for (uint32_t j = 0; j < Top; ++j)
        require(((float *)scores.contents())[expected[j]] == j + 1, "unexpected score");
      auto o = attention();
      if (rep == 0)
        first = o;
      uint32_t count = 0;
      for (uint32_t j = 0; j < Outs; ++j)
        if (first[j] != o[j]) {
          ++count;
          maxAbs = std::max(maxAbs, std::fabs(bf16ToFloat(first[j]) - bf16ToFloat(o[j])));
        }
      changed += count > 0;
      maxChanged = std::max(maxChanged, count);
      auto [match, inserted] = cases.emplace(raw, o);
      require(inserted || match->second == o, "same order changed the attention result");
      outputs.insert(o);
      std::copy(sorted.begin(), sorted.end(), ids);
      sortedOutputs.insert(attention());
    }
    // Check that a particular ordering is sufficient to repeat the result.
    uint32_t reproduced = 0;
    for (const auto &[order, saved] : cases) {
      std::copy(order.begin(), order.end(), (uint32_t *)found.contents());
      auto o = attention();
      reproduced += o == saved;
      replays.insert(o);
    }
    require(reproduced == cases.size(), "replaying an observed order changed attention");
    require(sortedOutputs.size() == 1, "stable order produced varying attention");
    require(cases.size() == 1 && outputs.size() == 1 && cases.begin()->first == expected,
            "ordered sparse decode changed across identical requests");
    require(outputs == sortedOutputs, "sparse attention no longer follows logical position order");

    // Compare the raw, unsorted output against a CPU oracle. Stress threshold
    // ties spanning groups, partial tiles, and more than 65,535 equal scores.
    for (uint32_t length : {2049u, 2303u, 2304u, 8191u, 65537u, N - 3, N}) {
      for (uint32_t bins : {1u, 2u, 13u, 4095u}) {
        auto *keys = static_cast<uint8_t *>(ik.contents());
        std::memset(keys, 0, N * 128);
        Ids hostScores(length), wanted(length);
        std::iota(wanted.begin(), wanted.end(), 0u);
        for (uint32_t i = 0; i < length; ++i) {
          hostScores[i] = rng() % bins;
          for (uint32_t bit = 0; bit < 12; ++bit)
            if ((hostScores[i] >> bit) & 1u) keys[i * 128 + bit] = 0x38;
        }
        std::stable_sort(wanted.begin(), wanted.end(),
                         [&](uint32_t a, uint32_t b) { return hostScores[a] > hostScores[b]; });
        wanted.resize(Top);
        std::sort(wanted.begin(), wanted.end());
        CommandGraph select;
        ops::resident::addDsaIndexerChunk(select, iq, ik, is, iw, scores, page, scratch, found,
            NemoDsaIndexerParams{Rows, length - 1, length, Top, 4, 128, Stride, 8, 1.0f});
        std::memset(found.contents(), 0xff, Top * 4);
        (void)backend.submitCommandAsync(select.dispatches()).wait();
        require(std::equal(wanted.begin(), wanted.end(), static_cast<uint32_t *>(found.contents())),
                "decode keys differ from the ordered CPU reference");
      }
    }
    std::cout << "28 ordered cutoff, tie and partial tile cases passed" << std::endl;
    std::cout << "runs=" << Reps << " sets_matching_CPU=" << Reps << " unique_raw_orders=" << cases.size()
              << " unique_raw_output_vectors=" << outputs.size()
              << " unique_sorted_output_vectors=" << sortedOutputs.size()
              << " raw_vectors_changed_vs_first=" << changed << " max_fields_changed_vs_first=" << maxChanged
              << " max_abs_vs_first=" << maxAbs << " order_replay_exact=" << reproduced << "/" << cases.size()
              << " replay_vectors=" << replays.size() << std::endl;
  }
}
