// Exercise the resident Nano GDP prefill and decode kernels without model files.
// Compare a single prefill with a split inside a four-row scan tile. Each trial
// starts from the same nonzero recurrent state and ends with fused decode.
#include "LinearNumerics.hpp"
#include "TestBuffers.hpp"
#include "ops/ResidentOps.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

using namespace splash;
using namespace splash::metal;
using namespace splash::test;

int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc != 2) {
      std::cerr << "Usage: nano-gdp splash.metallib\n";
      return 2;
    }
    MetalBackend backend(argv[1]);
    constexpr uint32_t Heads = 24, K = 128, V = 64, Rank = 3, Taps = 4;
    constexpr uint32_t Channels = Heads * (K + Rank * (K + V)), Inner = Heads * V;
    constexpr uint32_t QStride = Channels + Inner, BAStride = 128;
    constexpr uint32_t Prefill = 512, Split = 257, Decode = 8, Rows = Prefill + Decode, Trials = 100;
    std::mt19937 rng(125);
    auto randomFloat = [&] { return (int(rng() % 2049) - 1024) / 1024.0f; };
    auto floats = [&](size_t count, float bias, float scale) {
      auto buffer = sharedBuffer(backend, count * sizeof(float));
      auto *ptr = static_cast<float *>(buffer.contents());
      for (size_t i = 0; i < count; ++i)
        ptr[i] = bias + scale * randomFloat();
      return buffer;
    };
    auto input = [&](uint32_t stride) {
      auto buffer = sharedBuffer(backend, Rows * stride * sizeof(uint16_t));
      auto *ptr = static_cast<uint16_t *>(buffer.contents());
      // Alternate magnitudes to expose any reuse of a neighbouring row's normalization.
      for (uint32_t t = 0; t < Rows; ++t)
        for (uint32_t i = 0; i < stride; ++i)
          ptr[t * stride + i] = floatToBf16((t % 2 ? 4.0f : 0.25f) * randomFloat());
      return buffer;
    };
    const auto qkvg = input(QStride), ba = input(BAStride);
    const auto weights = floats(Channels * Taps, 0, 0.5f), a = floats(Heads, -0.25f, 0.125f),
               dt = floats(Heads, 0, 0.25f), norm = floats(Inner, 1, 0.5f);
    const auto initialConv = floats(Channels * (Taps - 1), 0, 0.5f), initialState = floats(Inner * K, 0, 0.25f);
    const auto conv = sharedBuffer(backend, initialConv.sizeBytes()),
               state = sharedBuffer(backend, initialState.sizeBytes());
    auto scratch = [&](size_t stride) { return sharedBuffer(backend, Prefill * stride * sizeof(float)); };
    const auto prep = scratch(Channels), beta = scratch(Heads * Rank), decay = scratch(Heads),
               raw = scratch(Inner);
    const auto output = sharedBuffer(backend, Rows * Inner * sizeof(uint16_t));
    auto append = [&](CommandGraph &graph, uint32_t offset, uint32_t count) {
      auto slice = [&](const MetalBuffer &buffer, uint32_t stride) {
        const size_t bytes = stride * sizeof(uint16_t);
        return buffer.view(offset * bytes, count * bytes);
      };
      const auto q = slice(qkvg, QStride), b = slice(ba, BAStride), out = slice(output, Inner);
      const NemoGdpParams params{count, Heads, K, V, Rank, Taps, Channels, QStride, BAStride, 1e-5f};
      if (count == 1)
        ops::resident::addGdpDecodeFused(graph, q, b, weights, a, dt, norm, conv, state, out, params);
      else
        ops::resident::addGdpPrefill(graph, q, b, weights, a, dt, norm, conv, state, prep, beta, decay, raw,
                                     out, params);
    };
    CommandGraph full, split;
    append(full, 0, Prefill);
    append(split, 0, Split);
    append(split, Split, Prefill - Split);
    for (uint32_t i = Prefill; i < Rows; ++i) {
      append(full, i, 1);
      append(split, i, 1);
    }
    std::vector<uint16_t> expectedOutput;
    std::vector<float> expectedState;
    for (uint32_t run = 0; run < Trials; ++run) {
      std::memcpy(conv.contents(), initialConv.contents(), conv.sizeBytes());
      std::memcpy(state.contents(), initialState.contents(), state.sizeBytes());
      std::memset(output.contents(), 0xff, output.sizeBytes());
      const auto &graph = run % 2 ? split : full;
      (void)backend.submitCommandAsync(graph.dispatches()).wait();
      const auto *result = static_cast<const uint16_t *>(output.contents());
      const auto *ssm = static_cast<const float *>(state.contents());
      const auto *history = static_cast<const float *>(conv.contents());
      const auto *tokens = static_cast<const uint16_t *>(qkvg.contents());
      for (uint32_t i = 0; i < Taps - 1; ++i)
        for (uint32_t c = 0; c < Channels; ++c)
          require(history[i * Channels + c] == bf16ToFloat(tokens[(Rows - Taps + 1 + i) * QStride + c]),
                  "incorrect convolution history");
      if (run == 0) {
        expectedOutput.assign(result, result + Rows * Inner);
        expectedState.assign(ssm, ssm + Inner * K);
        for (const auto value : expectedOutput)
          require(std::isfinite(bf16ToFloat(value)), "nonfinite GDP output");
        for (const auto value : expectedState)
          require(std::isfinite(value), "nonfinite GDP state");
        require(std::memcmp(state.contents(), initialState.contents(), state.sizeBytes()) != 0,
                "GDP state unchanged");
      } else {
        require(std::memcmp(expectedOutput.data(), result, output.sizeBytes()) == 0, "GDP output changed");
        require(std::memcmp(expectedState.data(), ssm, state.sizeBytes()) == 0, "GDP recurrent state changed");
      }
    }
    std::cout << "Nano GDP passed " << Trials
              << " trials (single and split prefill, fused decode, exact output, "
              << "recurrent state and convolution history)\n";
  }
}
