# Splash documentation

These documents run from using Splash to working on it:

- [Server](server.md): building and running Splash, its server's options, where
  models are kept, API model aliases, reasoning and thinking settings, agent
  launchers, and upgrading.
- [API](api.md): the endpoints, request fields and limits, sampling, streaming,
  tool calls, structured output, images and PDFs, status and errors.
- [Models](models.md): the model formats Splash loads, drafts, vision, chat
  templates, local model files and Splash packages.
- [Internals](internals.md): the code's boundaries, installation, weight
  loading, kernels, sparse attention, Neural Engine prefill, host steps,
  residency, admission and eviction, sliding windows, the disk tier, the native
  protocol, and failures.
- [Validate](validate.md): the checks, the release check and local benchmarks.
- [Package](package.md): the release archive and bottle, the desktop app, its
  updates and releases, and private test releases.
- [Performance](performance.md): measurements and how they were made.
- [Published 128K settings](../README.md#settings-for-the-published-128k-runs) lists the options and defaults for all three models.
- [Qwen4 and Muse reply speed](reply-128k.md) compares the earlier and updated decode paths.
- [Qwen4 prefill](qwen4-prefill-128k.md) measures prepared AF8G64 weights and the two-row GDN scan.
- [Cold and cached answers](replay-128k.md) describes the RAM and SSD replay checks.
- [Mistral 5 Nano prefill at 128K](nano-prefill-128k.md) covers Q8_0 weight reuse, larger prefill chunks, memory use and RAM replay on the 48-core M1 Ultra.
- [M1 Ultra vs M1 Max at 128K](m1-studio-128k.md) compares prompt processing, generation, first-token latency and cache reuse on two Mac Studios.
- [Quants](quants.md): choosing a quant by memory, closeness to bf16 and
  speed, with measurements per model.

Building from source needs Apple Silicon with macOS 26.4+, Xcode 26 or newer,
Python 3.12–3.14, and a Metal 4 compiler with `uint4b_format` tensor support.
The macOS 26.2 SDK can compile the host code, but Xcode 26.2's default Metal
component cannot compile the kernels; select a newer Metal toolchain when
using that SDK. Packaged users need none of these development tools.
