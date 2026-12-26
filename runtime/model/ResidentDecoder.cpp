#include "model/ResidentDecoder.hpp"

#include "AwakeClock.hpp"
#include "StderrLine.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace splash::model {
namespace {

constexpr uint32_t kEnd = 2, kTools = 5, kCall = 9, kArgs = 32, kThink = 34, kEndThink = 35, kText = 1000;

class Step final : public ModelBatchTicket {
public:
  Step(uint64_t requestId, NemoChonkModel &model, ModelTelemetry &metrics)
      : model(model), telemetry(metrics) {
    result.requestId = requestId;
  }

  bool ready() const noexcept override { return !pending || pending->ticket.ready(); }

  std::vector<ModelStepResult> wait() override {
    double gpu = priorGpuSeconds;
    if (pending) {
      gpu += model.finishChunk(*pending).gpuSeconds;
      pending.reset();
    }
    if (finish) finish(result);
    timing.wallMilliseconds = awakeMilliseconds() - started;
    if (result.consumedPromptTokens) {
      telemetry.targetPrefillRows += result.consumedPromptTokens;
      telemetry.totalPrefillGpuSeconds += telemetry.lastPrefillGpuSeconds = gpu;
      telemetry.totalPrefillWallSeconds += telemetry.lastPrefillWallSeconds = timing.wallMilliseconds / 1000.0;
    } else {
      telemetry.totalDecodeGpuSeconds += telemetry.lastDecodeGpuSeconds = gpu;
      telemetry.totalDecodeWallSeconds += telemetry.lastDecodeWallSeconds = timing.wallMilliseconds / 1000.0;
    }
    return {std::move(result)};
  }

  CommandSample sample() const noexcept override { return timing; }

  NemoChonkModel &model;
  ModelTelemetry &telemetry;
  double started = awakeMilliseconds();
  double priorGpuSeconds = 0.0;
  CommandSample timing;
  std::optional<NemoPendingCommand> pending;
  ModelStepResult result;
  std::function<void(ModelStepResult &)> finish;
};

} // namespace

// KV pages already have a lifetime in the engine cache. Keep only the matching
// recurrent tensors here, in FP32 and independent of the live sequence.
struct ResidentDecoder::Replay final : StateReservation, CompositeState {
  explicit Replay(NemoChonkModel &owner, metal::MetalBuffer storage)
      : owner(owner), storage(std::move(storage)) {}

  uint64_t bytes() const noexcept override { return storage.allocatedBytes(); }
  void seal(uint32_t tokens) {
    if (boundary || !tokens || tokens % kv::kPageTokens || tokens != owner.length())
      throw std::logic_error("invalid resident state capture boundary");
    owner.captureState({static_cast<uint8_t *>(storage.contents()), storage.sizeBytes()});
    boundary = tokens;
  }

  NemoChonkModel &owner;
  metal::MetalBuffer storage;
  uint32_t boundary = 0;
};

struct ResidentDecoder::Sequence final {
  explicit Sequence(const ModelRequest &request)
      : sampling(request.sampling),
        random(sampling.seed),
        constrained(request.constraint == ConstraintMode::TokenMask),
        ignoreEos((request.flags & RequestIgnoreEndOfSequence) != 0),
        tools(std::ranges::find(request.prompt, kTools) != request.prompt.end()),
        thinking(!request.prompt.empty() && request.prompt.back() == kThink),
        scoreTokens(request.scoreTokens.begin(), request.scoreTokens.end()) {
    if (request.thinkingBudget) budget = *request.thinkingBudget;
  }

  SamplingParameters sampling;
  std::mt19937_64 random;
  bool constrained = false;
  bool ignoreEos = false;
  bool tools = false;
  bool thinking = false;
  std::optional<ThinkingBudget> budget;
  uint32_t prefill = 0;
  uint32_t limit = 0;
  uint32_t generated = 0;
  std::vector<uint32_t> mask;
  std::vector<uint32_t> scoreTokens;
  std::unordered_map<uint32_t, uint32_t> counts;
  bool gpuArgmaxValid = false;

  bool hasPenalties() const noexcept {
    return sampling.presencePenalty != 0.0F || sampling.frequencyPenalty != 0.0F || sampling.repetitionPenalty != 1.0F;
  }

  uint32_t allowMask() const noexcept {
    uint32_t m = 0u;
    if (!ignoreEos) m |= NEMO_ALLOW_END;
    if (thinking) m |= NEMO_ALLOW_END_THINK;
    if (tools && !thinking) m |= NEMO_ALLOW_CALL | NEMO_ALLOW_ARGS;
    return m;
  }

  bool canUseGpuArgmax() const noexcept {
    return gpuArgmaxValid && sampling.temperature == 0.0F && !constrained && !hasPenalties() &&
           !(thinking && budget && generated >= budget->tokens);
  }

  bool tokenAllowed(uint32_t id) const noexcept {
    if (id < kText && !(id == kEnd && !ignoreEos) && !(id == kEndThink && thinking) &&
        !(tools && !thinking && (id == kCall || id == kArgs))) {
      return false;
    }
    return !constrained || (mask[id / 32] & (1u << (id % 32))) != 0;
  }

  double adjustedScore(uint32_t id, float raw) const {
    double score = raw;
    if (!std::isfinite(score)) throw std::runtime_error("nonfinite target logits");
    if (!counts.empty()) {
      if (const auto it = counts.find(id); it != counts.end()) {
        score = score > 0.0 ? score / sampling.repetitionPenalty : score * sampling.repetitionPenalty;
        score -= sampling.presencePenalty + static_cast<double>(it->second) * sampling.frequencyPenalty;
      }
    }
    return score;
  }

  void accept(uint32_t token, ModelStepResult &result) {
    if (token == kEndThink || (thinking && budget && (token == budget->end.back() || token == budget->alsoEnds)))
      thinking = false;
    if (hasPenalties()) ++counts[token];
    result.outputTokens.push_back(token);
    ++generated;
  }

  std::optional<uint32_t> sample(std::span<const float> logits) {
    if (thinking && budget && generated >= budget->tokens) {
      const uint32_t token = budget->end.at(generated - budget->tokens);
      return tokenAllowed(token) ? std::optional{token} : std::nullopt;
    }
    const auto &p = sampling;
    double bestScore = -INFINITY;
    uint32_t bestId = 0;
    for (uint32_t id = 0; id < logits.size(); ++id) {
      if (!tokenAllowed(id)) continue;
      const double score = adjustedScore(id, logits[id]);
      if (score > bestScore) {
        bestScore = score;
        bestId = id;
      }
    }
    if (!std::isfinite(bestScore)) return std::nullopt;
    if (p.temperature == 0.0F) return bestId;

    // O(N) threshold pre-filter before sorting (avoids O(V log V) sort over 262K vocab).
    struct Candidate {
      uint32_t id;
      double score;
    };
    const double cutoff = bestScore + p.temperature * std::log(std::max<double>(p.minP, 1e-8));
    std::vector<Candidate> candidates;
    candidates.reserve(256);
    for (uint32_t id = 0; id < logits.size(); ++id) {
      if (!tokenAllowed(id)) continue;
      const double score = adjustedScore(id, logits[id]);
      if (score >= cutoff) candidates.push_back({id, score});
    }
    if (candidates.empty()) candidates.push_back({bestId, bestScore});
    auto higher = [](const Candidate &a, const Candidate &b) {
      return a.score == b.score ? a.id < b.id : a.score > b.score;
    };
    if (p.topK && p.topK < candidates.size()) {
      std::partial_sort(candidates.begin(), candidates.begin() + p.topK, candidates.end(), higher);
      candidates.resize(p.topK);
    } else {
      std::sort(candidates.begin(), candidates.end(), higher);
    }
    double total = 0.0;
    std::vector<Candidate> dist;
    dist.reserve(candidates.size());
    for (const auto &c : candidates) {
      const double weight = std::exp((c.score - bestScore) / p.temperature);
      if (weight >= p.minP) {
        total += weight;
        dist.push_back({c.id, weight});
      }
    }
    if (dist.empty()) return bestId;
    double kept = 0.0;
    size_t keepCount = 0;
    const double topCutoff = total * p.topP;
    for (size_t i = 0; i < dist.size(); ++i) {
      kept += dist[i].score;
      keepCount = i + 1;
      if (kept >= topCutoff) break;
    }
    dist.resize(keepCount);
    const double draw = std::generate_canonical<double, 53>(random) * kept;
    double acc = 0.0;
    for (const auto &c : dist) {
      acc += c.score;
      if (draw <= acc) return c.id;
    }
    return dist.back().id;
  }
};

ResidentDecoder::ResidentDecoder(metal::MetalBackend &backend, const std::filesystem::path &directory, uint32_t context,
                                 bool aneEnabled, metal::AllocationAdmission admit)
    : backend_(backend), admit_(std::move(admit)), pages_(NemoChonkModel::pageCount(context)),
      model_(backend, directory, NemoChonkModel::optionsForServing(context, aneEnabled, &backend.capabilities())) {
  logLine("Nano prefill configured rows=", model_.options().maxChunkRows);
  model_.prepareServingPipelines();
}

ResidentDecoder::~ResidentDecoder() = default;

uint64_t ResidentDecoder::bytesPerPage(kv::PageForm form) const noexcept {
  return form == kv::PageForm::Full ? NemoChonkModel::pageBytes(model_.options().bf16Kv) : 0;
}

metal::AllocationResult ResidentDecoder::allocateExtent(uint32_t extent, kv::PageForm form) {
  if (extent || allocated_ || form != kv::PageForm::Full) throw std::logic_error("invalid target extent");
  allocated_ = true;
  return {};
}

void ResidentDecoder::releaseExtent(uint32_t extent) {
  if (extent || !allocated_) throw std::logic_error("invalid target extent");
  allocated_ = false;
}

void ResidentDecoder::copyPages(std::span<const kv::PageCopy> copies) {
  if (!allocated_) throw std::logic_error("copy of a released target page");
  for (const auto &copy : copies) model_.copyPage(copy.from, copy.to);
}

void ResidentDecoder::clearPages(std::span<const uint32_t> pages) {
  if (!allocated_) throw std::logic_error("clear of a released target page");
  for (const auto page : pages) model_.clearPage(page);
}

CommandLimits ResidentDecoder::commandLimits() const noexcept {
  const bool gpu = !model_.options().aneMixer && !model_.options().aneFfn;
  const uint32_t rows = model_.options().maxChunkRows;
  constexpr uint32_t block = NemoChonkModel::defaultChunkRows;
  return {.commandRows = rows, .lanes = 1, .startPrefillAtAlignment = gpu,
          .prefillBlockRows = gpu && rows > block ? block : 0u};
}

CommandWork ResidentDecoder::prefillWork(std::span<const PrefillLane> lanes, uint32_t, uint32_t) const {
  CommandWork work;
  const uint64_t topK = model_.config().idxTopK ? uint64_t{model_.config().idxTopK} : 2048ULL;
  for (const PrefillLane &lane : lanes) {
    // 32/40 layers are O(1) GDP and 8/40 DSA layers are capped at top_k keys per row,
    // so prefill time scales linearly with rows rather than quadratically with position.
    work.attentionPairs += uint64_t{lane.rows} * topK;
  }
  work.layerAttentionPairs = work.attentionPairs;
  return work;
}

uint32_t ResidentDecoder::prefillCommandBuffers() const noexcept {
  // Joined GPU chunks split at ten-layer boundaries. Keep the existing
  // allowances for ANE and the original single-block configuration.
  if (model_.aneMixer() || model_.aneFfn()) return 8u;
  return commandLimits().prefillBlockRows ? 4u : 2u;
}

uint32_t ResidentDecoder::prefillTailAlignment() const noexcept {
  return (model_.aneMixer() || model_.aneFfn()) ? 256u : 128u;
}

StateAdmission ResidentDecoder::begin(const ModelRequest &request) {
  if (active_) return {.lane = {}, .failure = StateFailure::ConcurrencyLimit};
  sequences_.emplace(request.id, std::make_unique<Sequence>(request));
  return resume(request);
}

void ResidentDecoder::suspend(uint64_t id) {
  if (active_ != id) throw std::logic_error("unknown resident sequence");
  active_.reset();
}

StateAdmission ResidentDecoder::resume(const ModelRequest &request) {
  if (active_) return {.lane = {}, .failure = StateFailure::ConcurrencyLimit};
  auto &sequence = *sequences_.at(request.id);
  sequence.prefill = static_cast<uint32_t>(request.prompt.size());
  sequence.limit = request.maxNewTokens;
  sequence.gpuArgmaxValid = false;
  model_.reset();
  active_ = request.id;
  return {.lane = 0};
}

void ResidentDecoder::end(uint64_t id) {
  if (active_ == id) active_.reset();
  sequences_.erase(id);
}

std::unique_ptr<StateRestore> ResidentDecoder::beginRestore(uint64_t id, uint32_t boundary,
                                                            std::shared_ptr<const CompositeState> state, bool,
                                                            std::function<void()>) {
  const auto *saved = dynamic_cast<const Replay *>(state.get());
  if (active_ != id || !saved || &saved->owner != &model_ || !boundary || boundary != saved->boundary ||
      boundary >= sequences_.at(id)->prefill)
    throw std::logic_error("invalid resident state restore");
  model_.restoreState(boundary, {static_cast<const uint8_t *>(saved->storage.contents()), saved->storage.sizeBytes()});
  sequences_.at(id)->gpuArgmaxValid = false;
  return {};
}

std::shared_ptr<ResidentDecoder::Replay> ResidentDecoder::reserveReplay(uint64_t id, uint32_t tokens,
                                                                      metal::AllocationFailure &refusal) {
  if (active_ != id || !tokens || tokens % kv::kPageTokens)
    throw std::logic_error("invalid resident state reservation");
  const auto slot = std::ranges::find_if(replays_, [](const auto &entry) { return entry.expired(); });
  if (slot == replays_.end()) {
    refusal = metal::AllocationFailure::EngineBudget;
    return {};
  }
  const uint64_t bytes = model_.stateSnapshotBytes();
  std::shared_ptr<Replay> state;
  const auto result = admit_(bytes, [&] {
    state = std::make_shared<Replay>(
        model_, backend_.allocateBuffer(bytes, metal::BufferStorage::Shared, "nemochonk/gdp-replay"));
  });
  refusal = result.failure;
  if (!result) return {};
  *slot = state;
  return state;
}

std::shared_ptr<StateReservation> ResidentDecoder::reserveState(uint64_t id, uint32_t tokens,
                                                               metal::AllocationFailure &refusal) {
  return reserveReplay(id, tokens, refusal);
}

std::shared_ptr<const CompositeState> ResidentDecoder::snapshot(uint64_t id) {
  metal::AllocationFailure refusal{};
  auto state = reserveReplay(id, model_.length(), refusal);
  if (state) state->seal(model_.length());
  return state;
}

std::optional<std::string> ResidentDecoder::provideMask(uint64_t id, std::span<const uint32_t> words,
                                                        std::span<const uint32_t>) {
  if (active_ != id || !sequences_.at(id)->constrained || words.size() != NemoChonkModel::vocabulary / 32)
    return "invalid mask for one target row";
  sequences_.at(id)->mask.assign(words.begin(), words.end());
  return {};
}

std::unique_ptr<ModelBatchTicket> ResidentDecoder::submit(const BatchPlan &plan, std::span<const ModelBatchItem> items,
                                                          std::function<void()> completion) {
  if (items.size() != 1 || active_ != items.front().requestId || items.front().logicalPosition != model_.length())
    throw std::logic_error("unexpected target sequence position");
  const auto &item = items.front();
  auto &s = *sequences_.at(item.requestId);
  auto step = std::make_unique<Step>(item.requestId, model_, telemetry_);
  auto &result = step->result;
  if (plan.kind == WorkKind::Prefill) {
    result.consumedPromptTokens = item.tokenCount;
    const bool last = model_.length() + item.tokenCount == s.prefill;
    const PrefillLane lane{model_.length(), item.tokenCount};
    step->timing.work = prefillWork({&lane, 1}, 0, 1);
    // A scheduler chunk can cross a page-aligned replay boundary. Finish
    // only the prefix up to that boundary before copying the recurrent state.
    // Keep all copies private to this ticket until the whole step commits.
    const uint32_t end = model_.length() + item.tokenCount;
    uint32_t consumed = 0;
    std::shared_ptr<Replay> tail;
    for (const auto &capture : item.stateCaptures) {
      auto state = std::dynamic_pointer_cast<Replay>(capture.reservation);
      if (!state || &state->owner != &model_ || state->boundary || tail ||
          capture.tokens <= model_.length() || capture.tokens > end)
        throw std::logic_error("invalid resident prefill capture");
      if (capture.tokens == end) {
        tail = std::move(state);
        continue;
      }
      const uint32_t rows = capture.tokens - model_.length();
      auto part = model_.submitChunk(item.inputTokens.subspan(consumed, rows), false, item.pageTable);
      step->priorGpuSeconds += model_.finishChunk(part).gpuSeconds;
      consumed += rows;
      state->seal(capture.tokens);
      result.capturedStates.push_back(std::move(state));
    }
    s.gpuArgmaxValid = last;
    step->pending = model_.submitChunk(item.inputTokens.subspan(consumed), last, item.pageTable,
                                       std::move(completion), s.allowMask());
    const bool score = last && !s.scoreTokens.empty();
    if (tail || score) {
      step->finish = [this, &s, score, end, tail = std::move(tail)](ModelStepResult &r) {
        if (tail) {
          tail->seal(end);
          r.capturedStates.push_back(tail);
        }
        if (score) {
          const auto logits = model_.logits();
          for (uint32_t token : s.scoreTokens) r.scoreLogits.push_back(logits[token]);
          r.finished = true;
        }
      };
    }
    if (last && !score && s.constrained && s.mask.empty()) result.nextDecodeStage = DecodeStage::ApplyInitialMask;
    return step;
  }
  if (s.constrained && s.mask.empty()) throw std::logic_error("target decode without a mask");
  std::optional<uint32_t> token;
  if (s.canUseGpuArgmax()) {
    bool nonfinite = false;
    const uint32_t best = model_.argmaxToken(&nonfinite);
    if (nonfinite) throw std::runtime_error("nonfinite target logits");
    if (best != UINT32_MAX) token = best;
  } else {
    token = s.sample(model_.logits());
  }
  s.mask.clear();
  if (!token) {
    result.failure = "no token satisfies the output constraint";
  } else if (*token == kEnd) {
    result.finished = true;
  } else {
    s.accept(*token, result);
    if (s.generated == s.limit) {
      result.outputTokensWithoutKv = 1;
    } else {
      s.gpuArgmaxValid = true;
      step->pending =
          model_.submitChunk(result.outputTokens, true, item.pageTable, std::move(completion), s.allowMask());
      if (s.constrained) result.nextDecodeStage = DecodeStage::ApplyInitialMask;
    }
  }
  return step;
}

} // namespace splash::model
