#pragma once

#include <cstdint>

namespace splash::ops {

// Planning is synchronous. Limit the original chunk's arithmetic to the target
// graph of a verified single-lane replay. Never carry it into draft or decode.
class MuseReplayPlan final {
public:
  static constexpr uint32_t tailRows = 32;
  explicit MuseReplayPlan(bool enabled) noexcept : previous_(active_) { active_ = enabled; }
  MuseReplayPlan(const MuseReplayPlan &) = delete;
  MuseReplayPlan &operator=(const MuseReplayPlan &) = delete;
  ~MuseReplayPlan() { active_ = previous_; }
  [[nodiscard]] static bool applies(uint32_t rows) noexcept { return rows == tailRows && active_; }

private:
  inline static thread_local bool active_ = false;
  bool previous_;
};

} // namespace splash::ops
