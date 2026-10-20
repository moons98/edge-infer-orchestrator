#pragma once

#include <deque>
#include <optional>

namespace dms {

// Eye-closure state machine driven by timestamps, not frame counts, so it behaves
// the same whatever rate the landmark model runs at.
//
//   hysteresis : CLOSED when EAR < ear_close, back to OPEN only when EAR > ear_open
//   debounce   : a new raw state must hold for debounce_s before it is committed
//                (filters blinks, ~100-400 ms)
//   missing    : no valid EAR (no face / stale result). Short gaps (< grace_s) keep the
//                current state; longer gaps go UNKNOWN and freeze the closed timer.
//   alarm      : CLOSED continuously for >= alarm_s
//   PERCLOS    : fraction of time CLOSED over the last perclos_window_s
struct EyeStateConfig {
    float ear_close = 0.18f;
    float ear_open = 0.24f;
    double debounce_s = 0.2;
    double grace_s = 0.5;
    double alarm_s = 10.0;
    double perclos_window_s = 60.0;
};

enum class EyeState { UNKNOWN, OPEN, CLOSED };
const char* to_string(EyeState s);

class EyeStateMachine {
public:
    explicit EyeStateMachine(EyeStateConfig cfg = {}) : cfg_(cfg) {}

    // t: source timestamp in seconds. ear: mean EAR of both eyes, or nullopt if unavailable.
    void update(double t, std::optional<float> ear);

    EyeState state() const { return state_; }
    double closed_duration() const { return closed_s_; }  // current continuous closure
    bool alarm() const { return alarm_; }
    double perclos() const;
    const EyeStateConfig& config() const { return cfg_; }

private:
    void commit(EyeState s, double since);
    void record(double t);

    EyeStateConfig cfg_;
    EyeState state_ = EyeState::UNKNOWN;
    EyeState candidate_ = EyeState::UNKNOWN;
    double candidate_since_ = 0;
    double closed_since_ = 0;
    double closed_s_ = 0;
    double frozen_closed_s_ = 0;  // closure accumulated before an UNKNOWN gap
    double last_valid_t_ = -1e9;
    double last_t_ = -1;
    bool alarm_ = false;

    struct Sample { double t, dt; bool closed; };
    std::deque<Sample> history_;
};

}  // namespace dms
