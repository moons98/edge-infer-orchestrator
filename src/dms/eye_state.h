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
//   alarm      : CLOSED continuously for >= alarm_s (Euro NCAP: 3 s)
//   PERCLOS    : fraction of time CLOSED over the last perclos_window_s
//   closures   : measured on the hysteresis state before debounce, so blinks are seen too:
//                < blink_max_s = blink (duration kept for the mean), microsleep_min_s .. alarm_s
//                = microsleep
//
// ear_close 0.15 sits below "eyes only looking down" (EAR ~0.19 with the camera below the face)
// and above closed eyes (~0.12), so looking down keeps OPEN and gaze stays in charge.
struct EyeStateConfig {
    float ear_close = 0.15f;
    float ear_open = 0.24f;
    double debounce_s = 0.2;
    double grace_s = 0.5;
    double alarm_s = 3.0;
    double perclos_window_s = 60.0;
    double blink_max_s = 0.5;
    double microsleep_min_s = 1.0;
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

    long blinks() const { return blinks_; }
    double mean_blink_s() const;  // over the last perclos_window_s; 0 when none
    double last_blink_s() const { return last_blink_s_; }
    long microsleeps() const { return microsleeps_; }
    bool raw_closed() const { return raw_closed_; }  // hysteresis alone (blinks and closures are timed on it)

private:
    void commit(EyeState s, double since);
    void record(double t);
    void track_closure(double t, std::optional<float> ear);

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

    bool raw_closed_ = false;  // hysteresis only, no debounce
    double raw_since_ = 0;
    long blinks_ = 0, microsleeps_ = 0;
    double last_blink_s_ = 0;
    std::deque<std::pair<double, double>> blink_log_;  // (end time, duration)
};

}  // namespace dms
