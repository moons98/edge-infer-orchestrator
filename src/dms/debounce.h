#pragma once

#include <algorithm>
#include <optional>

namespace dms {

// A boolean that changes only after its input has disagreed with it continuously for on_s
// (false -> true) or off_s (true -> false). Timestamps, not frame counts, so the result does
// not depend on the update rate. A missing input (nullopt) holds the value and restarts the wait.
class DelayedBool {
public:
    DelayedBool(double on_s, double off_s, bool initial = false) : on_s_(on_s), off_s_(off_s), value_(initial) {}

    bool update(double t, std::optional<bool> in) {
        if (!in || *in == value_) {
            pending_ = false;
            return value_;
        }
        if (!pending_) {
            pending_ = true;
            since_ = t;
        }
        if (t - since_ >= (value_ ? off_s_ : on_s_) - 1e-9) {
            value_ = *in;
            pending_ = false;
        }
        return value_;
    }

    bool value() const { return value_; }
    // How far along a pending change is, 0..1 (0 when the input agrees with the value).
    double progress(double t) const {
        if (!pending_) return 0;
        const double need = value_ ? off_s_ : on_s_;
        return need > 0 ? std::min(1.0, (t - since_) / need) : 1.0;
    }
    void reset(bool v = false) {
        value_ = v;
        pending_ = false;
    }

private:
    double on_s_, off_s_;
    bool value_;
    bool pending_ = false;
    double since_ = 0;
};

// Two thresholds: becomes true above `on`, false again only below `off` (off < on).
class Hysteresis {
public:
    Hysteresis(float on, float off) : on_(on), off_(off) {}
    bool update(float x) {
        if (state_ ? x < off_ : x > on_) state_ = !state_;
        return state_;
    }
    bool value() const { return state_; }
    void reset() { state_ = false; }

private:
    float on_, off_;
    bool state_ = false;
};

}  // namespace dms
