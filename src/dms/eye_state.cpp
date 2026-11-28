#include "dms/eye_state.h"

#include <algorithm>
#include <vector>

namespace dms {

namespace {
// Time thresholds compare with a microsecond of slack: frame times computed as index / fps and
// read from a file's timestamps differ in the last bits, and an exact 0.2 s boundary must not
// flip a decision between the two.
constexpr double kEps = 1e-6;
}  // namespace

const char* to_string(EyeState s) {
    switch (s) {
        case EyeState::UNKNOWN: return "UNKNOWN";
        case EyeState::OPEN: return "OPEN";
        case EyeState::CLOSED: return "CLOSED";
    }
    return "?";
}

void EyeStateMachine::commit(EyeState s, double t) {
    if (s == EyeState::CLOSED && state_ != EyeState::CLOSED) {
        // Closed time counts from the debounced closure (as the distraction timer does from the
        // debounced zone). If we come back from a short UNKNOWN gap, resume the closure in progress.
        closed_since_ = t - frozen_closed_s_;
    }
    if (s == EyeState::OPEN) {
        alarm_ = false;
        frozen_closed_s_ = 0;
    }
    if (s == EyeState::UNKNOWN && state_ == EyeState::CLOSED) frozen_closed_s_ = closed_s_;
    state_ = s;
}

void EyeStateMachine::track_closure(double t, std::optional<float> ear) {
    if (!ear) {
        // A closure interrupted by missing data is not measured.
        if (raw_closed_ && t - last_valid_t_ > cfg_.grace_s + kEps) raw_closed_ = false;
        return;
    }
    const bool closed = raw_closed_ ? *ear < cfg_.ear_open : *ear < cfg_.ear_close;
    if (closed && !raw_closed_) raw_since_ = t;
    if (!closed && raw_closed_) {
        const double d = t - raw_since_;
        if (d < cfg_.blink_max_s) {
            if (cfg_.blink_close_ratio <= 0) add_blink(t, d);  // else update_blink counts them
        } else if (d >= cfg_.microsleep_min_s && d < cfg_.debounce_s + cfg_.alarm_s) {  // shorter than an alarm
            ++microsleeps_;
        }
    }
    raw_closed_ = closed;
    while (!blink_log_.empty() && t - blink_log_.front().first > cfg_.perclos_window_s) blink_log_.pop_front();
}

void EyeStateMachine::add_blink(double t, double d) {
    ++blinks_;
    last_blink_s_ = d;
    blink_log_.emplace_back(t, d);
}

void EyeStateMachine::update_blink(double t, std::optional<float> ear) {
    if (cfg_.blink_close_ratio <= 0) return;
    while (!open_ear_.empty() && t - open_ear_.front().first > cfg_.blink_level_s) open_ear_.pop_front();
    if (!ear) {
        dip_ = false;  // a dip interrupted by missing data is not a blink
        return;
    }
    // Open-eye level: median of the recent samples outside dips; needs half a second of them.
    float level = 0;
    if (open_ear_.size() >= 15) {
        std::vector<float> v;
        v.reserve(open_ear_.size());
        for (const auto& s : open_ear_) v.push_back(s.second);
        std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
        level = v[v.size() / 2];
        // Only from clearly open eyes: with the eyes closed or looking down the level would
        // follow them down and count their small wobbles as blinks.
        if (level < cfg_.ear_open) level = 0;
    }
    if (dip_) {
        if (level > 0 && *ear > cfg_.blink_open_ratio * level) {
            dip_ = false;
            const double d = t - dip_since_;
            if (d < cfg_.blink_max_s) add_blink(t, d);
        } else if (t - dip_since_ > cfg_.blink_max_s + 1.0) {
            // Eyes stayed low (closed, or looking down): let the level follow instead of
            // waiting forever for the old one.
            dip_ = false;
            open_ear_.clear();
        }
    } else if (level > 0 && *ear < cfg_.blink_close_ratio * level) {
        dip_ = true;
        dip_since_ = t;
    }
    if (!dip_) open_ear_.emplace_back(t, *ear);
}

double EyeStateMachine::mean_blink_s() const {
    if (blink_log_.empty()) return 0;
    double s = 0;
    for (const auto& b : blink_log_) s += b.second;
    return s / static_cast<double>(blink_log_.size());
}

void EyeStateMachine::update(double t, std::optional<float> ear) {
    track_closure(t, ear);  // before last_valid_t_ moves
    EyeState raw;
    if (ear) {
        last_valid_t_ = t;
        const float thr = state_ == EyeState::CLOSED ? cfg_.ear_open : cfg_.ear_close;
        raw = *ear < thr ? EyeState::CLOSED : EyeState::OPEN;
    } else {
        raw = t - last_valid_t_ > cfg_.grace_s + kEps ? EyeState::UNKNOWN : state_;
    }

    if (raw != candidate_) {
        candidate_ = raw;
        candidate_since_ = t;
    }
    // UNKNOWN commits immediately (grace already applied); OPEN/CLOSED need to hold.
    if (candidate_ != state_ && (candidate_ == EyeState::UNKNOWN || t - candidate_since_ >= cfg_.debounce_s - kEps))
        commit(candidate_, t);

    if (state_ == EyeState::CLOSED) {
        closed_s_ = t - closed_since_;
        if (closed_s_ >= cfg_.alarm_s - kEps) alarm_ = true;
    } else if (state_ == EyeState::OPEN) {
        closed_s_ = 0;
    }
    // UNKNOWN: closed_s_ frozen, alarm kept as is.
    record(t);
}

void EyeStateMachine::record(double t) {
    const double dt = last_t_ < 0 ? 0 : t - last_t_;
    last_t_ = t;
    if (state_ != EyeState::UNKNOWN) history_.push_back({t, dt, state_ == EyeState::CLOSED});
    while (!history_.empty() && t - history_.front().t > cfg_.perclos_window_s) history_.pop_front();
}

double EyeStateMachine::perclos() const {
    double total = 0, closed = 0;
    for (const auto& s : history_) {
        total += s.dt;
        if (s.closed) closed += s.dt;
    }
    return total > 0 ? closed / total : 0;
}

}  // namespace dms
