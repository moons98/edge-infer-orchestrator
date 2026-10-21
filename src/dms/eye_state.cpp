#include "dms/eye_state.h"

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

void EyeStateMachine::commit(EyeState s, double since) {
    if (s == EyeState::CLOSED && state_ != EyeState::CLOSED) {
        // Count the debounce window as closed time. If we come back from a short
        // UNKNOWN gap, resume the closure that was in progress.
        closed_since_ = since - frozen_closed_s_;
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
            ++blinks_;
            last_blink_s_ = d;
            blink_log_.emplace_back(t, d);
        } else if (d >= cfg_.microsleep_min_s && d < cfg_.alarm_s) {
            ++microsleeps_;
        }
    }
    raw_closed_ = closed;
    while (!blink_log_.empty() && t - blink_log_.front().first > cfg_.perclos_window_s) blink_log_.pop_front();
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
        commit(candidate_, candidate_since_);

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
