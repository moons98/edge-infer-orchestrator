#include "dms/gaze_zone.h"

#include <algorithm>
#include <cmath>

namespace dms {

namespace {

float median(std::vector<float> v) {
    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
    return v[v.size() / 2];
}

}  // namespace

void Baseline::reset() {
    ready_ = false;
    last_sample_t_ = ready_t_ = restart_t_ = -1;
    restart_ = Restart::NONE;
    win_.clear();
    has_gaze2_ = false;
}

const char* to_string(Baseline::Restart r) {
    switch (r) {
        case Baseline::Restart::NONE: return "NONE";
        case Baseline::Restart::MOVED: return "MOVED";
        case Baseline::Restart::LOST: return "LOST";
    }
    return "?";
}

double Baseline::progress(double t) const {
    if (ready_) return 1;
    if (win_.empty()) return 0;
    return std::min(1.0, (t - win_.front().t) / cfg_.calib_s);
}

namespace {

Angles median_of(const std::vector<Angles>& v) {
    std::vector<float> ys, ps;
    for (const auto& s : v) {
        ys.push_back(s.yaw);
        ps.push_back(s.pitch);
    }
    return {median(ys), median(ps)};
}

// 90th percentile distance from the median: a few outlier frames (PnP spikes) are tolerated.
float spread(const std::vector<Angles>& v, Angles m) {
    std::vector<float> d;
    for (const auto& s : v) d.push_back(std::hypot(s.yaw - m.yaw, s.pitch - m.pitch));
    std::nth_element(d.begin(), d.begin() + d.size() * 9 / 10, d.end());
    return d[d.size() * 9 / 10];
}

}  // namespace

void Baseline::update(double t, std::optional<Angles> head, std::optional<Angles> gaze, std::optional<Angles> gaze2) {
    if (ready_ || !head) return;  // no face: caught by the gap check when it comes back
    if (!win_.empty() && t - last_sample_t_ > cfg_.max_gap_s + 1e-6) {
        win_.clear();
        restart_ = Restart::LOST;
        restart_t_ = t;
    }
    last_sample_t_ = t;
    win_.push_back({t, *head, gaze, gaze2});

    std::vector<Angles> heads;
    for (const auto& s : win_) heads.push_back(s.head);
    Angles m = median_of(heads);
    if (spread(heads, m) > cfg_.max_head_spread_deg) {
        // Moved: drop from the old end until the rest is still again.
        while (heads.size() > 1 && spread(heads, m) > cfg_.max_head_spread_deg) {
            win_.pop_front();
            heads.erase(heads.begin());
            m = median_of(heads);
        }
        restart_ = Restart::MOVED;
        restart_t_ = t;
    }
    if (t - win_.front().t < cfg_.calib_s - 1e-6) return;

    std::vector<Angles> gazes;
    for (const auto& s : win_)
        if (s.gaze) gazes.push_back(*s.gaze);
    // Eyes closed through most of it: keep collecting until there is enough gaze to go on.
    if (gazes.size() < win_.size() / 2) return;
    head_ = m;
    gaze_ = median_of(gazes);
    std::vector<Angles> gazes2;
    for (const auto& s : win_)
        if (s.gaze2) gazes2.push_back(*s.gaze2);
    has_gaze2_ = !gazes2.empty();
    if (has_gaze2_) gaze2_ = median_of(gazes2);
    ready_ = true;
    ready_t_ = t;
}

const char* to_string(Zone z) {
    switch (z) {
        case Zone::UNKNOWN: return "UNKNOWN";
        case Zone::ROAD: return "ROAD";
        case Zone::LEFT: return "LEFT";
        case Zone::RIGHT: return "RIGHT";
        case Zone::UP: return "UP";
        case Zone::DOWN: return "DOWN";
        case Zone::AWAY: return "AWAY";
    }
    return "?";
}

Zone classify(Angles rel, bool was_on_road, const ZoneConfig& cfg) {
    const float ylim = was_on_road ? cfg.yaw_deg : cfg.yaw_back_deg;
    const float plim = was_on_road ? cfg.pitch_deg : cfg.pitch_back_deg;
    const float ey = std::abs(rel.yaw) / ylim, ep = std::abs(rel.pitch) / plim;
    if (ey <= 1 && ep <= 1) return Zone::ROAD;
    // Name the side that is furthest out (relative to its limit).
    if (ey >= ep) return rel.yaw > 0 ? Zone::LEFT : Zone::RIGHT;  // driver's left = image right
    return rel.pitch > 0 ? Zone::UP : Zone::DOWN;
}

void DistractionMonitor::reset() {
    zone_ = Zone::UNKNOWN;
    off_s_ = 0;
    last_t_ = -1;
    last_gaze_t_ = -1e9;
    road_since_ = -1;
    shown_ = shown_cand_ = Zone::UNKNOWN;
    shown_cand_since_ = -1;
}

void DistractionMonitor::update(double t, std::optional<Angles> rel, bool eyes_closed) {
    // Frame gaps longer than this are not counted as off-road time (paused input, not a glance).
    constexpr double kMaxDt = 0.5;
    const double dt = last_t_ < 0 ? 0 : std::min(kMaxDt, t - last_t_);
    last_t_ = t;
    if (eyes_closed) return;  // hold zone and timer (and the shown zone)

    // Off-road time counts from the first debounced off-road frame: the interval before it was on the road.
    const bool was_off = shown_ != Zone::ROAD && shown_ != Zone::UNKNOWN;
    if (rel) {
        last_gaze_t_ = t;
        zone_ = classify(*rel, zone_ == Zone::ROAD || zone_ == Zone::UNKNOWN, cfg_.zone);
    } else if (t - last_gaze_t_ > cfg_.grace_s + 1e-6) {  // slack: see eye_state.cpp kEps
        zone_ = Zone::AWAY;
    }  // short gap: keep the last zone

    // Debounced zone: follows the frame zone once it has held for zone_hold_s.
    if (zone_ == shown_) {
        shown_cand_ = shown_;
    } else {
        if (zone_ != shown_cand_) shown_cand_ = zone_, shown_cand_since_ = t;
        if (t - shown_cand_since_ >= cfg_.zone_hold_s - 1e-6) shown_ = zone_;
    }

    // Timer on the debounced zone.
    if (shown_ == Zone::ROAD) {
        if (road_since_ < 0) road_since_ = t;
        if (t - road_since_ >= cfg_.back_hold_s - 1e-6) off_s_ = 0;  // back on the road for good
    } else {
        road_since_ = -1;
        if (shown_ != Zone::UNKNOWN && was_off) off_s_ += dt;
    }
}

}  // namespace dms
