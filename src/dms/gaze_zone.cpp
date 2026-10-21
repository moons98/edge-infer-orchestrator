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
    start_ = -1;
    heads_.clear();
    gazes_.clear();
}

double Baseline::progress(double t) const {
    if (ready_) return 1;
    if (start_ < 0) return 0;
    return std::min(1.0, (t - start_) / cfg_.calib_s);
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

}  // namespace

void Baseline::update(double t, std::optional<Angles> head, std::optional<Angles> gaze) {
    if (ready_ || !head || !gaze) return;
    if (start_ < 0) start_ = t;
    heads_.push_back(*head);
    gazes_.push_back(*gaze);
    if (t - start_ < cfg_.calib_s) return;

    const Angles m = median_of(heads_);
    std::vector<float> d;
    for (const auto& s : heads_) d.push_back(std::hypot(s.yaw - m.yaw, s.pitch - m.pitch));
    std::sort(d.begin(), d.end());
    if (d[d.size() * 9 / 10] > cfg_.max_head_spread_deg) {  // head moved: not settled yet
        reset();
        return;
    }
    head_ = m;
    gaze_ = median_of(gazes_);
    ready_ = true;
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
    if (ey >= ep) return rel.yaw > 0 ? Zone::RIGHT : Zone::LEFT;
    return rel.pitch > 0 ? Zone::UP : Zone::DOWN;
}

void DistractionMonitor::reset() {
    zone_ = Zone::UNKNOWN;
    off_s_ = 0;
    last_t_ = -1;
    last_gaze_t_ = -1e9;
}

void DistractionMonitor::update(double t, std::optional<Angles> rel, bool eyes_closed) {
    // Frame gaps longer than this are not counted as off-road time (paused input, not a glance).
    constexpr double kMaxDt = 0.5;
    const double dt = last_t_ < 0 ? 0 : std::min(kMaxDt, t - last_t_);
    last_t_ = t;
    if (eyes_closed) return;  // hold zone and timer

    if (rel) {
        last_gaze_t_ = t;
        zone_ = classify(*rel, zone_ == Zone::ROAD || zone_ == Zone::UNKNOWN, cfg_.zone);
    } else if (t - last_gaze_t_ > cfg_.grace_s + 1e-6) {  // slack: see eye_state.cpp kEps
        zone_ = Zone::AWAY;
    }  // short gap: keep the last zone

    if (zone_ == Zone::ROAD) off_s_ = 0;
    else if (zone_ != Zone::UNKNOWN) off_s_ += dt;
}

}  // namespace dms
