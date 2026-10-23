#pragma once

#include <cmath>
#include <optional>

#include "dms/gaze_zone.h"

namespace dms {

// The gaze arrow on screen only; the judgement never sees these values. A live gaze is shown as
// it is. When it is missing for a moment (face lost, a value rejected by the gates, the CPU stage
// late) the arrow keeps moving the way it was going, slowing down, and fades out over hold_s
// instead of blinking; then it is gone. Eyes closed or no driver: hidden at once.
struct DisplayGazeConfig {
    double hold_s = 0.3;
    double vel_tau_s = 0.15;  // the extrapolated motion dies out with this time constant
};

class DisplayGaze {
public:
    struct Shown {
        Angles gaze;
        float x = 0, y = 0;  // arrow origin, image pixels
        float strength = 1;  // 1 = live, below 1 = extrapolated (fading)
    };
    explicit DisplayGaze(DisplayGazeConfig cfg = {}) : cfg_(cfg) {}

    std::optional<Shown> update(double t, std::optional<Angles> live, float x, float y, bool hide) {
        if (hide) {
            have_ = false;
            return std::nullopt;
        }
        if (live) {
            if (have_ && t > last_t_) {
                const float dt = static_cast<float>(t - last_t_);
                const Angles v{(live->yaw - last_.gaze.yaw) / dt, (live->pitch - last_.gaze.pitch) / dt};
                vel_ = have_vel_ ? Angles{0.5f * (vel_.yaw + v.yaw), 0.5f * (vel_.pitch + v.pitch)} : v;
                have_vel_ = true;
            }
            last_ = {*live, x, y, 1};
            last_t_ = t;
            have_ = true;
            return last_;
        }
        const double gap = t - last_t_;
        if (!have_ || gap > cfg_.hold_s) {
            have_ = have_vel_ = false;
            return std::nullopt;
        }
        // Integral of a velocity decaying with vel_tau_s over the gap.
        const float k = have_vel_ ? static_cast<float>(cfg_.vel_tau_s * (1 - std::exp(-gap / cfg_.vel_tau_s))) : 0.f;
        Shown s = last_;
        s.gaze = {last_.gaze.yaw + vel_.yaw * k, last_.gaze.pitch + vel_.pitch * k};
        s.strength = static_cast<float>(1 - gap / cfg_.hold_s);
        return s;
    }

private:
    DisplayGazeConfig cfg_;
    Shown last_;
    Angles vel_{0, 0};
    double last_t_ = -1;
    bool have_ = false, have_vel_ = false;
};

}  // namespace dms
