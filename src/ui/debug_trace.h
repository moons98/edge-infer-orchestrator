#pragma once

#include <array>
#include <deque>
#include <optional>

#include "dms/eye_state.h"
#include "dms/gaze_zone.h"

namespace dms {

// What the judgement saw on each recent frame, for the EAR plot and the gaze map.
// Filled on every judged frame (cheap). The demo view draws the judged values only; the debug
// view adds both gaze estimates and the trail.
struct DebugSample {
    double t = 0;
    std::optional<std::array<float, 2>> ear;  // per eye after the median (image left, image right)
    std::optional<float> ear_used;            // what the eye state got (eyes chosen by head yaw)
    bool raw_closed = false;                  // hysteresis alone, before the debounce
    EyeState state = EyeState::UNKNOWN;       // committed state
    // Angles relative to the road baseline once calibrated; before that, camera-frame angles
    // (0, 0 = looking into the camera).
    bool calibrated = false;
    std::optional<Angles> gaze;      // adas when fused, else the judged estimate
    std::optional<Angles> gaze_alt;  // fused: blendshape
    std::optional<Angles> head;
    std::optional<Angles> judged;  // the gaze the distraction timer used (relative)
    bool gaze_held = false;        // eyes closed: the distraction timer is paused, gaze not judged
};

class DebugTrace {
public:
    explicit DebugTrace(double window_s = 5.0) : window_s_(window_s) {}
    void add(const DebugSample& s) {
        samples_.push_back(s);
        while (!samples_.empty() && s.t - samples_.front().t > window_s_) samples_.pop_front();
    }
    const std::deque<DebugSample>& samples() const { return samples_; }
    double window_s() const { return window_s_; }

private:
    double window_s_;
    std::deque<DebugSample> samples_;
};

}  // namespace dms
