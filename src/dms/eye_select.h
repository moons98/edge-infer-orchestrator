#pragma once

#include <cmath>

namespace dms {

// Which eyes to trust for a given head yaw. Turned away, the far eye is foreshortened and its
// EAR / eyeLook become unreliable; turned further, neither eye is.
//   |yaw| <  near_enter : both eyes
//   |yaw| >= near_enter : the eye nearer the camera only
//   |yaw| >= none_enter : no eye (gaze = head direction, eye state not judged)
// Each boundary has hysteresis: going back needs |yaw| below the *_exit value, so a head held
// near a boundary does not flip the choice every frame. On top of that a new choice must hold
// for hold_s: near 45 deg PnP yaw itself jumps by ~8 deg for single frames.
enum class EyeUse { BOTH = -1, IMG_LEFT = 0, IMG_RIGHT = 1, NONE = 2 };  // values = FusedGaze::eye_used

struct EyeSelectConfig {
    float near_enter = 25, near_exit = 18;
    float none_enter = 42, none_exit = 36;
    double hold_s = 0.15;
};

class EyeSelector {
public:
    explicit EyeSelector(EyeSelectConfig cfg = {}) : cfg_(cfg) {}

    // t: seconds; yaw: head yaw in degrees (PnP; negative = turned toward image left, so the
    // image-right eye is nearer).
    EyeUse update(double t, float yaw) {
        const float a = std::abs(yaw);
        int level = level_;  // 0 both, 1 near eye, 2 none
        if (level == 0 && a >= cfg_.near_enter) level = 1;
        if (level == 1 && a >= cfg_.none_enter) level = 2;
        if (level == 2 && a < cfg_.none_exit) level = 1;
        if (level == 1 && a < cfg_.near_exit) level = 0;
        if (level == level_) {
            pending_ = -1;
        } else if (level != pending_) {
            pending_ = level;
            since_ = t;
        }
        if (pending_ >= 0 && t - since_ >= cfg_.hold_s - 1e-9) {
            level_ = pending_;
            pending_ = -1;
        }
        if (level_ == 0) return use_ = EyeUse::BOTH;
        if (level_ == 2) return use_ = EyeUse::NONE;
        return use_ = yaw < 0 ? EyeUse::IMG_RIGHT : EyeUse::IMG_LEFT;
    }
    EyeUse value() const { return use_; }
    void reset() {
        level_ = 0;
        pending_ = -1;
        use_ = EyeUse::BOTH;
    }

private:
    EyeSelectConfig cfg_;
    int level_ = 0, pending_ = -1;
    double since_ = 0;
    EyeUse use_ = EyeUse::BOTH;
};

}  // namespace dms
