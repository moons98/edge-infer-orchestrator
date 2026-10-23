#pragma once

#include <cmath>
#include <optional>

#include "dms/gaze_zone.h"

namespace dms {

// Picks between the two gaze estimates frame by frame (models/gaze_source: fused). Both come in
// relative to their own road baseline (Baseline: gaze / gaze2), which takes out their offset
// (adas reads ~10 deg further right than blendshape when looking at the road).
//   adas       : from the eye images; steady, but its yaw goes wrong when the lids cover the iris
//                (looking up: +45 deg, looking down: +25..30 deg against blendshape on the test
//                videos, while on the road they agree within a few degrees).
//   blendshape : eyeLook + head pose; right direction, but jittery (int8 blendshapes).
// adas is used while the two agree. When they disagree by more than max_diff_deg for hold_s,
// blendshape is used until they agree again for hold_s.
struct GazeSelectConfig {
    float max_diff_deg = 20.f;
    double hold_s = 0.2;
};

class GazeSelector {
public:
    enum class Source { NONE = -1, BLENDSHAPE = 0, ADAS = 1 };
    explicit GazeSelector(GazeSelectConfig cfg = {}) : cfg_(cfg) {}

    // Either estimate may be missing on a frame. Returns the gaze to judge on.
    std::optional<Angles> update(double t, std::optional<Angles> adas, std::optional<Angles> bs) {
        if (adas && bs) {
            const bool agree = std::abs(adas->yaw - bs->yaw) <= cfg_.max_diff_deg &&
                               std::abs(adas->pitch - bs->pitch) <= cfg_.max_diff_deg;
            const Source want = agree ? Source::ADAS : Source::BLENDSHAPE;
            if (want == use_) {
                pending_since_ = -1;
            } else if (pending_since_ < 0) {
                pending_since_ = t;
            } else if (t - pending_since_ >= cfg_.hold_s - 1e-6) {
                use_ = want;
                pending_since_ = -1;
                ++switches_;
            }
        }
        // The chosen one, or the other one when it is missing on this frame.
        if (use_ == Source::ADAS && adas) return out(Source::ADAS, *adas);
        if (bs) return out(Source::BLENDSHAPE, *bs);
        if (adas) return out(Source::ADAS, *adas);
        used_ = Source::NONE;
        return std::nullopt;
    }
    void reset() {
        use_ = Source::ADAS;
        used_ = Source::NONE;
        pending_since_ = -1;
    }
    Source used() const { return used_; }  // what the last update returned
    long switches() const { return switches_; }

private:
    std::optional<Angles> out(Source s, Angles a) {
        used_ = s;
        return a;
    }
    GazeSelectConfig cfg_;
    Source use_ = Source::ADAS, used_ = Source::NONE;
    double pending_since_ = -1;
    long switches_ = 0;
};

}  // namespace dms
