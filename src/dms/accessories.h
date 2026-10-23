#pragma once

#include <array>
#include <cmath>
#include <optional>

#include "dms/debounce.h"

namespace dms {

// face_attrib_net probabilities this monitor uses (its eye-open outputs are unreliable).
struct AccessoryProbs {
    float glasses = 0, sunglasses = 0, mask = 0;
};

// Worn / not worn per accessory: the probability is averaged over time (exponential, time
// constant smooth_s; face_attrib reads 0.00..0.99 frame to frame on one face), then hysteresis
// (on above `on`, off below `off`), then the thresholded value must hold for hold_s before the
// shown state changes, so a single wrong result never flips an icon.
struct AccessoryConfig {
    float on = 0.7f, off = 0.4f;
    double hold_s = 1.0;
    double smooth_s = 1.0;  // 0 = no averaging
};

class AccessoryMonitor {
public:
    enum Item { GLASSES, SUNGLASSES, MASK, N };

    explicit AccessoryMonitor(AccessoryConfig cfg = {})
        : cfg_(cfg),
          hyst_{Hysteresis(cfg.on, cfg.off), Hysteresis(cfg.on, cfg.off), Hysteresis(cfg.on, cfg.off)},
          worn_{DelayedBool(cfg.hold_s, cfg.hold_s), DelayedBool(cfg.hold_s, cfg.hold_s),
                DelayedBool(cfg.hold_s, cfg.hold_s)} {}

    // p: latest face_attrib result, or nullopt when there is none (no face): states hold.
    void update(double t, const std::optional<AccessoryProbs>& p) {
        if (p) {
            const std::array<float, N> v{p->glasses, p->sunglasses, p->mask};
            const float a = !have_ || cfg_.smooth_s <= 0 ? 1.f : static_cast<float>(1 - std::exp(-(t - last_t_) / cfg_.smooth_s));
            for (int i = 0; i < N; ++i) avg_[i] += a * (v[i] - avg_[i]);
            have_ = true;
            last_t_ = t;
        }
        for (int i = 0; i < N; ++i)
            worn_[i].update(t, p ? std::optional<bool>(hyst_[i].update(avg_[i])) : std::nullopt);
    }
    float probability(Item i) const { return avg_[i]; }  // averaged
    bool worn(Item i) const { return worn_[i].value(); }
    void reset() {
        for (int i = 0; i < N; ++i) {
            hyst_[i].reset();
            worn_[i].reset();
            avg_[i] = 0;
        }
        have_ = false;
    }

private:
    AccessoryConfig cfg_;
    std::array<float, N> avg_{};
    bool have_ = false;
    double last_t_ = 0;
    std::array<Hysteresis, N> hyst_;
    std::array<DelayedBool, N> worn_;
};

}  // namespace dms
