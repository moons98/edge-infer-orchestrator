#pragma once

#include <array>
#include <optional>

#include "dms/debounce.h"

namespace dms {

// face_attrib_net probabilities this monitor uses (its eye-open outputs are unreliable).
struct AccessoryProbs {
    float glasses = 0, sunglasses = 0, mask = 0;
};

// Worn / not worn per accessory: probability hysteresis (on above `on`, off below `off`), then the
// thresholded value must hold for hold_s before the shown state changes, so a single wrong
// frame never flips an icon.
struct AccessoryConfig {
    float on = 0.7f, off = 0.4f;
    double hold_s = 1.0;
};

class AccessoryMonitor {
public:
    enum Item { GLASSES, SUNGLASSES, MASK, N };

    explicit AccessoryMonitor(AccessoryConfig cfg = {})
        : hyst_{Hysteresis(cfg.on, cfg.off), Hysteresis(cfg.on, cfg.off), Hysteresis(cfg.on, cfg.off)},
          worn_{DelayedBool(cfg.hold_s, cfg.hold_s), DelayedBool(cfg.hold_s, cfg.hold_s),
                DelayedBool(cfg.hold_s, cfg.hold_s)} {}

    // p: latest face_attrib result, or nullopt when there is none (no face): states hold.
    void update(double t, const std::optional<AccessoryProbs>& p) {
        const std::array<float, N> v = p ? std::array<float, N>{p->glasses, p->sunglasses, p->mask} : std::array<float, N>{};
        for (int i = 0; i < N; ++i)
            worn_[i].update(t, p ? std::optional<bool>(hyst_[i].update(v[i])) : std::nullopt);
    }
    bool worn(Item i) const { return worn_[i].value(); }
    void reset() {
        for (int i = 0; i < N; ++i) {
            hyst_[i].reset();
            worn_[i].reset();
        }
    }

private:
    std::array<Hysteresis, N> hyst_;
    std::array<DelayedBool, N> worn_;
};

}  // namespace dms
