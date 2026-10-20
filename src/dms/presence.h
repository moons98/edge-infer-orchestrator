#pragma once

#include <optional>

#include "dms/debounce.h"

namespace dms {

// Is a driver in the seat. Every other monitor runs only while PRESENT.
//   ABSENT -> PRESENT: face seen continuously for on_s
//   PRESENT -> ABSENT: face missing continuously for off_s (short gaps from head turns or a
//                      hand in front of the face keep PRESENT)
struct PresenceConfig {
    double on_s = 3.0, off_s = 3.0;
};

class PresenceMonitor {
public:
    explicit PresenceMonitor(PresenceConfig cfg = {}) : d_(cfg.on_s, cfg.off_s) {}
    bool update(double t, bool face) { return d_.update(t, face); }
    bool present() const { return d_.value(); }
    double progress(double t) const { return d_.progress(t); }  // toward the next change, 0..1

private:
    DelayedBool d_;
};

}  // namespace dms
