#pragma once

#include <string>
#include <vector>

namespace dms {

enum class Alert { NONE, DISTRACTED, DROWSY };  // higher value = higher priority
const char* to_string(Alert a);

// Keeps alerts steady: once raised an alert stays at least min_on_s, and it clears only after
// its condition has been gone for clear_s. Everything clears at once when the driver leaves.
struct AlertConfig {
    double min_on_s = 1.0;
    double clear_s = 0.5;
};

struct AlertEvent {
    double t;
    Alert alert;
    bool on;
};

class AlertManager {
public:
    explicit AlertManager(AlertConfig cfg = {}) : cfg_(cfg) {}
    // Returns the events (raised / cleared) of this update.
    std::vector<AlertEvent> update(double t, bool present, bool drowsy, bool distracted);
    bool active(Alert a) const { return slot(a).on; }
    Alert shown() const;  // the highest-priority active alert

private:
    struct Slot {
        bool on = false;
        double on_since = 0, clear_since = -1;
    };
    Slot& slot(Alert a) { return a == Alert::DROWSY ? drowsy_ : distracted_; }
    const Slot& slot(Alert a) const { return a == Alert::DROWSY ? drowsy_ : distracted_; }
    void step(double t, Alert a, bool cond, std::vector<AlertEvent>& ev);

    AlertConfig cfg_;
    Slot drowsy_, distracted_;
};

}  // namespace dms
