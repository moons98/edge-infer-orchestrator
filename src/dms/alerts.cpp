#include "dms/alerts.h"

namespace dms {

const char* to_string(Alert a) {
    switch (a) {
        case Alert::NONE: return "NONE";
        case Alert::DISTRACTED: return "DISTRACTED";
        case Alert::DROWSY: return "DROWSY";
    }
    return "?";
}

void AlertManager::step(double t, Alert a, bool cond, std::vector<AlertEvent>& ev) {
    Slot& s = slot(a);
    if (!s.on) {
        if (cond) {
            s = {true, t, -1};
            ev.push_back({t, a, true});
        }
        return;
    }
    if (cond) {
        s.clear_since = -1;
        return;
    }
    if (s.clear_since < 0) s.clear_since = t;
    if (t - s.on_since >= cfg_.min_on_s - 1e-6 && t - s.clear_since >= cfg_.clear_s - 1e-6) {
        s.on = false;
        ev.push_back({t, a, false});
    }
}

std::vector<AlertEvent> AlertManager::update(double t, bool present, bool drowsy, bool distracted) {
    std::vector<AlertEvent> ev;
    if (!present) {
        for (Alert a : {Alert::DROWSY, Alert::DISTRACTED})
            if (slot(a).on) {
                slot(a).on = false;
                ev.push_back({t, a, false});
            }
        return ev;
    }
    step(t, Alert::DROWSY, drowsy, ev);
    step(t, Alert::DISTRACTED, distracted, ev);
    return ev;
}

Alert AlertManager::shown() const {
    if (drowsy_.on) return Alert::DROWSY;
    if (distracted_.on) return Alert::DISTRACTED;
    return Alert::NONE;
}

}  // namespace dms
