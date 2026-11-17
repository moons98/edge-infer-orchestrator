#include "dms/dms_monitor.h"

#include <cmath>

namespace dms {

const char* to_string(DmsMonitor::EyeNote n) {
    switch (n) {
        case DmsMonitor::EyeNote::NONE: return "";
        case DmsMonitor::EyeNote::SUNGLASSES: return "sunglasses";
        case DmsMonitor::EyeNote::HEAD_DOWN: return "head down";
    }
    return "?";
}

DmsMonitor::DmsMonitor(DmsConfig cfg)
    : cfg_(cfg),
      presence_(cfg.presence),
      accessories_(cfg.accessory),
      eyes_(cfg.eyes),
      base_(cfg.baseline),
      distraction_(cfg.distraction),
      alerts_(cfg.alerts),
      sel_(cfg.gaze_select) {}

void DmsMonitor::reset() {
    accessories_.reset();
    eyes_ = EyeStateMachine(cfg_.eyes);
    // The baseline is kept: it mostly reflects where the camera sits, and losing it makes a driver
    // who comes back looking down read as asleep (head-down needs the baseline).
    distraction_.reset();
    eye_note_ = EyeNote::NONE;
    show_gaze_ = false;
    gaze_rel_.reset();
    sel_.reset();
    gaze_used_ = GazeSelector::Source::NONE;
}

std::vector<AlertEvent> DmsMonitor::update(const DmsInput& in) {
    const bool was_present = presence_.present();
    const bool present = presence_.update(in.t, in.face);
    if (!present) {
        if (was_present) reset();
        return alerts_.update(in.t, false, false, false);
    }

    std::optional<Angles> head_rel;
    if (in.head && base_.ready()) head_rel = Angles{in.head->yaw - base_.head().yaw, in.head->pitch - base_.head().pitch};
    const bool frontal = !base_.ready() || (head_rel && std::abs(head_rel->yaw) <= cfg_.attrib_max_yaw_deg &&
                                            std::abs(head_rel->pitch) <= cfg_.attrib_max_pitch_deg);
    accessories_.update(in.t, in.face && frontal ? in.attrib : std::nullopt);

    // Eyes we cannot judge: the head pitched down (lids look closed), or behind sunglasses.
    std::optional<float> ear = in.ear;
    eye_note_ = EyeNote::NONE;
    if (head_rel && head_rel->pitch > cfg_.head_down_deg) {
        eye_note_ = EyeNote::HEAD_DOWN;
    } else if (accessories_.worn(AccessoryMonitor::SUNGLASSES)) {
        eye_note_ = EyeNote::SUNGLASSES;
    }
    if (eye_note_ != EyeNote::NONE) ear.reset();
    eyes_.update(in.t, ear);
    eyes_.update_blink(in.t, eye_note_ == EyeNote::NONE ? in.ear_blink : std::nullopt);
    // Eyes not judged (head down, sunglasses): a CLOSED left over from just before (the eye state
    // holds it for its grace period) must not pause the distraction timer or hide the gaze.
    const bool closed = eye_note_ == EyeNote::NONE && eyes_.state() == EyeState::CLOSED;

    // Head stillness from every frame with a face, gaze only from open eyes.
    const bool open = eyes_.state() == EyeState::OPEN || eye_note_ == EyeNote::SUNGLASSES;
    base_.update(in.t, in.head, open ? in.gaze : std::nullopt, open ? in.gaze_alt : std::nullopt);

    gaze_rel_.reset();
    gaze_used_ = GazeSelector::Source::NONE;
    auto rel = [](std::optional<Angles> g, Angles b) {
        return g ? std::optional<Angles>(Angles{g->yaw - b.yaw, g->pitch - b.pitch}) : std::nullopt;
    };
    if (base_.ready() && cfg_.fuse_gaze && base_.has_gaze2()) {
        gaze_rel_ = sel_.update(in.t, rel(in.gaze, base_.gaze()), rel(in.gaze_alt, base_.gaze2()));
        gaze_used_ = sel_.used();
    } else if (base_.ready()) {
        gaze_rel_ = rel(in.gaze, base_.gaze());
    }
    if (base_.ready()) distraction_.update(in.t, gaze_rel_, closed);
    show_gaze_ = (in.gaze || in.gaze_alt) && !closed;

    return alerts_.update(in.t, true, eyes_.alarm(), distraction_.alarm());
}

}  // namespace dms
