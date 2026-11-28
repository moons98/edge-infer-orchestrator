#pragma once

#include <optional>
#include <vector>

#include "dms/accessories.h"
#include "dms/alerts.h"
#include "dms/eye_state.h"
#include "dms/gaze_select.h"
#include "dms/gaze_zone.h"
#include "dms/presence.h"

namespace dms {

// One frame of model outputs, already sample-and-held by the pipeline.
struct DmsInput {
    double t = 0;
    bool face = false;                     // landmarks valid on this frame
    std::optional<float> ear;              // mean EAR of both eyes
    std::optional<float> ear_blink;        // the same before the median, for counting blinks
    std::optional<Angles> gaze;            // head pose + eyeLook, or adas when fused (camera frame, deg)
    std::optional<Angles> gaze_alt;        // fused only: the blendshape gaze (GazeSelector)
    std::optional<Angles> head;            // head pose yaw / pitch (pitch + = head down)
    std::optional<AccessoryProbs> attrib;  // latest face_attrib result
};

struct DmsConfig {
    PresenceConfig presence;
    AccessoryConfig accessory;
    EyeStateConfig eyes;
    BaselineConfig baseline;
    DistractionConfig distraction;
    AlertConfig alerts;
    // Head pitched down this far from its baseline: the lids look closed from the camera below,
    // so the eyes are not judged (looking down counts as distraction through the gaze).
    // PnP pitch grows as the head goes down (frontal ~-24, looking at the lap ~+11 on my_video).
    float head_down_deg = 15.0f;
    // face_attrib is only trusted on a roughly frontal face (it reports sunglasses on a face
    // looking down); outside this the accessory states hold.
    float attrib_max_yaw_deg = 25.0f, attrib_max_pitch_deg = 15.0f;
    // models/gaze_source fused: judge on adas (gaze) or blendshape (gaze_alt), each relative to its
    // own baseline, whichever GazeSelector picks.
    bool fuse_gaze = false;
    GazeSelectConfig gaze_select;
};

// All judgement in one place, fed once per shown frame. Runs only while the driver is present;
// leaving resets everything except the road baseline (recalibrate() starts it over).
class DmsMonitor {
public:
    explicit DmsMonitor(DmsConfig cfg = {});
    std::vector<AlertEvent> update(const DmsInput& in);

    enum class EyeNote { NONE, SUNGLASSES, HEAD_DOWN };  // why the eyes are not judged

    bool present() const { return presence_.present(); }
    double presence_progress(double t) const { return presence_.progress(t); }
    const EyeStateMachine& eyes() const { return eyes_; }
    EyeNote eye_note() const { return eye_note_; }
    const Baseline& baseline() const { return base_; }
    // Starts the baseline over. Off-road time and the gaze choice were relative to the old
    // baseline, so they start over too (a DISTRACTED alert then clears on its own clear_s).
    void recalibrate() {
        base_.reset();
        distraction_.reset();
        sel_.reset();
        gaze_rel_.reset();
        gaze_used_ = GazeSelector::Source::NONE;
    }
    const DistractionMonitor& distraction() const { return distraction_; }
    const AccessoryMonitor& accessories() const { return accessories_; }
    const AlertManager& alerts() const { return alerts_; }
    bool show_gaze() const { return show_gaze_; }  // off while the eyes are closed
    std::optional<Angles> gaze_rel() const { return gaze_rel_; }
    // fused: which estimate gaze_rel came from (NONE when not fused or no gaze).
    GazeSelector::Source gaze_used() const { return gaze_used_; }
    long gaze_switches() const { return sel_.switches(); }

private:
    void reset();

    DmsConfig cfg_;
    PresenceMonitor presence_;
    AccessoryMonitor accessories_;
    EyeStateMachine eyes_;
    Baseline base_;
    DistractionMonitor distraction_;
    AlertManager alerts_;
    EyeNote eye_note_ = EyeNote::NONE;
    bool show_gaze_ = false;
    std::optional<Angles> gaze_rel_;
    GazeSelector sel_;
    GazeSelector::Source gaze_used_ = GazeSelector::Source::NONE;
};

const char* to_string(DmsMonitor::EyeNote n);

}  // namespace dms
