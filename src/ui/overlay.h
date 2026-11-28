#pragma once

#include <optional>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "dms/dms_monitor.h"
#include "models/face_models.h"
#include "models/head_pose.h"
#include "orch/model_stat.h"
#include "ui/debug_trace.h"

namespace dms {

// Everything the overlay needs for one frame; optional fields are drawn only when present.
struct FrameView {
    double t = 0;
    std::optional<FaceDet> det;
    bool det_fresh = false;  // detector ran on this frame
    std::optional<Roi> roi;
    std::optional<FaceMesh> mesh;
    std::optional<std::array<float, 2>> ear;
    std::optional<FaceAttrib> attrib;
    std::optional<Blendshapes> blend;
    std::optional<HeadPose> pose;
    std::optional<FusedGaze> gaze;  // the arrow (main decides when to show it)
    float gaze_strength = 1;        // below 1: carried over a gap, drawn fading
    // Both gaze estimates, drawn in debug only (blue adas, purple blendshape); `gaze` is the judged one.
    std::optional<AdasGaze> adas;
    std::optional<FusedGaze> bs_gaze;
    const DmsMonitor* dms = nullptr;
    const std::vector<ModelStat>* stats = nullptr;
    const DebugTrace* trace = nullptr;  // EAR plot and gaze map
    bool fused = false;                 // two gaze estimates (adas + blendshape) in the trace

    // Performance footer.
    double display_fps = 0, e2e_ms = 0;
    long dropped = 0;      // frames replaced before the track stage took them
    long face_missed = 0;  // frames judged without their head pose / gaze (CPU stage late)
    // > 0: a live camera has run below 25 fps for a while (this rate): a warning line on screen.
    double low_fps = 0;

    // What to draw. Demo: state panel, accessory icons, alert banner, face box, gaze arrow, the
    // EAR plot and the gaze map with the judged gaze only (hidden while the eyes are closed).
    // Debug adds the mesh, ROI, head-pose axes, both gaze estimates (arrows, map dots, trail) and
    // raw numbers.
    bool debug = false;
    bool perf = true;
    // Mirror the video (face graphics included) before the panels and text go on, so the driver's
    // left is on the left; the gaze map follows (driver's left = left).
    bool mirror = false;
};

void draw_overlay(cv::Mat& bgr, const FrameView& v);

}  // namespace dms
