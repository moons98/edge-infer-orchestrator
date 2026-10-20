#pragma once

#include <optional>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "dms/eye_state.h"
#include "models/face_models.h"
#include "models/head_pose.h"

namespace dms {

// Per-model runtime numbers shown in the overlay panel and the periodic log.
struct ModelStat {
    std::string name;
    std::string device;
    double target_hz = 0;
    double last_ms = 0;
    double ema_ms = 0;
    long runs = 0;
    double last_run_t = -1;  // source time of the frame it last ran on
    std::vector<double> run_times;  // for measured rate over the last second

    void record(double t, double ms);
    double measured_hz(double now) const;
};

// Everything the overlay needs for one frame; optional fields are drawn only when present.
struct FrameView {
    double t = 0;
    double fps = 0;
    std::optional<FaceDet> det;
    const char* det_name = nullptr;
    bool det_fresh = false;  // detector ran on this frame
    std::optional<Roi> roi;
    std::optional<FaceMesh> mesh;
    std::optional<std::array<float, 2>> ear;
    std::optional<FaceAttrib> attrib;
    std::optional<EyeGaze> gaze;
    std::optional<Blendshapes> blend;
    std::optional<HeadPose> pose_pnp;
    std::optional<Facemap> facemap;
    std::optional<IrisGaze> iris;
    std::optional<FusedGaze> fgaze;
    const EyeStateMachine* eyes = nullptr;
    const std::vector<ModelStat>* stats = nullptr;
};

void draw_overlay(cv::Mat& bgr, const FrameView& v);

}  // namespace dms
