#pragma once

#include <optional>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "dms/eye_state.h"
#include "models/face_models.h"
#include "models/head_pose.h"
#include "orch/model_stat.h"

namespace dms {

// Everything the overlay needs for one frame; optional fields are drawn only when present.
struct FrameView {
    double t = 0;
    double fps = 0;
    std::optional<FaceDet> det;
    bool det_fresh = false;  // detector ran on this frame
    std::optional<Roi> roi;
    std::optional<FaceMesh> mesh;
    std::optional<std::array<float, 2>> ear;
    std::optional<FaceAttrib> attrib;
    std::optional<Blendshapes> blend;
    std::optional<HeadPose> pose;
    std::optional<FusedGaze> gaze;
    const EyeStateMachine* eyes = nullptr;
    const std::vector<ModelStat>* stats = nullptr;
};

void draw_overlay(cv::Mat& bgr, const FrameView& v);

}  // namespace dms
