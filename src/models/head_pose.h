#pragma once

#include <array>
#include <vector>

#include <opencv2/core.hpp>

#include "models/face_models.h"

// Head pose: fit MediaPipe's canonical 3D face to the v2 landmarks (cv::solvePnP), CPU only.
// Reports degrees and draws axes in the face's own frame: X = toward the subject's left
// (image right when frontal), Y = up, Z = out of the face toward the camera.
// Gaze = head pose + eye-in-head from blendshape eyeLook coefficients.
namespace dms {

struct HeadPose {
    bool valid = false;
    float yaw = 0.f, pitch = 0.f, roll = 0.f;  // degrees
    cv::Point2f origin;                        // where the axes are drawn from
    std::array<cv::Point2f, 3> axis_tips{};    // X, Y, Z
    cv::Matx33f R_cam = cv::Matx33f::eye();    // face frame -> camera frame (y down, z away)
};

class PnPHeadPose {
public:
    // focal = frame width is a rough pinhole guess; fine for relative angles.
    HeadPose estimate(const FaceMesh& mesh, cv::Size frame) const;
};

// Final gaze: head pose (PnP) + eye-in-head from blendshape eyeLook coefficients.
// eyeLook is 0..1 per direction, not an angle; the gains below are rough (fit against the
// dropped eyegaze model on one test video) and should be replaced by a per-user calibration.
//   |head yaw| > near_eye_deg : use only the eye closer to the camera (far eye is foreshortened)
//   |head yaw| > head_only_deg: ignore the eyes, gaze = head direction
struct GazeFusionConfig {
    float gain_h = 38.f, gain_up = 30.f, gain_down = 60.f;  // deg per unit eyeLook
    float near_eye_deg = 20.f, head_only_deg = 45.f;
};
struct FusedGaze {
    bool valid = false;
    float yaw = 0.f, pitch = 0.f;          // camera frame, deg: yaw + = image right, pitch + = up
    float eye_yaw = 0.f, eye_pitch = 0.f;  // eye-in-head part, deg
    int eye_used = -1;                     // -1 both, 0 image-left eye, 1 image-right eye, 2 head only
    cv::Point2f origin, dir2d;             // drawing: from the nose bridge, image-plane direction
};
FusedGaze fuse_gaze(const HeadPose& head, const Blendshapes& bs, const FaceMesh& mesh, const GazeFusionConfig& cfg = {});

}  // namespace dms
