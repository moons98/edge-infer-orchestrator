#pragma once

#include <array>
#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "infer/tflite_model.h"
#include "models/face_models.h"

// Head pose two ways, for comparison:
//   PnPHeadPose  - fit MediaPipe's canonical 3D face to v2 landmarks (cv::solvePnP), CPU only
//   Facemap3dmm  - qai-hub facemap_3dmm: face box crop -> 3DMM params (pose + 68 landmarks)
// Both report degrees and draw axes in the face's own frame: X = toward the subject's
// left (image right when frontal), Y = up, Z = out of the face toward the camera.
namespace dms {

struct HeadPose {
    bool valid = false;
    float yaw = 0.f, pitch = 0.f, roll = 0.f;  // degrees
    cv::Point2f origin;                        // where the axes are drawn from
    std::array<cv::Point2f, 3> axis_tips{};    // X, Y, Z
    cv::Matx33f R_cam = cv::Matx33f::eye();    // face frame -> camera frame (y down, z away), PnP only
};

class PnPHeadPose {
public:
    // focal = frame width is a rough pinhole guess; fine for relative angles.
    HeadPose estimate(const FaceMesh& mesh, cv::Size frame) const;
};

struct Facemap {
    HeadPose pose;
    std::vector<cv::Point2f> lm68;  // dlib-style 68 points, frame pixels
};

class Facemap3dmm {
public:
    // basis_dir holds meanFace.f32 / shapeBasis.f32 / blendShape.f32 (exported from qai-hub assets).
    Facemap3dmm(const std::string& path, Device dev, const std::string& basis_dir);
    Facemap run(const cv::Mat& rgb, const cv::Rect2f& box);
    double last_ms() const { return last_ms_; }

private:
    std::unique_ptr<TfliteModel> model_;
    int in_w_, in_h_;
    std::vector<float> mean_, basis_id_, basis_exp_;  // 204, 204x219, 204x39 (row-major)
    double last_ms_ = 0;
};

// Gaze from v2 iris landmarks + head pose (no model). The eyeball center sits behind the
// midpoint of the eye corners along the face's -Z; gaze = iris center - eyeball center.
// Angles are in the camera frame: yaw + = toward image right, pitch + = up.
struct IrisGaze {
    bool valid = false;
    float yaw = 0.f, pitch = 0.f;                  // mean of both eyes, degrees
    std::array<float, 2> eye_yaw{}, eye_pitch{};   // [0] image-left eye, [1] image-right eye
    std::array<cv::Point2f, 2> iris{};             // iris centers, frame pixels
    std::array<cv::Point2f, 2> dir2d{};            // unit-ish image-plane direction for drawing
};
IrisGaze iris_gaze(const FaceMesh& mesh, const HeadPose& head);

// Final gaze: head pose (PnP) + eye-in-head from blendshape eyeLook coefficients.
// eyeLook is 0..1 per direction, not an angle; the gains below are rough (fit against eyegaze
// on my_video2) and should be replaced by a per-user calibration.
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

// EAR on dlib 68-point eyes (36..41 image-left eye, 42..47 image-right eye).
std::array<float, 2> eye_aspect_ratio68(const std::vector<cv::Point2f>& lm68);

}  // namespace dms
