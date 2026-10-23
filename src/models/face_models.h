#pragma once

#include <array>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "infer/tflite_model.h"
#include "models/geometry.h"

// Pre/post-processing for each DMS model (MediaPipe Face Landmarker v2 + qai-hub face_attrib_net).
// All inputs are RGB frames (CV_8UC3); all outputs are in frame pixel coordinates.
namespace dms {

// ---- face detectors ------------------------------------------------------------
struct FaceDet {
    cv::Rect2f box;
    float score = 0.f;
    // BlazeFace keypoints: two eyes, nose tip, mouth center, two ear tragions.
    std::vector<cv::Point2f> kps;
};

// MediaPipe BlazeFace short-range (128x128): SSD anchors, raw regressors, weighted NMS.
// Faces sorted by box area, largest first (the driver is the closest face).
class BlazeFaceDetector {
public:
    BlazeFaceDetector(const std::string& path, Device dev, float conf = 0.5f, float iou = 0.3f);
    std::vector<FaceDet> run(const cv::Mat& rgb);
    const StageTimes& times() const { return times_; }  // of the last run()
    TfliteModel& model() { return *model_; }

private:
    std::unique_ptr<TfliteModel> model_;
    int in_w_ = 0, in_h_ = 0;
    std::vector<cv::Point2f> anchors_;  // normalized centers, fixed size 1x1
    int o_regs_, o_scores_;
    float conf_, iou_;
    StageTimes times_;
};

// ---- MediaPipe face mesh v2: 478 landmarks ------------------------------------
// face_landmarks_detector, 256x256 rotated face crop, landmarks in crop pixels,
// 468 mesh points + 10 iris points (468..477), presence as a logit.
struct FaceMesh {
    std::vector<cv::Point2f> pts;  // frame pixels
    std::vector<float> z;          // relative depth in frame-pixel units (+ = away from camera)
    float score = 0.f;
};

class FaceLandmarker {
public:
    FaceLandmarker(const std::string& path, Device dev);
    // Landmarks for the face inside `roi`.
    FaceMesh run(const cv::Mat& rgb, const Roi& roi);
    const StageTimes& times() const { return times_; }  // of the last run()
    TfliteModel& model() { return *model_; }

    static Roi roi_from_detection(const FaceDet& det);
    static Roi roi_from_mesh(const FaceMesh& mesh);

private:
    std::unique_ptr<TfliteModel> model_;
    int in_w_, in_h_;
    int o_scores_, o_lms_;
    StageTimes times_;
};

// ---- MediaPipe face blendshapes: 52 ARKit coefficients from 146 v2 landmarks -----
struct Blendshapes {
    std::array<float, 52> v{};
    enum : int { kEyeBlinkLeft = 9, kEyeBlinkRight = 10, kJawOpen = 25 };  // "Left" = subject's left
};

class FaceBlendshapes {
public:
    FaceBlendshapes(const std::string& path, Device dev);
    Blendshapes run(const FaceMesh& mesh);
    const StageTimes& times() const { return times_; }  // of the last run()
    TfliteModel& model() { return *model_; }

    bool normalizes_input() const { return normalize_; }

private:
    std::unique_ptr<TfliteModel> model_;
    StageTimes times_;
    // The int8 NPU model (input "normalized_points") leaves out MediaPipe's first step, centring
    // the points and dividing by their mean distance (int8 cannot hold 0..1280 pixel
    // coordinates precisely), so it is done here on the CPU.
    bool normalize_ = false;
};

// ---- face_attrib_net: glasses / mask / sunglasses (eye openness is unreliable) --------------------------------------
struct FaceAttrib {
    float left_eye_open = 0.f, right_eye_open = 0.f;
    float glasses = 0.f, mask = 0.f, sunglasses = 0.f;
};

class FaceAttribNet {
public:
    FaceAttribNet(const std::string& path, Device dev);
    FaceAttrib run(const cv::Mat& rgb, const Roi& face_roi);
    const StageTimes& times() const { return times_; }  // of the last run()
    TfliteModel& model() { return *model_; }

private:
    std::unique_ptr<TfliteModel> model_;
    int in_w_, in_h_;
    StageTimes times_;
};

// ---- OpenVINO gaze-estimation-adas-0002: gaze from both eye crops + head pose ---------------
// PINTO's ONNX of the Open Model Zoo model, converted to TFLite (scripts/fetch_models.sh). Inputs:
// two 60x60 BGR eye crops (0..255; the model normalizes) and head yaw / pitch / roll in degrees;
// output an unnormalized 3-D gaze vector. Crops and angles follow the OMZ gaze_estimation_demo:
// square box 1.8x the eye-corner distance, rotated to undo the head roll (roll input 0, vector
// rotated back). The head pose is our PnP pose as is (yaw / pitch signs checked on my_video:
// flipping either one turns the output against the head).
struct AdasGaze {
    float yaw = 0.f, pitch = 0.f;  // deg, camera frame: yaw + = image right, pitch + = up (as FusedGaze)
    cv::Point2f origin, dir2d;     // drawing: from between the eyes, image-plane direction
};

class AdasGazeNet {
public:
    AdasGazeNet(const std::string& path, Device dev);
    // head_*: PnP head pose (HeadPose), unfiltered.
    AdasGaze run(const cv::Mat& rgb, const FaceMesh& mesh, float head_yaw, float head_pitch, float head_roll);
    const StageTimes& times() const { return times_; }  // of the last run()
    TfliteModel& model() { return *model_; }

private:
    std::unique_ptr<TfliteModel> model_;
    int in_left_ = -1, in_right_ = -1, in_pose_ = -1;
    StageTimes times_;
};

// ---- landmark-derived measures -----------------------------------------------
// Eye aspect ratio for the image-left eye (person's right) and image-right eye.
std::array<float, 2> eye_aspect_ratio(const FaceMesh& mesh);

}  // namespace dms
