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
    double last_ms() const { return last_ms_; }
    TfliteModel& model() { return *model_; }

private:
    std::unique_ptr<TfliteModel> model_;
    int in_w_ = 0, in_h_ = 0;
    std::vector<cv::Point2f> anchors_;  // normalized centers, fixed size 1x1
    int o_regs_, o_scores_;
    float conf_, iou_;
    double last_ms_ = 0;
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
    double last_ms() const { return last_ms_; }
    TfliteModel& model() { return *model_; }

    static Roi roi_from_detection(const FaceDet& det);
    static Roi roi_from_mesh(const FaceMesh& mesh);

private:
    std::unique_ptr<TfliteModel> model_;
    int in_w_, in_h_;
    int o_scores_, o_lms_;
    double last_ms_ = 0;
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
    double last_ms() const { return last_ms_; }
    TfliteModel& model() { return *model_; }

private:
    std::unique_ptr<TfliteModel> model_;
    double last_ms_ = 0;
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
    double last_ms() const { return last_ms_; }
    TfliteModel& model() { return *model_; }

private:
    std::unique_ptr<TfliteModel> model_;
    int in_w_, in_h_;
    double last_ms_ = 0;
};

// ---- landmark-derived measures -----------------------------------------------
// Eye aspect ratio for the image-left eye (person's right) and image-right eye.
std::array<float, 2> eye_aspect_ratio(const FaceMesh& mesh);

}  // namespace dms
