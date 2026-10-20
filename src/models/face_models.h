#pragma once

#include <array>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "infer/tflite_model.h"
#include "models/geometry.h"

// Pre/post-processing for each DMS model. See docs/models.md for the tensor specs.
// All inputs are RGB frames (CV_8UC3); all outputs are in frame pixel coordinates.
namespace dms {

// ---- face detectors ------------------------------------------------------------
struct FaceDet {
    cv::Rect2f box;
    float score = 0.f;
    // kps[0], kps[1] are the two eyes (order differs per model); the rest is model specific:
    //   yolov5_face: nose, mouth left, mouth right
    //   BlazeFace:   nose tip, mouth center, two ear tragions
    std::vector<cv::Point2f> kps;
};

// Faces sorted by box area, largest first (the driver is the closest face).
class FaceDetector {
public:
    virtual ~FaceDetector() = default;
    virtual std::vector<FaceDet> run(const cv::Mat& rgb) = 0;
    virtual const char* name() const = 0;
    double last_ms() const { return last_ms_; }
    TfliteModel& model() { return *model_; }

protected:
    std::unique_ptr<TfliteModel> model_;
    int in_w_ = 0, in_h_ = 0;
    double last_ms_ = 0;
};

// yolov5_face: decoded boxes + 5 keypoints, plain NMS.
class YoloFaceDetector : public FaceDetector {
public:
    YoloFaceDetector(const std::string& path, Device dev, float conf = 0.6f, float iou = 0.5f);
    std::vector<FaceDet> run(const cv::Mat& rgb) override;
    const char* name() const override { return "yolov5_face"; }

private:
    int o_boxes_, o_scores_, o_kps_;
    float conf_, iou_;
};

// MediaPipe BlazeFace short-range (128x128): SSD anchors, raw regressors, weighted NMS.
class BlazeFaceDetector : public FaceDetector {
public:
    BlazeFaceDetector(const std::string& path, Device dev, float conf = 0.5f, float iou = 0.3f);
    std::vector<FaceDet> run(const cv::Mat& rgb) override;
    const char* name() const override { return "blazeface"; }

private:
    std::vector<cv::Point2f> anchors_;  // normalized centers, fixed size 1x1
    int o_regs_, o_scores_;
    float conf_, iou_;
};

// ---- mediapipe face mesh: 468 (v1) / 478 (v2) landmarks ------------------------
// v1: qai-hub mediapipe_face face_landmark_detector, 192x192, landmarks normalized to the crop.
// v2: MediaPipe Tasks face_landmarks_detector, 256x256, landmarks in crop pixels, +10 iris
//     points (468..477), presence as a logit. Indices 0..467 are the same mesh in both.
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
    bool is_v2() const { return v2_; }

    static Roi roi_from_detection(const FaceDet& det);
    static Roi roi_from_mesh(const FaceMesh& mesh);

private:
    std::unique_ptr<TfliteModel> model_;
    int in_w_, in_h_;
    int o_scores_, o_lms_;
    bool v2_ = false;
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
    Blendshapes run(const FaceMesh& mesh);  // needs a 478-point (v2) mesh
    double last_ms() const { return last_ms_; }

private:
    std::unique_ptr<TfliteModel> model_;
    double last_ms_ = 0;
};

// ---- face_attrib_net: eye openness etc. --------------------------------------
struct FaceAttrib {
    float left_eye_open = 0.f, right_eye_open = 0.f;
    float glasses = 0.f, mask = 0.f, sunglasses = 0.f;
};

class FaceAttribNet {
public:
    FaceAttribNet(const std::string& path, Device dev);
    FaceAttrib run(const cv::Mat& rgb, const Roi& face_roi);
    double last_ms() const { return last_ms_; }

private:
    std::unique_ptr<TfliteModel> model_;
    int in_w_, in_h_;
    double last_ms_ = 0;
};

// ---- eyegaze: pitch/yaw per eye ----------------------------------------------
struct EyeGaze {
    float pitch = 0.f, yaw = 0.f;  // radians, averaged over both eyes
    std::array<float, 2> eye_pitch{}, eye_yaw{};  // per eye ([0] image-left), radians, yaw sign already unflipped
    std::array<cv::Point2f, 2> eye_center;
    std::array<Roi, 2> eye_roi;    // [0] = image-left eye, [1] = image-right eye
    // Eyelid openness from EyeNet's 16 eyelid-margin landmarks: mean upper-lower lid gap
    // over the eye width (an EAR-like ratio, but measured on the 160x96 eye crop).
    std::array<float, 2> openness{};
    std::array<std::array<cv::Point2f, 16>, 2> lids;  // eyelid margin, frame pixels
};

class EyeGazeNet {
public:
    EyeGazeNet(const std::string& path, Device dev);
    EyeGaze run(const cv::Mat& rgb, const FaceMesh& mesh);
    double last_ms() const { return last_ms_; }  // both eyes

private:
    std::unique_ptr<TfliteModel> model_;
    int in_w_, in_h_;
    int o_pitchyaw_, o_landmarks_;
    double last_ms_ = 0;
};

// ---- landmark-derived measures -----------------------------------------------
// Eye aspect ratio for the image-left eye (person's right) and image-right eye.
std::array<float, 2> eye_aspect_ratio(const FaceMesh& mesh);

}  // namespace dms
