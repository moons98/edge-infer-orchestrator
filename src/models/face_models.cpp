#include "models/face_models.h"

#include <algorithm>
#include <cmath>

#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>

namespace dms {

namespace {

// Input tensor is NHWC (or NHW for grayscale); returns {W, H}.
std::pair<int, int> input_wh(const TfliteModel& m) {
    const auto& d = m.inputs().at(0).dims;
    return {d.at(2), d.at(1)};
}

// Pick an output by the size of its last dimension (tensor names are not stable across exports).
int output_by_last_dim(const TfliteModel& m, int last, int rank = -1) {
    const auto& outs = m.outputs();
    for (size_t i = 0; i < outs.size(); ++i) {
        const auto& d = outs[i].dims;
        if (!d.empty() && d.back() == last && (rank < 0 || static_cast<int>(d.size()) == rank)) return static_cast<int>(i);
    }
    throw std::runtime_error("no output with last dim " + std::to_string(last) + " in " + m.path());
}

float dist(cv::Point2f a, cv::Point2f b) { return std::hypot(a.x - b.x, a.y - b.y); }

// MediaPipe face mesh indices.
constexpr int kEyeL_Outer = 33, kEyeL_Inner = 133;   // image-left eye (person's right)
constexpr int kEyeR_Inner = 362, kEyeR_Outer = 263;  // image-right eye (person's left)
constexpr std::array<int, 6> kEarL = {33, 160, 158, 133, 153, 144};
constexpr std::array<int, 6> kEarR = {362, 385, 387, 263, 373, 380};

}  // namespace

// ---- detectors: shared helpers ------------------------------------------------

namespace {

struct Letterbox {
    cv::Mat canvas;
    float scale;
    int px, py;
    cv::Point2f unmap(float x, float y) const { return {(x - px) / scale, (y - py) / scale}; }
};

// Keep aspect, center, pad with `pad`.
Letterbox letterbox(const cv::Mat& rgb, int w, int h, int pad) {
    Letterbox lb;
    lb.scale = std::min(static_cast<float>(w) / rgb.cols, static_cast<float>(h) / rgb.rows);
    const int nw = std::lround(rgb.cols * lb.scale), nh = std::lround(rgb.rows * lb.scale);
    lb.px = (w - nw) / 2;
    lb.py = (h - nh) / 2;
    lb.canvas = cv::Mat(h, w, CV_8UC3, cv::Scalar(pad, pad, pad));
    cv::resize(rgb, lb.canvas(cv::Rect(lb.px, lb.py, nw, nh)), cv::Size(nw, nh), 0, 0, cv::INTER_LINEAR);
    return lb;
}

void sort_by_area(std::vector<FaceDet>& v) {
    std::sort(v.begin(), v.end(), [](const FaceDet& a, const FaceDet& b) { return a.box.area() > b.box.area(); });
}

}  // namespace

// ---- YoloFaceDetector ---------------------------------------------------------

YoloFaceDetector::YoloFaceDetector(const std::string& path, Device dev, float conf, float iou) : conf_(conf), iou_(iou) {
    model_ = std::make_unique<TfliteModel>(path, dev);
    std::tie(in_w_, in_h_) = input_wh(*model_);
    o_boxes_ = output_by_last_dim(*model_, 4);
    o_scores_ = output_by_last_dim(*model_, 1);
    o_kps_ = output_by_last_dim(*model_, 10);
}

std::vector<FaceDet> YoloFaceDetector::run(const cv::Mat& rgb) {
    // Pad 114 matches the exported model's letterbox.
    const Letterbox lb = letterbox(rgb, in_w_, in_h_, 114);
    model_->set_input_image(0, lb.canvas);
    last_ms_ = model_->invoke();

    const auto boxes = model_->output_float(o_boxes_);
    const auto scores = model_->output_float(o_scores_);
    const auto kps = model_->output_float(o_kps_);
    const size_t n = scores.size();

    std::vector<cv::Rect2d> rects;
    std::vector<float> confs;
    std::vector<size_t> idx;
    for (size_t i = 0; i < n; ++i) {
        if (scores[i] < conf_) continue;
        const float cx = boxes[i * 4], cy = boxes[i * 4 + 1], w = boxes[i * 4 + 2], h = boxes[i * 4 + 3];
        rects.emplace_back(cx - w / 2, cy - h / 2, w, h);
        confs.push_back(scores[i]);
        idx.push_back(i);
    }
    std::vector<int> keep;
    cv::dnn::NMSBoxes(rects, confs, conf_, iou_, keep);

    std::vector<FaceDet> out;
    for (int k : keep) {
        FaceDet d;
        const auto& r = rects[k];
        cv::Point2f tl = lb.unmap(r.x, r.y), br = lb.unmap(r.x + r.width, r.y + r.height);
        d.box = cv::Rect2f(tl, br);
        d.score = confs[k];
        const size_t i = idx[k];
        for (int j = 0; j < 5; ++j) d.kps.push_back(lb.unmap(kps[i * 10 + j * 2], kps[i * 10 + j * 2 + 1]));
        out.push_back(d);
    }
    sort_by_area(out);
    return out;
}

// ---- BlazeFaceDetector --------------------------------------------------------
// Mirrors MediaPipe face_detection_short_range: SsdAnchorsCalculator (4 layers, strides
// 8/16/16/16, 2 anchors per layer, fixed 1x1 anchor size -> 16x16x2 + 8x8x6 = 896) and
// TensorsToDetectionsCalculator (x/y/w/h scale = input size, sigmoid scores, clip 100),
// then weighted NMS. Input range [-1, 1], letterboxed with black borders.

BlazeFaceDetector::BlazeFaceDetector(const std::string& path, Device dev, float conf, float iou) : conf_(conf), iou_(iou) {
    model_ = std::make_unique<TfliteModel>(path, dev);
    std::tie(in_w_, in_h_) = input_wh(*model_);
    o_regs_ = output_by_last_dim(*model_, 16);
    o_scores_ = output_by_last_dim(*model_, 1);

    const std::array<int, 4> strides = {8, 16, 16, 16};
    for (size_t l = 0; l < strides.size();) {
        size_t last = l;
        int per_cell = 0;
        while (last < strides.size() && strides[last] == strides[l]) {
            per_cell += 2;  // aspect ratio 1.0 + interpolated scale
            ++last;
        }
        const int fw = (in_w_ + strides[l] - 1) / strides[l], fh = (in_h_ + strides[l] - 1) / strides[l];
        for (int y = 0; y < fh; ++y)
            for (int x = 0; x < fw; ++x)
                for (int a = 0; a < per_cell; ++a) anchors_.emplace_back((x + 0.5f) / fw, (y + 0.5f) / fh);
        l = last;
    }
    const size_t n = model_->outputs()[o_scores_].bytes / sizeof(float);
    if (anchors_.size() != n)
        throw std::runtime_error("BlazeFace anchor count " + std::to_string(anchors_.size()) + " != outputs " +
                                 std::to_string(n));
}

std::vector<FaceDet> BlazeFaceDetector::run(const cv::Mat& rgb) {
    const Letterbox lb = letterbox(rgb, in_w_, in_h_, 0);
    cv::Mat f;
    lb.canvas.convertTo(f, CV_32FC3, 1.0 / 127.5, -1.0);
    model_->set_input_float(0, f);
    last_ms_ = model_->invoke();

    const auto regs = model_->output_float(o_regs_);
    const auto scores = model_->output_float(o_scores_);

    struct Cand { float score; cv::Rect2f box; std::array<cv::Point2f, 6> kps; };
    std::vector<Cand> cands;
    for (size_t i = 0; i < anchors_.size(); ++i) {
        const float logit = std::clamp(scores[i], -100.f, 100.f);
        const float p = 1.f / (1.f + std::exp(-logit));
        if (p < conf_) continue;
        const float* r = &regs[i * 16];
        const cv::Point2f a = anchors_[i];
        // Regressors are in input pixels; anchors are normalized. Work in input pixels.
        const float cx = r[0] + a.x * in_w_, cy = r[1] + a.y * in_h_, w = r[2], h = r[3];
        Cand c;
        c.score = p;
        c.box = cv::Rect2f(cx - w / 2, cy - h / 2, w, h);
        for (int k = 0; k < 6; ++k) c.kps[k] = {r[4 + k * 2] + a.x * in_w_, r[5 + k * 2] + a.y * in_h_};
        cands.push_back(c);
    }
    std::sort(cands.begin(), cands.end(), [](const Cand& x, const Cand& y) { return x.score > y.score; });

    // Weighted NMS: average each cluster of overlapping candidates by score (steadier than plain NMS).
    auto iou = [](const cv::Rect2f& x, const cv::Rect2f& y) {
        const float inter = (x & y).area();
        return inter / (x.area() + y.area() - inter + 1e-6f);
    };
    std::vector<FaceDet> out;
    std::vector<bool> used(cands.size(), false);
    for (size_t i = 0; i < cands.size(); ++i) {
        if (used[i]) continue;
        float wsum = 0.f;
        cv::Point2f tl(0, 0), br(0, 0);
        std::array<cv::Point2f, 6> kps{};
        for (size_t j = i; j < cands.size(); ++j) {
            if (used[j] || iou(cands[i].box, cands[j].box) < iou_) continue;
            used[j] = true;
            const float w = cands[j].score;
            wsum += w;
            tl += w * cands[j].box.tl();
            br += w * cands[j].box.br();
            for (int k = 0; k < 6; ++k) kps[k] += w * cands[j].kps[k];
        }
        FaceDet d;
        d.score = cands[i].score;
        const cv::Point2f t = tl / wsum, b = br / wsum;
        d.box = cv::Rect2f(lb.unmap(t.x, t.y), lb.unmap(b.x, b.y));
        for (int k = 0; k < 6; ++k) d.kps.push_back(lb.unmap(kps[k].x / wsum, kps[k].y / wsum));
        out.push_back(d);
    }
    sort_by_area(out);
    return out;
}

// ---- FaceLandmarker -----------------------------------------------------------

FaceLandmarker::FaceLandmarker(const std::string& path, Device dev)
    : model_(std::make_unique<TfliteModel>(path, dev)) {
    std::tie(in_w_, in_h_) = input_wh(*model_);
    const auto& outs = model_->outputs();
    for (size_t i = 0; i < outs.size(); ++i)
        if (!outs[i].dims.empty() && outs[i].dims.back() == 478 * 3) v2_ = true, o_lms_ = static_cast<int>(i);
    if (v2_) {
        // Presence is the 4-D [1,1,1,1] output; the extra [1,1] output is unused.
        o_scores_ = -1;
        for (size_t i = 0; i < outs.size(); ++i)
            if (static_cast<int>(i) != o_lms_ && outs[i].dims.size() == 4) o_scores_ = static_cast<int>(i);
        if (o_scores_ < 0) throw std::runtime_error("v2 landmark: presence output not found in " + path);
    } else {
        o_lms_ = output_by_last_dim(*model_, 3, 3);
        o_scores_ = o_lms_ == 0 ? 1 : 0;
    }
}

Roi FaceLandmarker::roi_from_detection(const FaceDet& det) {
    cv::Point2f a = det.kps[0], b = det.kps[1];
    if (a.x > b.x) std::swap(a, b);
    Roi roi;
    roi.center = (det.box.tl() + det.box.br()) * 0.5f;
    roi.width = roi.height = std::max(det.box.width, det.box.height) * 1.5f;
    roi.angle = std::atan2(b.y - a.y, b.x - a.x);
    return roi;
}

Roi FaceLandmarker::roi_from_mesh(const FaceMesh& mesh) {
    return square_roi_from_points(mesh.pts, mesh.pts[kEyeL_Outer], mesh.pts[kEyeR_Outer], 1.5f);
}

FaceMesh FaceLandmarker::run(const cv::Mat& rgb, const Roi& roi) {
    cv::Matx23f a;
    cv::Mat crop = crop_roi(rgb, roi, in_w_, in_h_, &a);
    model_->set_input_image(0, crop);
    last_ms_ = model_->invoke();

    FaceMesh mesh;
    const float s = model_->output_float(o_scores_).at(0);
    mesh.score = v2_ ? 1.f / (1.f + std::exp(-std::clamp(s, -100.f, 100.f))) : s;
    const auto lms = model_->output_float(o_lms_);
    const float sx = v2_ ? 1.f : static_cast<float>(in_w_), sy = v2_ ? 1.f : static_cast<float>(in_h_);
    const cv::Matx23f inv = invert_affine(a);
    mesh.pts.reserve(lms.size() / 3);
    mesh.z.reserve(lms.size() / 3);
    // z shares x's scale (crop pixels for v2, crop-normalized for v1); bring it to frame pixels.
    const float zs = sx * roi.width / in_w_;
    for (size_t i = 0; i + 2 < lms.size(); i += 3) {
        mesh.pts.push_back(apply_affine(inv, {lms[i] * sx, lms[i + 1] * sy}));
        mesh.z.push_back(lms[i + 2] * zs);
    }
    return mesh;
}

// ---- FaceBlendshapes ----------------------------------------------------------

namespace {
// mediapipe/tasks/cc/vision/face_landmarker/face_blendshapes_graph.cc kLandmarksSubsetIdxs
constexpr std::array<int, 146> kBlendshapeSubset = {
    0,   1,   4,   5,   6,   7,   8,   10,  13,  14,  17,  21,  33,  37,  39,  40,  46,  52,  53,  54,  55,  58,
    61,  63,  65,  66,  67,  70,  78,  80,  81,  82,  84,  87,  88,  91,  93,  95,  103, 105, 107, 109, 127, 132,
    133, 136, 144, 145, 146, 148, 149, 150, 152, 153, 154, 155, 157, 158, 159, 160, 161, 162, 163, 168, 172, 173,
    176, 178, 181, 185, 191, 195, 197, 234, 246, 249, 251, 263, 267, 269, 270, 276, 282, 283, 284, 285, 288, 291,
    293, 295, 296, 297, 300, 308, 310, 311, 312, 314, 317, 318, 321, 323, 324, 332, 334, 336, 338, 356, 361, 362,
    365, 373, 374, 375, 377, 378, 379, 380, 381, 382, 384, 385, 386, 387, 388, 389, 390, 397, 398, 400, 402, 405,
    409, 415, 454, 466, 468, 469, 470, 471, 472, 473, 474, 475, 476, 477};
}  // namespace

FaceBlendshapes::FaceBlendshapes(const std::string& path, Device dev)
    : model_(std::make_unique<TfliteModel>(path, dev)) {}

Blendshapes FaceBlendshapes::run(const FaceMesh& mesh) {
    if (mesh.pts.size() < 478) throw std::runtime_error("blendshapes need a 478-point (v2) mesh");
    // MediaPipe feeds absolute image-pixel (x, y) of the subset (LandmarksToTensor with IMAGE_SIZE).
    cv::Mat in(146, 2, CV_32F);
    for (int i = 0; i < 146; ++i) {
        in.at<float>(i, 0) = mesh.pts[kBlendshapeSubset[i]].x;
        in.at<float>(i, 1) = mesh.pts[kBlendshapeSubset[i]].y;
    }
    model_->set_input_float(0, in);
    last_ms_ = model_->invoke();
    const auto out = model_->output_float(0);
    Blendshapes b;
    for (size_t i = 0; i < b.v.size() && i < out.size(); ++i) b.v[i] = out[i];
    return b;
}

// ---- FaceAttribNet ------------------------------------------------------------

FaceAttribNet::FaceAttribNet(const std::string& path, Device dev)
    : model_(std::make_unique<TfliteModel>(path, dev)) {
    std::tie(in_w_, in_h_) = input_wh(*model_);
}

FaceAttrib FaceAttribNet::run(const cv::Mat& rgb, const Roi& face_roi) {
    cv::Mat crop = crop_roi(rgb, face_roi, in_w_, in_h_);
    model_->set_input_image(0, crop);
    last_ms_ = model_->invoke();
    const auto p = model_->output_float(0);
    FaceAttrib a;
    a.left_eye_open = p.at(0);
    a.right_eye_open = p.at(1);
    a.glasses = p.at(2);
    a.mask = p.at(3);
    a.sunglasses = p.at(4);
    return a;
}

// ---- EyeGazeNet ---------------------------------------------------------------

EyeGazeNet::EyeGazeNet(const std::string& path, Device dev)
    : model_(std::make_unique<TfliteModel>(path, dev)) {
    const auto& d = model_->inputs().at(0).dims;  // [1, 96, 160]
    in_h_ = d.at(1);
    in_w_ = d.at(2);
    o_pitchyaw_ = output_by_last_dim(*model_, 2, 2);
    o_landmarks_ = output_by_last_dim(*model_, 2, 3);
}

EyeGaze EyeGazeNet::run(const cv::Mat& rgb, const FaceMesh& mesh) {
    // Crop per the upstream repo: eye width = 1.5 x corner distance -> 160 px, centered between corners.
    // The image-left eye (person's right) is mirrored so both look like the same eye, and its yaw is negated.
    const std::array<std::pair<int, int>, 2> corners = {{{kEyeL_Outer, kEyeL_Inner}, {kEyeR_Inner, kEyeR_Outer}}};
    cv::Mat gray;
    cv::cvtColor(rgb, gray, cv::COLOR_RGB2GRAY);

    EyeGaze g;
    float pitch = 0.f, yaw = 0.f;
    last_ms_ = 0;
    for (int e = 0; e < 2; ++e) {
        const cv::Point2f p0 = mesh.pts[corners[e].first], p1 = mesh.pts[corners[e].second];
        Roi roi;
        roi.center = (p0 + p1) * 0.5f;
        roi.width = 1.5f * dist(p0, p1);
        roi.height = roi.width * in_h_ / in_w_;
        roi.angle = std::atan2(p1.y - p0.y, p1.x - p0.x);
        g.eye_center[e] = roi.center;
        g.eye_roi[e] = roi;

        cv::Matx23f a;
        cv::Mat eye = crop_roi(gray, roi, in_w_, in_h_, &a);
        cv::equalizeHist(eye, eye);
        if (e == 0) cv::flip(eye, eye, 1);
        cv::Mat f;
        eye.convertTo(f, CV_32F, 1.0 / 255.0);
        model_->set_input_float(0, f);
        last_ms_ += model_->invoke();

        const auto py = model_->output_float(o_pitchyaw_);
        g.eye_pitch[e] = py.at(0);
        g.eye_yaw[e] = e == 0 ? -py.at(1) : py.at(1);
        pitch += g.eye_pitch[e];
        yaw += g.eye_yaw[e];

        // Landmarks are (y, x) on the half-resolution heatmap grid. 0..15 = eyelid margin,
        // with 0 and 8 the eye corners, so i and 16-i sit on opposite lids at similar x.
        const auto lm = model_->output_float(o_landmarks_);
        const float s = 2.f;  // heatmap -> crop pixels
        std::array<cv::Point2f, 16> lid;
        for (int i = 0; i < 16; ++i) {
            float x = lm[i * 2 + 1] * s, y = lm[i * 2] * s;
            if (e == 0) x = in_w_ - x;
            lid[i] = {x, y};
        }
        float gap = 0.f;
        for (int i = 2; i <= 6; ++i) gap += std::abs(lid[i].y - lid[16 - i].y);
        const float width = dist(lid[0], lid[8]);
        g.openness[e] = width > 1.f ? gap / 5.f / width : 0.f;
        const cv::Matx23f inv = invert_affine(a);
        for (int i = 0; i < 16; ++i) g.lids[e][i] = apply_affine(inv, lid[i]);
    }
    g.pitch = pitch / 2;
    g.yaw = yaw / 2;
    return g;
}

// ---- measures -----------------------------------------------------------------

std::array<float, 2> eye_aspect_ratio(const FaceMesh& mesh) {
    auto ear = [&](const std::array<int, 6>& k) {
        const auto& p = mesh.pts;
        const float h = dist(p[k[0]], p[k[3]]);
        return h > 1e-3f ? (dist(p[k[1]], p[k[5]]) + dist(p[k[2]], p[k[4]])) / (2.f * h) : 0.f;
    };
    return {ear(kEarL), ear(kEarR)};
}

}  // namespace dms
