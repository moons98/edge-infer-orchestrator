#include "models/face_models.h"

#include <algorithm>
#include <cmath>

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
constexpr int kEyeL_Outer = 33;   // image-left eye (person's right)
constexpr int kEyeR_Outer = 263;  // image-right eye (person's left)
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
    StageClock clk(times_);
    const Letterbox lb = letterbox(rgb, in_w_, in_h_, 0);
    cv::Mat f;
    lb.canvas.convertTo(f, CV_32FC3, 1.0 / 127.5, -1.0);
    model_->set_input_float(0, f);
    clk.infer_begin();
    model_->invoke();
    clk.infer_end();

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
    o_lms_ = output_by_last_dim(*model_, 478 * 3);
    // Presence is the 4-D [1,1,1,1] output; the extra [1,1] output is unused.
    o_scores_ = -1;
    const auto& outs = model_->outputs();
    for (size_t i = 0; i < outs.size(); ++i)
        if (static_cast<int>(i) != o_lms_ && outs[i].dims.size() == 4) o_scores_ = static_cast<int>(i);
    if (o_scores_ < 0) throw std::runtime_error("landmark: presence output not found in " + path);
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
    StageClock clk(times_);
    cv::Matx23f a;
    cv::Mat crop = crop_roi(rgb, roi, in_w_, in_h_, &a);
    model_->set_input_image(0, crop);
    clk.infer_begin();
    model_->invoke();
    clk.infer_end();

    FaceMesh mesh;
    const float s = model_->output_float(o_scores_).at(0);
    mesh.score = 1.f / (1.f + std::exp(-std::clamp(s, -100.f, 100.f)));
    const auto lms = model_->output_float(o_lms_);
    const cv::Matx23f inv = invert_affine(a);
    mesh.pts.reserve(lms.size() / 3);
    mesh.z.reserve(lms.size() / 3);
    // z is in crop pixels like x; bring it to frame pixels.
    const float zs = roi.width / in_w_;
    for (size_t i = 0; i + 2 < lms.size(); i += 3) {
        mesh.pts.push_back(apply_affine(inv, {lms[i], lms[i + 1]}));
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
    : model_(std::make_unique<TfliteModel>(path, dev)),
      normalize_(model_->inputs().at(0).name.find("normalized") != std::string::npos) {}

Blendshapes FaceBlendshapes::run(const FaceMesh& mesh) {
    StageClock clk(times_);
    if (mesh.pts.size() < 478) throw std::runtime_error("blendshapes need a 478-point mesh");
    // MediaPipe feeds absolute image-pixel (x, y) of the subset (LandmarksToTensor with IMAGE_SIZE).
    cv::Mat in(146, 2, CV_32F);
    for (int i = 0; i < 146; ++i) {
        in.at<float>(i, 0) = mesh.pts[kBlendshapeSubset[i]].x;
        in.at<float>(i, 1) = mesh.pts[kBlendshapeSubset[i]].y;
    }
    if (normalize_) {
        cv::Mat mean;
        cv::reduce(in, mean, 0, cv::REDUCE_AVG);
        in -= cv::repeat(mean, in.rows, 1);
        double dist = 0;
        for (int i = 0; i < in.rows; ++i) dist += std::hypot(in.at<float>(i, 0), in.at<float>(i, 1));
        in /= std::max(1e-6, dist / in.rows);
    }
    model_->set_input_float(0, in);
    clk.infer_begin();
    model_->invoke();
    clk.infer_end();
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
    StageClock clk(times_);
    cv::Mat crop = crop_roi(rgb, face_roi, in_w_, in_h_);
    model_->set_input_image(0, crop);
    clk.infer_begin();
    model_->invoke();
    clk.infer_end();
    const auto p = model_->output_float(0);
    FaceAttrib a;
    a.left_eye_open = p.at(0);
    a.right_eye_open = p.at(1);
    a.glasses = p.at(2);
    a.mask = p.at(3);
    a.sunglasses = p.at(4);
    return a;
}

// ---- AdasGazeNet --------------------------------------------------------------

AdasGazeNet::AdasGazeNet(const std::string& path, Device dev) : model_(std::make_unique<TfliteModel>(path, dev)) {
    // Inputs by name: the converted model keeps "left_eye_image" / "right_eye_image" /
    // "head_pose_angles..." inside its tensor names, but not their order.
    const auto& in = model_->inputs();
    for (size_t i = 0; i < in.size(); ++i) {
        const std::string& n = in[i].name;
        if (n.find("left_eye") != std::string::npos) in_left_ = static_cast<int>(i);
        else if (n.find("right_eye") != std::string::npos) in_right_ = static_cast<int>(i);
        else if (n.find("head_pose") != std::string::npos) in_pose_ = static_cast<int>(i);
    }
    if (in_left_ < 0 || in_right_ < 0 || in_pose_ < 0) throw std::runtime_error("unexpected inputs in " + path);
}

AdasGaze AdasGazeNet::run(const cv::Mat& rgb, const FaceMesh& mesh, float head_yaw, float head_pitch, float head_roll) {
    StageClock clk(times_);
    // OMZ "left eye" = the subject's left = image-right eye (corners 362 / 263).
    auto eye = [&](int a, int b) {
        const cv::Point2f p0 = mesh.pts[a], p1 = mesh.pts[b], c = (p0 + p1) * 0.5f;
        const double size = 1.8 * dist(p0, p1);
        cv::Mat m = cv::getRotationMatrix2D(c, head_roll, 60.0 / std::max(size, 1.0));
        m.at<double>(0, 2) += 30.0 - c.x;
        m.at<double>(1, 2) += 30.0 - c.y;
        cv::Mat crop, bgr, f;
        cv::warpAffine(rgb, crop, m, cv::Size(60, 60), cv::INTER_LINEAR, cv::BORDER_REPLICATE);
        cv::cvtColor(crop, bgr, cv::COLOR_RGB2BGR);
        bgr.convertTo(f, CV_32FC3);
        return f;
    };
    model_->set_input_float(in_left_, eye(362, 263));
    model_->set_input_float(in_right_, eye(33, 133));
    model_->set_input_float(in_pose_, cv::Mat(1, 3, CV_32F, std::array<float, 3>{head_yaw, head_pitch, 0.f}.data()).clone());
    clk.infer_begin();
    model_->invoke();
    clk.infer_end();

    const auto v = model_->output_float(0);
    const float n = std::max(1e-6f, std::sqrt(v.at(0) * v.at(0) + v.at(1) * v.at(1) + v.at(2) * v.at(2)));
    // Undo the roll alignment, then the demo's angles (gazeVectorToGazeAngles).
    const float cs = std::cos(head_roll * static_cast<float>(M_PI) / 180), sn = std::sin(head_roll * static_cast<float>(M_PI) / 180);
    const float x = (v[0] * cs + v[1] * sn) / n, y = (-v[0] * sn + v[1] * cs) / n, z = v[2] / n;
    AdasGaze g;
    g.yaw = static_cast<float>((M_PI / 2 + std::atan2(z, x)) * 180 / M_PI);
    g.pitch = static_cast<float>((M_PI / 2 - std::acos(std::clamp(y, -1.f, 1.f))) * 180 / M_PI);
    g.origin = (mesh.pts[133] + mesh.pts[362]) * 0.5f;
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
