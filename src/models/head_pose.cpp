#include "models/head_pose.h"

#include <cmath>
#include <fstream>
#include <stdexcept>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

namespace dms {

namespace {

constexpr float kRad2Deg = 57.29578f;

// MediaPipe canonical_face_model.obj (cm; x = image right when frontal, y up, z toward the
// viewer). Rigid-ish points only: nose, eye corners, forehead, chin, cheeks, mouth corners.
const std::vector<std::pair<int, cv::Point3f>> kCanonical = {
    {1, {0.000000f, -1.126865f, 7.475604f}},   {4, {0.000000f, -0.463170f, 7.586580f}},
    {6, {0.000000f, 2.473255f, 5.788627f}},    {10, {0.000000f, 8.261778f, 4.481535f}},
    {33, {-4.445859f, 2.663991f, 3.173422f}},  {61, {-2.456206f, -4.342621f, 4.283884f}},
    {133, {-1.856432f, 2.585245f, 3.757904f}}, {152, {0.000000f, -9.403378f, 4.264492f}},
    {168, {0.000000f, 3.271027f, 5.236015f}},  {199, {0.000000f, -7.942194f, 5.181173f}},
    {234, {-7.664182f, 0.673132f, -2.435867f}}, {263, {4.445859f, 2.663991f, 3.173422f}},
    {291, {2.456206f, -4.342621f, 4.283884f}}, {362, {1.856432f, 2.585245f, 3.757904f}},
    {454, {7.664182f, 0.673132f, -2.435867f}},
};

// Face frame (y up, z toward viewer) -> OpenCV camera frame (y down, z away from camera).
cv::Point3f to_cv(const cv::Point3f& p) { return {p.x, -p.y, -p.z}; }

std::vector<float> read_f32(const std::string& path, size_t n) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::vector<float> v(n);
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(float)));
    if (static_cast<size_t>(f.gcount()) != n * sizeof(float)) throw std::runtime_error("short read " + path);
    return v;
}

cv::Matx33f rot_x(float a) { return {1, 0, 0, 0, std::cos(a), -std::sin(a), 0, std::sin(a), std::cos(a)}; }
cv::Matx33f rot_y(float a) { return {std::cos(a), 0, std::sin(a), 0, 1, 0, -std::sin(a), 0, std::cos(a)}; }
cv::Matx33f rot_z(float a) { return {std::cos(a), -std::sin(a), 0, std::sin(a), std::cos(a), 0, 0, 0, 1}; }

}  // namespace

// ---- PnP ----------------------------------------------------------------------

HeadPose PnPHeadPose::estimate(const FaceMesh& mesh, cv::Size frame) const {
    HeadPose hp;
    if (mesh.pts.size() < 468) return hp;
    std::vector<cv::Point3f> obj;
    std::vector<cv::Point2f> img;
    for (const auto& [idx, p] : kCanonical) {
        obj.push_back(to_cv(p));
        img.push_back(mesh.pts[idx]);
    }
    const float f = static_cast<float>(frame.width);
    const cv::Matx33f K(f, 0, frame.width / 2.f, 0, f, frame.height / 2.f, 0, 0, 1);
    cv::Vec3d rvec, tvec;
    if (!cv::solvePnP(obj, img, K, cv::noArray(), rvec, tvec, false, cv::SOLVEPNP_SQPNP)) return hp;

    cv::Matx33d R;
    cv::Rodrigues(rvec, R);
    // camera <- face: camera = R * F * face, F flips y/z (face y-up/z-toward-viewer -> OpenCV).
    hp.R_cam = cv::Matx33f(R * cv::Matx33d(1, 0, 0, 0, -1, 0, 0, 0, -1));
    // Express the rotation in the face frame so frontal = (0, 0, 0): undo the axis flip.
    const cv::Matx33d F(1, 0, 0, 0, -1, 0, 0, 0, -1);
    const cv::Matx33d Rf = F * R * F;
    cv::Matx33d Rq, Qq;
    const cv::Vec3d e = cv::RQDecomp3x3(Rf, Rq, Qq);  // degrees about x, y, z
    hp.pitch = static_cast<float>(e[0]);
    hp.yaw = static_cast<float>(e[1]);
    hp.roll = static_cast<float>(e[2]);

    // Axes from the nose tip, 8 cm long.
    const cv::Point3f nose = kCanonical[0].second;
    const float L = 8.f;
    std::vector<cv::Point3f> pts = {to_cv(nose), to_cv(nose + cv::Point3f(L, 0, 0)), to_cv(nose + cv::Point3f(0, L, 0)),
                                    to_cv(nose + cv::Point3f(0, 0, L))};
    std::vector<cv::Point2f> proj;
    cv::projectPoints(pts, rvec, tvec, K, cv::noArray(), proj);
    hp.origin = proj[0];
    for (int i = 0; i < 3; ++i) hp.axis_tips[i] = proj[i + 1];
    hp.valid = true;
    return hp;
}

// ---- facemap_3dmm ---------------------------------------------------------------

Facemap3dmm::Facemap3dmm(const std::string& path, Device dev, const std::string& basis_dir)
    : model_(std::make_unique<TfliteModel>(path, dev)) {
    const auto& d = model_->inputs().at(0).dims;
    in_h_ = d.at(1);
    in_w_ = d.at(2);
    mean_ = read_f32(basis_dir + "/meanFace.f32", 204);
    basis_id_ = read_f32(basis_dir + "/shapeBasis.f32", 204 * 219);
    basis_exp_ = read_f32(basis_dir + "/blendShape.f32", 204 * 39);
}

Facemap Facemap3dmm::run(const cv::Mat& rgb, const cv::Rect2f& box_f) {
    // Axis-aligned box crop, stretched to the input size (as in qai-hub's app).
    const cv::Rect box = cv::Rect(box_f) & cv::Rect(0, 0, rgb.cols, rgb.rows);
    Facemap fm;
    if (box.width < 8 || box.height < 8) return fm;
    cv::Mat crop;
    cv::resize(rgb(box), crop, cv::Size(in_w_, in_h_), 0, 0, cv::INTER_LINEAR);
    model_->set_input_image(0, crop);
    last_ms_ = model_->invoke();
    const auto o = model_->output_float(0);  // 265; see qai_hub_models facemap_3dmm/utils.py

    const float half_pi = static_cast<float>(CV_PI / 2);
    const float pitch = o[258] * half_pi, yaw = o[259] * half_pi, roll = o[260] * half_pi;
    const float tx = o[261] * 60.f, ty = o[262] * 60.f, tz = 500.f, f = o[263] * 150.f + 450.f;
    fm.pose.pitch = pitch * kRad2Deg;
    fm.pose.yaw = yaw * kRad2Deg;
    fm.pose.roll = roll * kRad2Deg;

    // R = Ryaw(-yaw) * Rpitch(-pitch) * P * Rroll(-roll), P = 180 deg about x (model y-up -> image y-down).
    const cv::Matx33f R = rot_y(-yaw) * rot_x(-pitch) * rot_x(static_cast<float>(-CV_PI)) * rot_z(-roll);

    // crop-centered projection -> frame pixels
    const float sx = static_cast<float>(box.width) / in_w_, sy = static_cast<float>(box.height) / in_h_;
    auto to_frame = [&](cv::Vec3f v) {
        const float x = (v[0] + tx) * f / tz, y = (v[1] + ty) * f / tz;
        return cv::Point2f((x + in_w_ / 2.f) * sx + box.x, (y + in_h_ / 2.f) * sy + box.y);
    };

    // 68 landmarks: mean + B_id a_id + B_exp a_exp, rotated, projected.
    fm.lm68.reserve(68);
    for (int v = 0; v < 68; ++v) {
        cv::Vec3f p;
        for (int c = 0; c < 3; ++c) {
            const int r = v * 3 + c;
            float s = mean_[r];
            for (int k = 0; k < 219; ++k) s += basis_id_[r * 219 + k] * (o[k] * 3.f);
            for (int k = 0; k < 39; ++k) s += basis_exp_[r * 39 + k] * (o[219 + k] * 0.5f + 0.5f);
            p[c] = s;
        }
        fm.lm68.push_back(to_frame(R * p));
    }

    // Axes from the model origin; 60 model units (~ the face's half width).
    fm.pose.origin = to_frame({0, 0, 0});
    const float L = 60.f;
    for (int i = 0; i < 3; ++i) {
        cv::Vec3f a(0, 0, 0);
        a[i] = L;
        fm.pose.axis_tips[i] = to_frame(R * a);
    }
    fm.pose.valid = true;
    return fm;
}

IrisGaze iris_gaze(const FaceMesh& m, const HeadPose& head) {
    IrisGaze g;
    if (m.pts.size() < 478 || m.z.size() < 478 || !head.valid) return g;
    auto p3 = [&](int i) { return cv::Vec3f(m.pts[i].x, m.pts[i].y, m.z[i]); };
    // image-left eye: corners 33/133, iris 468; image-right eye: corners 362/263, iris 473
    const std::array<std::array<int, 3>, 2> eyes = {{{33, 133, 468}, {362, 263, 473}}};
    const cv::Vec3f back = head.R_cam * cv::Vec3f(0, 0, -1);  // face -Z (into the head) in camera frame
    float ys = 0.f, ps = 0.f;
    for (int e = 0; e < 2; ++e) {
        const cv::Vec3f c0 = p3(eyes[e][0]), c1 = p3(eyes[e][1]), iris = p3(eyes[e][2]);
        const float width = static_cast<float>(cv::norm(c1 - c0));
        // Eyeball radius ~12 mm vs ~30 mm corner-to-corner width.
        const cv::Vec3f center = (c0 + c1) * 0.5f + back * (0.42f * width);
        cv::Vec3f d = iris - center;
        const float n = static_cast<float>(cv::norm(d));
        if (n < 1e-3f) return g;
        d /= n;
        // camera frame: x right, y down, z away. Looking at the camera = -z.
        g.eye_yaw[e] = std::atan2(d[0], -d[2]) * kRad2Deg;
        g.eye_pitch[e] = std::atan2(-d[1], -d[2]) * kRad2Deg;
        g.iris[e] = m.pts[eyes[e][2]];
        g.dir2d[e] = {d[0], d[1]};
        ys += g.eye_yaw[e];
        ps += g.eye_pitch[e];
    }
    g.yaw = ys / 2;
    g.pitch = ps / 2;
    g.valid = true;
    return g;
}

FusedGaze fuse_gaze(const HeadPose& head, const Blendshapes& bs, const FaceMesh& mesh, const GazeFusionConfig& cfg) {
    FusedGaze g;
    if (!head.valid || mesh.pts.size() < 468) return g;
    const auto& v = bs.v;
    // ARKit: 11/12 lookDown L/R, 13/14 lookIn L/R, 15/16 lookOut L/R, 17/18 lookUp L/R (L = subject's left).
    // Subject's right eye is the image-left eye (0). "+ h" = toward image right, "+ v" = up.
    const float h0 = v[14] - v[16], h1 = v[15] - v[13];
    const float v0 = v[18] - v[12], v1 = v[17] - v[11];
    float h, vv;
    if (std::abs(head.yaw) > cfg.head_only_deg) {
        h = vv = 0.f;
        g.eye_used = 2;
    } else if (head.yaw < -cfg.near_eye_deg) {  // turned toward image left: image-right eye is nearer
        h = h1, vv = v1, g.eye_used = 1;
    } else if (head.yaw > cfg.near_eye_deg) {
        h = h0, vv = v0, g.eye_used = 0;
    } else {
        h = (h0 + h1) / 2, vv = (v0 + v1) / 2;
    }
    g.eye_yaw = h * cfg.gain_h;
    g.eye_pitch = vv * (vv > 0 ? cfg.gain_up : cfg.gain_down);

    // Eye direction in the face frame (x = image right when frontal, y up, z toward the viewer).
    const float ey = g.eye_yaw / kRad2Deg, ep = g.eye_pitch / kRad2Deg;
    const cv::Vec3f d_face(std::sin(ey) * std::cos(ep), std::sin(ep), std::cos(ey) * std::cos(ep));
    const cv::Vec3f d = head.R_cam * d_face;  // camera frame: x right, y down, z away
    g.yaw = std::atan2(d[0], -d[2]) * kRad2Deg;
    g.pitch = std::atan2(-d[1], -d[2]) * kRad2Deg;
    g.origin = mesh.pts[168];  // nose bridge, between the eyes
    g.dir2d = {d[0], d[1]};
    g.valid = true;
    return g;
}

std::array<float, 2> eye_aspect_ratio68(const std::vector<cv::Point2f>& p) {
    auto d = [](cv::Point2f a, cv::Point2f b) { return std::hypot(a.x - b.x, a.y - b.y); };
    auto ear = [&](int s) {  // s..s+5 = outer corner, upper x2, inner corner, lower x2
        const float h = d(p[s], p[s + 3]);
        return h > 1e-3f ? (d(p[s + 1], p[s + 5]) + d(p[s + 2], p[s + 4])) / (2.f * h) : 0.f;
    };
    if (p.size() < 68) return {0.f, 0.f};
    return {ear(36), ear(42)};
}

}  // namespace dms
