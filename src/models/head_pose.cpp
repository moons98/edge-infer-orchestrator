#include "models/head_pose.h"

#include <cmath>

#include <opencv2/calib3d.hpp>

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
    hp.fit_obs = img;
    cv::projectPoints(obj, rvec, tvec, K, cv::noArray(), hp.fit_proj);
    hp.valid = true;
    return hp;
}

// ---- gaze -----------------------------------------------------------------------

FusedGaze fuse_gaze(const HeadPose& head, const Blendshapes& bs, const FaceMesh& mesh, EyeUse use,
                    const GazeFusionConfig& cfg) {
    FusedGaze g;
    if (!head.valid || mesh.pts.size() < 468) return g;
    const auto& v = bs.v;
    // ARKit: 11/12 lookDown L/R, 13/14 lookIn L/R, 15/16 lookOut L/R, 17/18 lookUp L/R (L = subject's left).
    // Subject's right eye is the image-left eye (0). "+ h" = toward image right, "+ v" = up.
    const float h0 = v[14] - v[16], h1 = v[15] - v[13];
    const float v0 = v[18] - v[12], v1 = v[17] - v[11];
    float h, vv;
    switch (use) {
        case EyeUse::NONE: h = vv = 0.f; break;
        case EyeUse::IMG_RIGHT: h = h1, vv = v1; break;
        case EyeUse::IMG_LEFT: h = h0, vv = v0; break;
        case EyeUse::BOTH: h = (h0 + h1) / 2, vv = (v0 + v1) / 2; break;
    }
    g.eye_used = static_cast<int>(use);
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

}  // namespace dms
