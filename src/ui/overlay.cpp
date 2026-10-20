#include "ui/overlay.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include <opencv2/imgproc.hpp>

namespace dms {

void ModelStat::record(double t, double ms) {
    last_ms = ms;
    ema_ms = runs == 0 ? ms : 0.9 * ema_ms + 0.1 * ms;
    ++runs;
    last_run_t = t;
    run_times.push_back(t);
    while (!run_times.empty() && t - run_times.front() > 1.0) run_times.erase(run_times.begin());
}

double ModelStat::measured_hz(double now) const {
    // Half-open window (now-1, now]: counting both edges overstates the rate by one.
    return static_cast<double>(std::count_if(run_times.begin(), run_times.end(), [&](double x) { return now - x < 1.0 - 1e-6; }));
}

namespace {

const cv::Scalar kGreen(80, 220, 80), kRed(60, 60, 235), kYellow(40, 210, 240), kWhite(240, 240, 240),
    kGray(150, 150, 150), kCyan(230, 200, 60);

void text(cv::Mat& img, const std::string& s, cv::Point p, const cv::Scalar& c, double scale = 0.55, int thick = 1) {
    cv::putText(img, s, p, cv::FONT_HERSHEY_SIMPLEX, scale, cv::Scalar(0, 0, 0), thick + 2, cv::LINE_AA);
    cv::putText(img, s, p, cv::FONT_HERSHEY_SIMPLEX, scale, c, thick, cv::LINE_AA);
}

void draw_roi(cv::Mat& img, const Roi& r, const cv::Scalar& c) {
    cv::RotatedRect rr(r.center, cv::Size2f(r.width, r.height), r.angle * 180.f / static_cast<float>(CV_PI));
    cv::Point2f p[4];
    rr.points(p);
    for (int i = 0; i < 4; ++i) cv::line(img, p[i], p[(i + 1) % 4], c, 1, cv::LINE_AA);
}

}  // namespace

void draw_overlay(cv::Mat& img, const FrameView& v) {
    char buf[256];

    if (v.det) {
        // Orange when the detector ran on this frame, gray when it is a held (older) result.
        const cv::Scalar c = v.det_fresh ? cv::Scalar(0, 140, 255) : kGray;
        cv::rectangle(img, v.det->box, c, 2, cv::LINE_AA);
        for (const auto& k : v.det->kps) cv::circle(img, k, 3, c, -1, cv::LINE_AA);
        std::snprintf(buf, sizeof(buf), "%s %.2f", v.det_name ? v.det_name : "det", v.det->score);
        text(img, buf, {static_cast<int>(v.det->box.x), static_cast<int>(v.det->box.y) - 6}, c, 0.55);
    }
    if (v.roi) draw_roi(img, *v.roi, kCyan);
    if (v.mesh) {
        for (size_t i = 0; i < std::min<size_t>(468, v.mesh->pts.size()); i += 2) cv::circle(img, v.mesh->pts[i], 1, kGreen, -1);
        for (size_t i = 468; i < v.mesh->pts.size(); ++i) cv::circle(img, v.mesh->pts[i], 2, kYellow, -1, cv::LINE_AA);  // v2 iris
    }
    if (v.gaze) {
        for (int e = 0; e < 2; ++e) {
            draw_roi(img, v.gaze->eye_roi[e], kYellow);
            for (int i = 0; i < 16; ++i)
                cv::line(img, v.gaze->lids[e][i], v.gaze->lids[e][(i + 1) % 16], kCyan, 1, cv::LINE_AA);
            const cv::Point2f c = v.gaze->eye_center[e];
            const float len = 80.f;
            const cv::Point2f d(-std::sin(v.gaze->yaw) * len, std::sin(v.gaze->pitch) * len);
            cv::arrowedLine(img, c, c + d, kRed, 2, cv::LINE_AA, 0, 0.25);
        }
    }

    // Head pose axes: X red, Y green, Z blue (OpenCV BGR).
    auto draw_axes = [&](const HeadPose& hp, int thick) {
        const cv::Scalar col[3] = {cv::Scalar(0, 0, 255), cv::Scalar(0, 220, 0), cv::Scalar(255, 80, 0)};
        for (int i = 0; i < 3; ++i) cv::arrowedLine(img, hp.origin, hp.axis_tips[i], col[i], thick, cv::LINE_AA, 0, 0.15);
    };
    if (v.facemap) {
        for (const auto& p : v.facemap->lm68) cv::circle(img, p, 2, cv::Scalar(255, 0, 255), -1, cv::LINE_AA);
        draw_axes(v.facemap->pose, 2);
    }
    if (v.pose_pnp) draw_axes(*v.pose_pnp, 3);
    if (v.fgaze) {
        // Thick orange arrow: final gaze (head pose + eyeLook). Length shrinks as gaze points at the camera.
        const cv::Point2f d = v.fgaze->dir2d * 220.f;
        cv::arrowedLine(img, v.fgaze->origin, v.fgaze->origin + d, cv::Scalar(0, 165, 255), 4, cv::LINE_AA, 0, 0.2);
    }
    if (v.iris) {
        for (int e = 0; e < 2; ++e) {
            const cv::Point2f d = v.iris->dir2d[e] * 120.f;
            cv::arrowedLine(img, v.iris->iris[e], v.iris->iris[e] + d, cv::Scalar(255, 255, 0), 2, cv::LINE_AA, 0, 0.2);
        }
    }

    // Left panel: DMS state.
    int y = 28;
    std::snprintf(buf, sizeof(buf), "t=%.1fs  %.1f fps", v.t, v.fps);
    text(img, buf, {12, y}, kWhite);
    y += 24;
    if (v.ear) {
        std::snprintf(buf, sizeof(buf), "EAR L %.3f  R %.3f", (*v.ear)[0], (*v.ear)[1]);
        text(img, buf, {12, y}, kWhite);
        y += 24;
    }
    if (v.eyes) {
        const auto s = v.eyes->state();
        const cv::Scalar c = s == EyeState::CLOSED ? kYellow : s == EyeState::OPEN ? kGreen : kGray;
        std::snprintf(buf, sizeof(buf), "eyes %s  closed %.1fs  PERCLOS %.0f%%", to_string(s), v.eyes->closed_duration(),
                      v.eyes->perclos() * 100);
        text(img, buf, {12, y}, c);
        y += 14;
        // Closure progress bar toward the alarm threshold.
        const double frac = std::min(1.0, v.eyes->closed_duration() / v.eyes->config().alarm_s);
        cv::rectangle(img, cv::Rect(12, y, 240, 10), kGray, 1);
        cv::rectangle(img, cv::Rect(12, y, static_cast<int>(240 * frac), 10), frac >= 1 ? kRed : kYellow, -1);
        y += 30;
    }
    if (v.blend) {
        // Image-left eye is the subject's right: show in image order to match "EAR L R".
        std::snprintf(buf, sizeof(buf), "blink L %.2f R %.2f  jaw %.2f", v.blend->v[Blendshapes::kEyeBlinkRight],
                      v.blend->v[Blendshapes::kEyeBlinkLeft], v.blend->v[Blendshapes::kJawOpen]);
        text(img, buf, {12, y}, kWhite, 0.5);
        y += 22;
    }
    if (v.pose_pnp) {
        std::snprintf(buf, sizeof(buf), "PnP   yaw %+5.1f pitch %+5.1f roll %+5.1f", v.pose_pnp->yaw, v.pose_pnp->pitch, v.pose_pnp->roll);
        text(img, buf, {12, y}, cv::Scalar(255, 255, 255), 0.55);
        y += 22;
    }
    if (v.facemap) {
        std::snprintf(buf, sizeof(buf), "3DMM  yaw %+5.1f pitch %+5.1f roll %+5.1f", v.facemap->pose.yaw, v.facemap->pose.pitch, v.facemap->pose.roll);
        text(img, buf, {12, y}, cv::Scalar(255, 0, 255), 0.55);
        y += 22;
    }
    if (v.fgaze) {
        static const char* eye_names[] = {"both eyes", "img-left eye", "img-right eye", "head only"};
        std::snprintf(buf, sizeof(buf), "GAZE yaw %+5.1f pitch %+5.1f  (eye %+4.0f/%+4.0f, %s)", v.fgaze->yaw, v.fgaze->pitch,
                      v.fgaze->eye_yaw, v.fgaze->eye_pitch, eye_names[v.fgaze->eye_used + 1]);
        text(img, buf, {12, y}, cv::Scalar(0, 165, 255), 0.6, 2);
        y += 24;
    }
    if (v.iris) {
        std::snprintf(buf, sizeof(buf), "iris gaze  yaw %+5.1f pitch %+5.1f (cam)", v.iris->yaw, v.iris->pitch);
        text(img, buf, {12, y}, cv::Scalar(255, 255, 0), 0.55);
        y += 22;
    }
    if (v.attrib) {
        std::snprintf(buf, sizeof(buf), "attrib open L %.2f R %.2f  glasses %.2f sun %.2f", v.attrib->left_eye_open,
                      v.attrib->right_eye_open, v.attrib->glasses, v.attrib->sunglasses);
        text(img, buf, {12, y}, kWhite, 0.5);
        y += 22;
    }
    if (v.gaze) {
        std::snprintf(buf, sizeof(buf), "eyegaze    yaw %+5.1f pitch %+5.1f (cam)", -v.gaze->yaw * 57.3f, -v.gaze->pitch * 57.3f);
        text(img, buf, {12, y}, kWhite, 0.5);
    }

    // Bottom panel: per-model device / rate / latency.
    if (v.stats) {
        int yy = img.rows - 12 - 22 * static_cast<int>(v.stats->size());
        text(img, "model           dev      target  real   ms", {12, yy}, kGray, 0.5);
        for (const auto& s : *v.stats) {
            yy += 22;
            std::snprintf(buf, sizeof(buf), "%-14s %-8s %4.0fHz %4.0fHz %6.1f", s.name.c_str(), s.device.c_str(),
                          s.target_hz, s.measured_hz(v.t), s.ema_ms);
            text(img, buf, {12, yy}, kWhite, 0.5);
        }
    }

    if (v.eyes && v.eyes->alarm()) {
        cv::rectangle(img, cv::Rect(0, 0, img.cols, img.rows), kRed, 16);
        const std::string msg = "DROWSINESS ALARM";
        int base = 0;
        const cv::Size sz = cv::getTextSize(msg, cv::FONT_HERSHEY_DUPLEX, 1.6, 3, &base);
        cv::putText(img, msg, {(img.cols - sz.width) / 2, 70}, cv::FONT_HERSHEY_DUPLEX, 1.6, kRed, 3, cv::LINE_AA);
    }
}

}  // namespace dms
