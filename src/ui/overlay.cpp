#include "ui/overlay.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include <opencv2/imgproc.hpp>

namespace dms {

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
        std::snprintf(buf, sizeof(buf), "%s %.2f", "face", v.det->score);
        text(img, buf, {static_cast<int>(v.det->box.x), static_cast<int>(v.det->box.y) - 6}, c, 0.55);
    }
    if (v.roi) draw_roi(img, *v.roi, kCyan);
    if (v.mesh) {
        for (size_t i = 0; i < std::min<size_t>(468, v.mesh->pts.size()); i += 2) cv::circle(img, v.mesh->pts[i], 1, kGreen, -1);
        for (size_t i = 468; i < v.mesh->pts.size(); ++i) cv::circle(img, v.mesh->pts[i], 2, kYellow, -1, cv::LINE_AA);  // iris
    }
    // Head pose axes: X red, Y green, Z blue (OpenCV BGR).
    auto draw_axes = [&](const HeadPose& hp, int thick) {
        const cv::Scalar col[3] = {cv::Scalar(0, 0, 255), cv::Scalar(0, 220, 0), cv::Scalar(255, 80, 0)};
        for (int i = 0; i < 3; ++i) cv::arrowedLine(img, hp.origin, hp.axis_tips[i], col[i], thick, cv::LINE_AA, 0, 0.15);
    };
    if (v.pose) draw_axes(*v.pose, 3);
    if (v.gaze && (!v.dms || v.dms->show_gaze())) {
        // Thick orange arrow: final gaze (head pose + eyeLook). Length shrinks as gaze points at the camera.
        const cv::Point2f d = v.gaze->dir2d * 220.f;
        cv::arrowedLine(img, v.gaze->origin, v.gaze->origin + d, cv::Scalar(0, 165, 255), 4, cv::LINE_AA, 0, 0.2);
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
    auto bar = [&](double frac, const cv::Scalar& c) {
        frac = std::clamp(frac, 0.0, 1.0);
        cv::rectangle(img, cv::Rect(12, y, 240, 10), kGray, 1);
        cv::rectangle(img, cv::Rect(12, y, static_cast<int>(240 * frac), 10), c, -1);
        y += 26;
    };
    if (v.dms) {
        const DmsMonitor& m = *v.dms;
        if (!m.present()) {
            std::snprintf(buf, sizeof(buf), "NO DRIVER");
            text(img, buf, {12, y}, kGray, 0.6, 2);
            y += 14;
            bar(m.presence_progress(v.t), kGray);
        } else {
            text(img, "DRIVER PRESENT", {12, y}, kGreen, 0.6, 2);
            y += 24;
            const auto& e = m.eyes();
            const auto s = e.state();
            const cv::Scalar c = s == EyeState::CLOSED ? kYellow : s == EyeState::OPEN ? kGreen : kGray;
            if (m.eye_note() != DmsMonitor::EyeNote::NONE)
                std::snprintf(buf, sizeof(buf), "eyes not judged (%s)", to_string(m.eye_note()));
            else
                std::snprintf(buf, sizeof(buf), "eyes %s  closed %.1fs  PERCLOS %.0f%%", to_string(s), e.closed_duration(),
                              e.perclos() * 100);
            text(img, buf, {12, y}, c);
            y += 14;
            bar(e.closed_duration() / e.config().alarm_s, e.alarm() ? kRed : kYellow);
            std::snprintf(buf, sizeof(buf), "blinks %ld (mean %.0f ms)  microsleeps %ld", e.blinks(), e.mean_blink_s() * 1e3,
                          e.microsleeps());
            text(img, buf, {12, y}, kWhite, 0.5);
            y += 24;
            if (!m.baseline().ready()) {
                text(img, "calibrating: look at the road", {12, y}, kCyan);
                y += 14;
                bar(m.baseline().progress(v.t), kCyan);
            } else {
                const auto& d = m.distraction();
                const Zone z = d.zone();
                std::snprintf(buf, sizeof(buf), "gaze %s  off-road %.1fs", to_string(z), d.off_road_s());
                text(img, buf, {12, y}, z == Zone::ROAD ? kGreen : kYellow);
                y += 14;
                bar(d.off_road_s() / d.config().alarm_s, d.alarm() ? kRed : kYellow);
            }
            // Accessory badges: gray = not detected, green = worn (held >= 1 s).
            const char* names[] = {"GLASSES", "SUNGLASSES", "MASK"};
            int x = 12;
            for (int i = 0; i < AccessoryMonitor::N; ++i) {
                const bool on = m.accessories().worn(static_cast<AccessoryMonitor::Item>(i));
                int base = 0;
                const cv::Size sz = cv::getTextSize(names[i], cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &base);
                const cv::Rect r(x, y - 2, sz.width + 12, sz.height + 10);
                cv::rectangle(img, r, on ? kGreen : kGray, on ? -1 : 1);
                cv::putText(img, names[i], {x + 6, y + sz.height + 2}, cv::FONT_HERSHEY_SIMPLEX, 0.5,
                            on ? cv::Scalar(0, 0, 0) : kGray, 1, cv::LINE_AA);
                x += r.width + 8;
            }
            y += 34;
        }
    }
    if (v.blend) {
        // Image-left eye is the subject's right: show in image order to match "EAR L R".
        std::snprintf(buf, sizeof(buf), "blink L %.2f R %.2f  jaw %.2f", v.blend->v[Blendshapes::kEyeBlinkRight],
                      v.blend->v[Blendshapes::kEyeBlinkLeft], v.blend->v[Blendshapes::kJawOpen]);
        text(img, buf, {12, y}, kWhite, 0.5);
        y += 22;
    }
    if (v.pose) {
        std::snprintf(buf, sizeof(buf), "head  yaw %+5.1f pitch %+5.1f roll %+5.1f", v.pose->yaw, v.pose->pitch, v.pose->roll);
        text(img, buf, {12, y}, cv::Scalar(255, 255, 255), 0.55);
        y += 22;
    }
    if (v.gaze) {
        static const char* eye_names[] = {"both eyes", "img-left eye", "img-right eye", "head only"};
        std::snprintf(buf, sizeof(buf), "GAZE yaw %+5.1f pitch %+5.1f  (eye %+4.0f/%+4.0f, %s)", v.gaze->yaw, v.gaze->pitch,
                      v.gaze->eye_yaw, v.gaze->eye_pitch, eye_names[v.gaze->eye_used + 1]);
        text(img, buf, {12, y}, cv::Scalar(0, 165, 255), 0.6, 2);
        y += 24;
    }
    if (v.attrib) {
        std::snprintf(buf, sizeof(buf), "glasses %.2f  sunglasses %.2f  mask %.2f", v.attrib->glasses, v.attrib->sunglasses,
                      v.attrib->mask);
        text(img, buf, {12, y}, kWhite, 0.5);
    }

    // Bottom panel: per-model device / rate / latency.
    if (v.stats) {
        int yy = img.rows - 12 - 22 * static_cast<int>(v.stats->size());
        text(img, "model           dev      target  real   ms  skip", {12, yy}, kGray, 0.5);
        for (const auto& s : *v.stats) {
            yy += 22;
            std::snprintf(buf, sizeof(buf), "%-14s %-8s %4.0fHz %4.0fHz %6.1f %5ld", s.name.c_str(), s.device.c_str(),
                          s.target_hz, s.measured_hz(v.t), s.ema_ms, s.skipped);
            text(img, buf, {12, yy}, kWhite, 0.5);
        }
    }

    if (v.dms && v.dms->alerts().shown() != Alert::NONE) {
        const bool drowsy = v.dms->alerts().shown() == Alert::DROWSY;
        const cv::Scalar c = drowsy ? kRed : cv::Scalar(0, 140, 255);
        cv::rectangle(img, cv::Rect(0, 0, img.cols, img.rows), c, 16);
        const std::string msg = drowsy ? "DROWSINESS ALARM" : "EYES ON THE ROAD";
        int base = 0;
        const cv::Size sz = cv::getTextSize(msg, cv::FONT_HERSHEY_DUPLEX, 1.6, 3, &base);
        cv::putText(img, msg, {(img.cols - sz.width) / 2, 70}, cv::FONT_HERSHEY_DUPLEX, 1.6, c, 3, cv::LINE_AA);
    }
}

}  // namespace dms
