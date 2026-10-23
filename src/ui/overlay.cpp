#include "ui/overlay.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include <opencv2/imgproc.hpp>

namespace dms {

namespace {

// BGR
const cv::Scalar kGreen(80, 220, 80), kRed(60, 60, 235), kOrange(0, 140, 255), kYellow(40, 210, 240),
    kWhite(240, 240, 240), kGray(140, 140, 140), kDim(90, 90, 90), kCyan(230, 200, 60);
constexpr int kFont = cv::FONT_HERSHEY_SIMPLEX;

void text(cv::Mat& img, const std::string& s, cv::Point p, const cv::Scalar& c, double scale = 0.55, int thick = 1) {
    cv::putText(img, s, p, kFont, scale, c, thick, cv::LINE_AA);
}

// Text that sits on the video itself (no panel behind it): dark outline for contrast.
void text_on_video(cv::Mat& img, const std::string& s, cv::Point p, const cv::Scalar& c, double scale = 0.55) {
    cv::putText(img, s, p, kFont, scale, cv::Scalar(0, 0, 0), 3, cv::LINE_AA);
    cv::putText(img, s, p, kFont, scale, c, 1, cv::LINE_AA);
}

// Darken a rectangle so the panel text reads on any background.
void panel(cv::Mat& img, cv::Rect r) {
    r &= cv::Rect(0, 0, img.cols, img.rows);
    if (r.area() > 0) img(r).convertTo(img(r), -1, 0.35, 0);
}

void bar(cv::Mat& img, cv::Rect r, double frac, const cv::Scalar& c) {
    frac = std::clamp(frac, 0.0, 1.0);
    cv::rectangle(img, r, kDim, 1);
    if (frac > 0) cv::rectangle(img, cv::Rect(r.x, r.y, static_cast<int>(r.width * frac), r.height), c, -1);
}

void draw_roi(cv::Mat& img, const Roi& r, const cv::Scalar& c) {
    cv::RotatedRect rr(r.center, cv::Size2f(r.width, r.height), r.angle * 180.f / static_cast<float>(CV_PI));
    cv::Point2f p[4];
    rr.points(p);
    for (int i = 0; i < 4; ++i) cv::line(img, p[i], p[(i + 1) % 4], c, 1, cv::LINE_AA);
}

// ---- accessory icons (simple shapes, 60 x 34 px) --------------------------------------------

void icon_glasses(cv::Mat& img, cv::Point o, const cv::Scalar& c, bool dark) {
    const cv::Point l(o.x + 16, o.y + 18), r(o.x + 44, o.y + 18);
    for (cv::Point p : {l, r}) cv::circle(img, p, 11, c, dark ? -1 : 2, cv::LINE_AA);
    cv::line(img, {l.x + 11, l.y - 2}, {r.x - 11, r.y - 2}, c, 2, cv::LINE_AA);  // bridge
    cv::line(img, {l.x - 11, l.y - 3}, {o.x, o.y + 10}, c, 2, cv::LINE_AA);     // temples
    cv::line(img, {r.x + 11, r.y - 3}, {o.x + 60, o.y + 10}, c, 2, cv::LINE_AA);
}

void icon_mask(cv::Mat& img, cv::Point o, const cv::Scalar& c) {
    cv::rectangle(img, cv::Rect(o.x + 12, o.y + 6, 36, 24), c, 2, cv::LINE_AA);
    for (int y : {13, 19, 25}) cv::line(img, {o.x + 16, o.y + y}, {o.x + 44, o.y + y}, c, 1, cv::LINE_AA);
    cv::line(img, {o.x + 12, o.y + 9}, {o.x + 2, o.y + 4}, c, 2, cv::LINE_AA);  // ear loops
    cv::line(img, {o.x + 48, o.y + 9}, {o.x + 58, o.y + 4}, c, 2, cv::LINE_AA);
}

// What the eyes are doing, as the audience should read it.
struct EyeLabel {
    const char* text;
    cv::Scalar color;
};

EyeLabel eye_label(const DmsMonitor& m) {
    if (m.eye_note() == DmsMonitor::EyeNote::SUNGLASSES) return {"NOT VISIBLE (sunglasses)", kGray};
    if (m.eye_note() == DmsMonitor::EyeNote::HEAD_DOWN) return {"LOOKING DOWN", kYellow};
    switch (m.eyes().state()) {
        case EyeState::CLOSED: return {"CLOSED", kRed};
        case EyeState::OPEN:
            return m.baseline().ready() && m.distraction().zone() == Zone::DOWN ? EyeLabel{"LOOKING DOWN", kYellow}
                                                                                : EyeLabel{"OPEN", kGreen};
        case EyeState::UNKNOWN: break;
    }
    return {"UNKNOWN", kGray};
}

// ---- panels ---------------------------------------------------------------------------------

void state_panel(cv::Mat& img, const FrameView& v) {
    const DmsMonitor& m = *v.dms;
    const cv::Rect box(12, 12, 380, 196);
    panel(img, box);
    const int x0 = box.x + 12, x1 = box.x + 130;
    int y = box.y + 28;
    char buf[128];

    text(img, "DRIVER", {x0, y}, kGray);
    if (m.present()) {
        text(img, "PRESENT", {x1, y}, kGreen, 0.6, 2);
    } else {
        text(img, "NOT PRESENT", {x1, y}, kGray, 0.6, 2);
        bar(img, {x1 + 150, y - 11, 80, 10}, m.presence_progress(v.t), kGray);
        return;
    }
    y += 30;
    const EyeLabel e = eye_label(m);
    text(img, "EYES", {x0, y}, kGray);
    text(img, e.text, {x1, y}, e.color, 0.6, 2);
    y += 30;
    text(img, "GAZE", {x0, y}, kGray);
    if (!m.baseline().ready()) {
        text(img, "CALIBRATING - look ahead", {x1, y}, kCyan, 0.55);
        bar(img, {x1, y + 6, 230, 6}, m.baseline().progress(v.t), kCyan);
    } else if (m.eyes().state() == EyeState::CLOSED) {
        text(img, "HELD (eyes closed)", {x1, y}, kGray, 0.55);  // distraction timer paused
    } else {
        const Zone z = m.distraction().zone();
        text(img, z == Zone::ROAD ? "ON ROAD" : to_string(z), {x1, y}, z == Zone::ROAD ? kGreen : kYellow, 0.6, 2);
    }
    y += 32;

    // Time toward each alarm.
    const auto& eyes = m.eyes();
    const double drowsy = eyes.closed_duration(), drowsy_max = eyes.config().alarm_s;
    text(img, "drowsy", {x0, y}, kGray, 0.5);
    bar(img, {x1, y - 11, 160, 12}, drowsy / drowsy_max, eyes.alarm() ? kRed : kYellow);
    std::snprintf(buf, sizeof(buf), "%.1f / %.1fs", std::min(drowsy, drowsy_max), drowsy_max);
    text(img, buf, {x1 + 168, y}, kWhite, 0.45);
    y += 24;
    const auto& d = m.distraction();
    const double off = d.off_road_s(), off_max = d.config().alarm_s;
    text(img, "distraction", {x0, y}, kGray, 0.5);
    bar(img, {x1, y - 11, 160, 12}, off / off_max, d.alarm() ? kOrange : kYellow);
    std::snprintf(buf, sizeof(buf), "%.1f / %.1fs", std::min(off, off_max), off_max);
    text(img, buf, {x1 + 168, y}, kWhite, 0.45);
    y += 28;

    std::snprintf(buf, sizeof(buf), "PERCLOS %.0f%%   blink %.0f ms   microsleeps %ld", eyes.perclos() * 100,
                  eyes.mean_blink_s() * 1e3, eyes.microsleeps());
    text(img, buf, {x0, y}, kWhite, 0.45);
}

void accessory_icons(cv::Mat& img, const FrameView& v) {
    const auto& a = v.dms->accessories();
    const char* names[] = {"GLASSES", "SUNGLASSES", "MASK"};
    const int w = 84, x_start = img.cols - 12 - 3 * w;
    panel(img, {x_start, 12, 3 * w, 64});
    for (int i = 0; i < AccessoryMonitor::N; ++i) {
        const bool on = v.dms->present() && a.worn(static_cast<AccessoryMonitor::Item>(i));
        const cv::Scalar c = on ? kGreen : kDim;
        const cv::Point o(x_start + i * w + (w - 60) / 2, 16);
        if (i == AccessoryMonitor::MASK) icon_mask(img, o, c);
        else icon_glasses(img, o, c, i == AccessoryMonitor::SUNGLASSES);
        int base = 0;
        const cv::Size sz = cv::getTextSize(names[i], kFont, 0.38, 1, &base);
        text(img, names[i], {x_start + i * w + (w - sz.width) / 2, 68}, on ? kGreen : kGray, 0.38);
    }
}

void alert_banner(cv::Mat& img, const FrameView& v) {
    const Alert a = v.dms->alerts().shown();
    if (a == Alert::NONE) return;
    const bool drowsy = a == Alert::DROWSY;
    const cv::Scalar c = drowsy ? kRed : kOrange;
    const std::string msg = drowsy ? "DROWSINESS" : "DISTRACTION";
    const std::string sub = drowsy ? "eyes closed - take a break" : "eyes on the road";
    cv::rectangle(img, cv::Rect(0, 0, img.cols, img.rows), c, 14);
    int base = 0;
    const cv::Size sz = cv::getTextSize(msg, cv::FONT_HERSHEY_DUPLEX, 1.5, 3, &base);
    const cv::Rect band((img.cols - sz.width) / 2 - 30, 20, sz.width + 60, 92);
    cv::rectangle(img, band, c, -1);
    cv::putText(img, msg, {band.x + 30, band.y + 52}, cv::FONT_HERSHEY_DUPLEX, 1.5, kWhite, 3, cv::LINE_AA);
    const cv::Size ss = cv::getTextSize(sub, kFont, 0.6, 1, &base);
    text(img, sub, {band.x + (band.width - ss.width) / 2, band.y + 80}, kWhite, 0.6);
}

// Calibration prompt, top centre between the state panel and the icons: while the road baseline
// is being taken, then its values for a few seconds once it is.
void calibration_card(cv::Mat& img, const FrameView& v) {
    const DmsMonitor& m = *v.dms;
    const Baseline& b = m.baseline();
    constexpr double kShowDoneS = 3.0, kShowRestartS = 2.0;
    if (!m.present() || (b.ready() && v.t - b.ready_t() > kShowDoneS)) return;
    // Between the state panel (ends at x 392) and the accessory icons (start 264 px from the right).
    const int x0 = 404, x1 = img.cols - 276;
    const cv::Rect box(x0, 12, x1 - x0, 112);
    panel(img, box);
    char buf[160];
    auto centered = [&](const std::string& s, int y, const cv::Scalar& c, double scale, int font = kFont, int thick = 1) {
        int base = 0;
        const cv::Size sz = cv::getTextSize(s, font, scale, thick, &base);
        cv::putText(img, s, {box.x + (box.width - sz.width) / 2, y}, font, scale, c, thick, cv::LINE_AA);
    };
    if (b.ready()) {
        auto deg = [](float a) { return std::round(a) + 0.f; };  // -0.3 -> 0, not "-0"
        centered("CALIBRATED", box.y + 38, kGreen, 1.0, cv::FONT_HERSHEY_DUPLEX, 2);
        std::snprintf(buf, sizeof(buf), "straight ahead = head yaw %+.0f pitch %+.0f, gaze yaw %+.0f pitch %+.0f deg",
                      deg(b.head().yaw), deg(b.head().pitch), deg(b.gaze().yaw), deg(b.gaze().pitch));
        centered(buf, box.y + 70, kWhite, 0.5);
        centered("press c to calibrate again", box.y + 96, kGray, 0.45);
        return;
    }
    centered("LOOK STRAIGHT AHEAD", box.y + 38, kCyan, 1.0, cv::FONT_HERSHEY_DUPLEX, 2);
    std::snprintf(buf, sizeof(buf), "hold still for %.0f s to set your road direction", b.config().calib_s);
    centered(buf, box.y + 64, kWhite, 0.5);
    bar(img, {box.x + 60, box.y + 76, box.width - 120, 10}, b.progress(v.t), kCyan);
    if (b.last_restart() != Baseline::Restart::NONE && v.t - b.last_restart_t() <= kShowRestartS)
        centered(b.last_restart() == Baseline::Restart::MOVED ? "head moved - starting over" : "face lost - starting over",
                 box.y + 104, kYellow, 0.5);
}

void perf_panel(cv::Mat& img, const FrameView& v) {
    const int rows = static_cast<int>(v.stats->size());
    const cv::Rect box(12, img.rows - 12 - 22 * (rows + 2) - 10, 520, 22 * (rows + 2) + 10);
    panel(img, box);
    char buf[160];
    int y = box.y + 22;
    text(img, "model         device   Hz real/target   p50    p99 ms  skip", {box.x + 10, y}, kGray, 0.45);
    for (const auto& s : *v.stats) {
        y += 22;
        if (!s.runs) {
            std::snprintf(buf, sizeof(buf), "%-13s %-8s off", s.name.c_str(), s.device.c_str());
            text(img, buf, {box.x + 10, y}, kDim, 0.45);
            continue;
        }
        std::snprintf(buf, sizeof(buf), "%-13s %-8s %4.0f / %-4.0f  %6.1f %6.1f %5ld", s.name.c_str(), s.device.c_str(),
                      s.measured_hz(v.t), s.target_hz, s.percentile_ms(50), s.percentile_ms(99), s.skipped);
        text(img, buf, {box.x + 10, y}, kWhite, 0.45);
    }
    y += 26;
    std::snprintf(buf, sizeof(buf), "display %.1f fps  frame->landmarks %.1f ms  drop %ld  miss %ld", v.display_fps,
                  v.e2e_ms, v.dropped, v.face_missed);
    text(img, buf, {box.x + 10, y}, kCyan, 0.45);
}

void debug_numbers(cv::Mat& img, const FrameView& v) {
    char buf[200];
    int y = 110;
    const int x = img.cols - 420;
    auto line = [&](const std::string& s, const cv::Scalar& c) {
        text_on_video(img, s, {x, y}, c, 0.45);
        y += 20;
    };
    if (v.ear) {
        std::snprintf(buf, sizeof(buf), "EAR L %.3f  R %.3f", (*v.ear)[0], (*v.ear)[1]);
        line(buf, kWhite);
    }
    if (v.pose) {
        std::snprintf(buf, sizeof(buf), "head  yaw %+5.1f pitch %+5.1f roll %+5.1f", v.pose->yaw, v.pose->pitch, v.pose->roll);
        line(buf, kWhite);
    }
    if (v.gaze) {
        static const char* eye_names[] = {"both eyes", "img-left eye", "img-right eye", "head only"};
        std::snprintf(buf, sizeof(buf), "gaze  yaw %+5.1f pitch %+5.1f (%s)", v.gaze->yaw, v.gaze->pitch,
                      eye_names[v.gaze->eye_used + 1]);
        line(buf, kOrange);
    }
    if (v.adas) {
        std::snprintf(buf, sizeof(buf), "  adas        yaw %+5.1f pitch %+5.1f", v.adas->yaw, v.adas->pitch);
        line(buf, cv::Scalar(255, 90, 0));
    }
    if (v.bs_gaze) {
        std::snprintf(buf, sizeof(buf), "  blendshape  yaw %+5.1f pitch %+5.1f", v.bs_gaze->yaw, v.bs_gaze->pitch);
        line(buf, cv::Scalar(220, 60, 220));
    }
    if (v.dms && v.dms->gaze_rel()) {
        std::snprintf(buf, sizeof(buf), "gaze vs baseline  %+5.1f %+5.1f", v.dms->gaze_rel()->yaw, v.dms->gaze_rel()->pitch);
        line(buf, kOrange);
    }
    if (v.blend) {
        std::snprintf(buf, sizeof(buf), "blink L %.2f R %.2f  jaw %.2f", v.blend->v[Blendshapes::kEyeBlinkRight],
                      v.blend->v[Blendshapes::kEyeBlinkLeft], v.blend->v[Blendshapes::kJawOpen]);
        line(buf, kWhite);
    }
    if (v.attrib) {
        std::snprintf(buf, sizeof(buf), "attrib glasses %.2f sun %.2f mask %.2f", v.attrib->glasses, v.attrib->sunglasses,
                      v.attrib->mask);
        line(buf, kWhite);
    }
    std::snprintf(buf, sizeof(buf), "t=%.2fs", v.t);
    line(buf, kGray);
}

}  // namespace

void draw_overlay(cv::Mat& img, const FrameView& v) {
    char buf[64];
    // Face box: orange when the detector ran on this frame, gray when it is a held result.
    if (v.det) {
        const cv::Scalar c = v.det_fresh ? kOrange : kGray;
        cv::rectangle(img, v.det->box, c, v.debug ? 2 : 1, cv::LINE_AA);
        if (v.debug) {
            for (const auto& k : v.det->kps) cv::circle(img, k, 3, c, -1, cv::LINE_AA);
            std::snprintf(buf, sizeof(buf), "face %.2f", v.det->score);
            text_on_video(img, buf, {static_cast<int>(v.det->box.x), static_cast<int>(v.det->box.y) - 6}, c);
        }
    }
    if (v.debug) {
        if (v.roi) draw_roi(img, *v.roi, kCyan);
        if (v.mesh) {
            // Single pixels: 234 anti-aliased circles cost ~2 ms per frame on the A78.
            const cv::Rect bounds(0, 0, img.cols, img.rows);
            for (size_t i = 0; i < std::min<size_t>(468, v.mesh->pts.size()); i += 2) {
                const cv::Point p(v.mesh->pts[i]);
                if (bounds.contains(p)) img.at<cv::Vec3b>(p) = cv::Vec3b(80, 220, 80);
            }
            for (size_t i = 468; i < v.mesh->pts.size(); ++i) cv::circle(img, v.mesh->pts[i], 2, kYellow, -1);  // iris
        }
        if (v.pose) {  // X red, Y green, Z blue
            const cv::Scalar col[3] = {cv::Scalar(0, 0, 255), cv::Scalar(0, 220, 0), cv::Scalar(255, 80, 0)};
            for (int i = 0; i < 3; ++i)
                cv::arrowedLine(img, v.pose->origin, v.pose->axis_tips[i], col[i], 2, cv::LINE_AA, 0, 0.15);
        }
    }
    // Gaze arrow (main hides it with the eyes closed). Shorter as the gaze points at the camera;
    // a carried-over one fades toward gray and thins as it ages.
    if (v.gaze) {
        const cv::Point2f d = v.gaze->dir2d * 200.f;
        const double s = std::clamp(static_cast<double>(v.gaze_strength), 0.0, 1.0);
        const cv::Scalar c = kOrange * s + kGray * (1 - s);
        cv::arrowedLine(img, v.gaze->origin, v.gaze->origin + d, c, s >= 1 ? 4 : 2, cv::LINE_AA, 0, 0.2);
    }
    // Both estimates, for comparing them (the orange arrow above is whichever one is judged).
    if (v.debug && (!v.dms || v.dms->show_gaze())) {
        if (v.adas)
            cv::arrowedLine(img, v.adas->origin, v.adas->origin + v.adas->dir2d * 200.f, cv::Scalar(255, 90, 0), 2,
                            cv::LINE_AA, 0, 0.2);
        if (v.bs_gaze)
            cv::arrowedLine(img, v.bs_gaze->origin, v.bs_gaze->origin + v.bs_gaze->dir2d * 200.f, cv::Scalar(220, 60, 220), 2,
                            cv::LINE_AA, 0, 0.2);
    }

    if (v.dms) {
        state_panel(img, v);
        accessory_icons(img, v);
    }
    if (v.perf && v.stats) perf_panel(img, v);
    if (v.debug) debug_numbers(img, v);
    if (v.dms) calibration_card(img, v);
    if (v.dms) alert_banner(img, v);
}

}  // namespace dms
