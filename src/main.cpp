// DMS pipeline, step 1: capture thread + one processing thread with per-model rate gating
// and sample-and-hold.
//
//   frame -> [BlazeFace, det_hz]        -> ROI (only when not tracking, or to re-check)
//         -> [landmark v2, every frame] -> ROI for next frame (tracking), EAR -> eye state machine
//         -> [blendshapes, bs_hz]       -> eyeLook -> gaze (with PnP head pose)
//         -> [face_attrib, attr_hz]     -> glasses / sunglasses / mask
//
// Each model keeps its latest result; the overlay and state machine read whatever is newest.

#include <chrono>
#include <cstdio>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include "dms/eye_state.h"
#include "io/capture.h"
#include "io/frame_source.h"
#include "models/face_models.h"
#include "models/head_pose.h"
#include "ui/overlay.h"

using namespace dms;

namespace {

struct Args {
    std::string source = "cam";
    std::string models = "models";  // filled by scripts/fetch_models.sh
    std::string det_model = "face_detector.tflite";
    std::string lm_model = "face_landmarks_detector.tflite";
    std::string bs_model = "face_blendshapes.tflite";
    std::string attr_model = "face_attrib_net_w8a8.tflite";
    std::string det_dev = "gpu", lm_dev = "gpu", bs_dev = "cpu", attr_dev = "htp";
    double det_hz = 5, bs_hz = 30, attr_hz = 10;
    int width = 1280, height = 720, fps = 0;  // 0 = source default (camera picks, files use their own)
    bool display = false, realtime = false, verbose = false;
    std::string out, csv;
    long max_frames = -1;
    double alarm_s = 10.0;
};

void usage() {
    std::puts(
        "usage: dms [options]\n"
        "  --source S        cam[:N] (MIPI) | usb[:/dev/videoN] (UVC) | gst:<pipeline> | video file | image (default cam)\n"
        "  --models DIR      model root (default models, see scripts/fetch_models.sh)\n"
        "  --det-model P     path under --models, also --lm-model --bs-model --attr-model\n"
        "  --det-dev D       cpu|gpu|qnn_gpu|htp, also --lm-dev --bs-dev --attr-dev\n"
        "                    (defaults: det gpu, lm gpu, bs cpu, attr htp)\n"
        "  --det-hz F        face detector rate (default 5), --bs-hz (30), --attr-hz (10); 0 disables bs/attr\n"
        "  --size WxH        camera size (default 1280x720), --fps N (default: camera picks, 14 on IMX708)\n"
        "  --display         show window (Wayland)\n"
        "  --out FILE.avi    write overlay video\n"
        "  --csv FILE.csv    per-frame log (EAR, eye state, head pose, gaze, attrib)\n"
        "  --realtime        pace file input at its native fps and drop frames like a camera\n"
        "  --max-frames N    stop after N frames\n"
        "  --alarm-s S       eyes-closed seconds before alarm (default 10)\n"
        "  --verbose         print model tensor info");
}

Args parse(int argc, char** argv) {
    Args a;
    auto need = [&](int& i) -> std::string {
        if (i + 1 >= argc) throw std::invalid_argument(std::string("missing value for ") + argv[i]);
        return argv[++i];
    };
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        if (k == "--source") a.source = need(i);
        else if (k == "--models") a.models = need(i);
        else if (k == "--det-model") a.det_model = need(i);
        else if (k == "--lm-model") a.lm_model = need(i);
        else if (k == "--bs-model") a.bs_model = need(i);
        else if (k == "--attr-model") a.attr_model = need(i);
        else if (k == "--det-dev") a.det_dev = need(i);
        else if (k == "--lm-dev") a.lm_dev = need(i);
        else if (k == "--bs-dev") a.bs_dev = need(i);
        else if (k == "--attr-dev") a.attr_dev = need(i);
        else if (k == "--det-hz") a.det_hz = std::stod(need(i));
        else if (k == "--bs-hz") a.bs_hz = std::stod(need(i));
        else if (k == "--attr-hz") a.attr_hz = std::stod(need(i));
        else if (k == "--size") {
            const std::string s = need(i);
            if (std::sscanf(s.c_str(), "%dx%d", &a.width, &a.height) != 2) throw std::invalid_argument("bad --size " + s);
        } else if (k == "--fps") a.fps = std::stoi(need(i));
        else if (k == "--display") a.display = true;
        else if (k == "--out") a.out = need(i);
        else if (k == "--csv") a.csv = need(i);
        else if (k == "--realtime") a.realtime = true;
        else if (k == "--max-frames") a.max_frames = std::stol(need(i));
        else if (k == "--alarm-s") a.alarm_s = std::stod(need(i));
        else if (k == "--verbose") a.verbose = true;
        else if (k == "-h" || k == "--help") { usage(); std::exit(0); }
        else throw std::invalid_argument("unknown option " + k);
    }
    return a;
}

// Rate gate: due when at least one period has passed on the source clock.
bool due(const ModelStat& s, double t) {
    if (s.target_hz <= 0) return false;
    return s.last_run_t < 0 || t - s.last_run_t >= 1.0 / s.target_hz - 1e-3;
}

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

}  // namespace

int main(int argc, char** argv) try {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);  // stdout is usually a pipe (ssh, tee); keep log lines in order
    const Args a = parse(argc, argv);
    auto path = [&](const std::string& p) { return p.empty() || p[0] == '/' ? p : a.models + "/" + p; };

    std::printf("loading models...\n");
    const double t_load = now_s();
    BlazeFaceDetector det(path(a.det_model), device_from_string(a.det_dev));
    FaceLandmarker lm(path(a.lm_model), device_from_string(a.lm_dev));
    std::unique_ptr<FaceBlendshapes> bs;
    std::unique_ptr<FaceAttribNet> attr;
    if (a.bs_hz > 0) bs = std::make_unique<FaceBlendshapes>(path(a.bs_model), device_from_string(a.bs_dev));
    if (a.attr_hz > 0) attr = std::make_unique<FaceAttribNet>(path(a.attr_model), device_from_string(a.attr_dev));
    PnPHeadPose pnp;
    std::printf("models loaded in %.1fs\n", now_s() - t_load);
    if (a.verbose) std::printf("%s", det.model().describe().c_str());

    CaptureThread cap(FrameSource::open(a.source, a.width, a.height, a.fps), a.realtime);
    const FrameSource* src = &cap.source();
    std::printf("source: %s (%d fps)\n", src->description().c_str(), src->fps());

    // Stats slots; landmark has no rate of its own here (runs on every frame while tracking).
    std::vector<ModelStat> stats(4);
    enum { DET, LM, BS, ATTR };
    stats[DET] = {"blazeface", to_string(device_from_string(a.det_dev)), a.det_hz};
    stats[LM] = {"landmark", to_string(device_from_string(a.lm_dev)), static_cast<double>(src->fps())};
    stats[BS] = {"blendshape", to_string(device_from_string(a.bs_dev)), a.bs_hz};
    stats[ATTR] = {"face_attrib", to_string(device_from_string(a.attr_dev)), a.attr_hz};

    EyeStateConfig ecfg;
    ecfg.alarm_s = a.alarm_s;
    EyeStateMachine eyes(ecfg);

    cv::VideoWriter writer;
    FILE* csv = nullptr;
    if (!a.csv.empty()) {
        csv = std::fopen(a.csv.c_str(), "w");
        if (!csv) throw std::runtime_error("cannot write " + a.csv);
        std::fprintf(csv, "t,face,ear_l,ear_r,ear,state,closed_s,alarm,perclos,det_ran,det_n,det_score,"
                          "bs_blink_l,bs_blink_r,bs_jaw,bs_look_down_l,bs_look_down_r,bs_look_up_l,bs_look_up_r,"
                          "bs_look_in_l,bs_look_in_r,bs_look_out_l,bs_look_out_r,head_yaw,head_pitch,head_roll,"
                          "gaze_yaw,gaze_pitch,gaze_eye,glasses,sunglasses,mask\n");
    }
    if (a.display) cv::namedWindow("dms", cv::WINDOW_AUTOSIZE);

    std::optional<FaceDet> last_det;
    bool det_ran = false;
    int det_n = 0;
    std::optional<Roi> roi;  // ROI for the next landmark run; set while tracking
    std::optional<FaceMesh> mesh;
    double mesh_t = -1;
    std::optional<Blendshapes> blend;
    std::optional<FaceAttrib> attrib;
    std::optional<HeadPose> pose;
    std::optional<FusedGaze> gaze;
    constexpr double kLmScoreMin = 0.5;
    constexpr double kMeshStaleS = 0.3;

    Frame frame;
    double t = 0, fps = 0, last_log = -1;
    long frames = 0;
    const double wall0 = now_s();
    double prev_wall = wall0;

    while (cap.next(frame)) {
        if (a.max_frames >= 0 && frames >= a.max_frames) break;
        t = frame.t;
        const cv::Mat& rgb = frame.rgb;
        cv::Mat& bgr = frame.bgr;
        det_ran = false;

        // Face detector: re-acquire immediately when tracking is lost, otherwise at det_hz.
        if (!roi || due(stats[DET], t)) {
            auto dets = det.run(rgb);
            det_ran = true;
            det_n = static_cast<int>(dets.size());
            stats[DET].record(t, det.last_ms());
            if (!dets.empty()) {
                last_det = dets[0];
                if (!roi) roi = FaceLandmarker::roi_from_detection(*last_det);
            } else {
                last_det.reset();
            }
        }

        // Landmarks on every frame we have a ROI; the mesh gives the next frame's ROI.
        if (roi) {
            FaceMesh m = lm.run(rgb, *roi);
            stats[LM].record(t, lm.last_ms());
            if (m.score >= kLmScoreMin) {
                mesh = std::move(m);
                mesh_t = t;
                roi = FaceLandmarker::roi_from_mesh(*mesh);
            } else {
                roi.reset();
            }
        }
        const bool mesh_fresh = mesh && t - mesh_t <= kMeshStaleS;
        if (!mesh_fresh) mesh.reset();

        if (bs && mesh && due(stats[BS], t)) {
            blend = bs->run(*mesh);
            stats[BS].record(t, bs->last_ms());
        }
        if (attr && mesh && due(stats[ATTR], t)) {
            const Roi face = square_roi_from_points(mesh->pts, mesh->pts[33], mesh->pts[263], 1.1f);
            attrib = attr->run(rgb, face);
            stats[ATTR].record(t, attr->last_ms());
        }
        pose.reset();
        gaze.reset();
        if (mesh) {
            HeadPose hp = pnp.estimate(*mesh, rgb.size());
            if (hp.valid) pose = hp;
        }
        if (pose && blend && mesh) {
            FusedGaze fg = fuse_gaze(*pose, *blend, *mesh);
            if (fg.valid) gaze = fg;
        }
        if (!mesh) { attrib.reset(); blend.reset(); }

        std::optional<std::array<float, 2>> ear;
        if (mesh) ear = eye_aspect_ratio(*mesh);
        eyes.update(t, ear ? std::optional<float>(((*ear)[0] + (*ear)[1]) / 2) : std::nullopt);

        if (csv) {
            std::fprintf(csv, "%.4f,%d,", t, mesh ? 1 : 0);
            if (ear) std::fprintf(csv, "%.4f,%.4f,%.4f,", (*ear)[0], (*ear)[1], ((*ear)[0] + (*ear)[1]) / 2);
            else std::fprintf(csv, ",,,");
            std::fprintf(csv, "%s,%.3f,%d,%.4f,", to_string(eyes.state()), eyes.closed_duration(), eyes.alarm(), eyes.perclos());
            if (det_ran) std::fprintf(csv, "1,%d,%.3f,", det_n, last_det ? last_det->score : 0.f);
            else std::fprintf(csv, "0,,,");
            // blendshapes 9, 10 eyeBlink L/R, 25 jawOpen; 11..18 eyeLookDown/In/Out/Up L/R (L = subject's left)
            if (blend) {
                const auto& v = blend->v;
                std::fprintf(csv, "%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,", v[Blendshapes::kEyeBlinkLeft],
                             v[Blendshapes::kEyeBlinkRight], v[Blendshapes::kJawOpen], v[11], v[12], v[17], v[18], v[13], v[14],
                             v[15], v[16]);
            } else {
                std::fprintf(csv, ",,,,,,,,,,,");
            }
            if (pose) std::fprintf(csv, "%.2f,%.2f,%.2f,", pose->yaw, pose->pitch, pose->roll);
            else std::fprintf(csv, ",,,");
            if (gaze) std::fprintf(csv, "%.2f,%.2f,%d,", gaze->yaw, gaze->pitch, gaze->eye_used);
            else std::fprintf(csv, ",,,");
            if (attrib) std::fprintf(csv, "%.3f,%.3f,%.3f\n", attrib->glasses, attrib->sunglasses, attrib->mask);
            else std::fprintf(csv, ",,\n");
        }

        const double wall = now_s();
        const double dt = wall - prev_wall;
        prev_wall = wall;
        if (dt > 0) fps = fps == 0 ? 1 / dt : 0.9 * fps + 0.1 / dt;

        if (a.display || !a.out.empty()) {
            FrameView v;
            v.t = t;
            v.fps = fps;
            v.det = last_det;
            v.det_fresh = det_ran;
            v.roi = roi;
            v.mesh = mesh;
            v.ear = ear;
            v.attrib = attrib;
            v.blend = blend;
            v.pose = pose;
            v.gaze = gaze;
            v.eyes = &eyes;
            v.stats = &stats;
            draw_overlay(bgr, v);
            if (!a.out.empty()) {
                if (!writer.isOpened())
                    writer.open(a.out, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'), src->fps(), bgr.size());
                writer.write(bgr);
            }
            if (a.display) {
                cv::imshow("dms", bgr);
                if ((cv::waitKey(1) & 0xff) == 27) break;
            }
        }

        if (t - last_log >= 2.0) {
            last_log = t;
            std::printf("t=%6.1f fps=%5.1f drop=%ld eyes=%-7s closed=%4.1fs alarm=%d ear=%s |", t, fps, cap.dropped(),
                        to_string(eyes.state()), eyes.closed_duration(), eyes.alarm(), ear ? std::to_string(((*ear)[0] + (*ear)[1]) / 2).substr(0, 5).c_str() : "-");
            for (const auto& s : stats)
                if (s.runs) std::printf(" %s:%s %.1fms %.0fHz", s.name.c_str(), s.device.c_str(), s.ema_ms, s.measured_hz(t));
            std::printf("\n");
            std::fflush(stdout);
        }

        ++frames;
    }

    cap.stop();
    if (csv) std::fclose(csv);
    const double wall = now_s() - wall0;
    std::printf("done: %ld frames processed in %.1fs (%.1f fps), captured %ld (%.1f fps), dropped %ld\n", frames, wall,
                frames / wall, cap.captured(), cap.captured() / wall, cap.dropped());
    for (const auto& s : stats)
        if (s.runs) std::printf("  %-12s %-8s runs=%-5ld ema=%.2fms\n", s.name.c_str(), s.device.c_str(), s.runs, s.ema_ms);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
