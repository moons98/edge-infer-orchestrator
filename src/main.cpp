// DMS pipeline, step 1: single thread, per-model rate gating with sample-and-hold.
//
//   frame -> [face det, det_hz]  -> ROI (only when not tracking, or to re-check)
//         -> [landmark, every frame] -> ROI for next frame (tracking), EAR -> eye state machine
//         -> [face attrib, attr_hz]
//         -> [eye gaze, gaze_hz]
//
// Each model keeps its latest result; the overlay and state machine read whatever is newest.

#include <chrono>
#include <cstdio>
#include <cstring>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include "dms/eye_state.h"
#include "io/frame_source.h"
#include "models/face_models.h"
#include "models/head_pose.h"
#include "ui/overlay.h"

using namespace dms;

namespace {

struct Args {
    std::string source = "cam";
    std::string models = "bringup/models";
    std::string det_type = "yolo";  // yolo | blaze
    std::string det_model;          // empty: default for det_type
    std::string lm_model = "mediapipe_face_w8a8/mediapipe_face-tflite-w8a8/face_landmark_detector.tflite";
    std::string attr_model = "face_attrib_net_w8a8/face_attrib_net-tflite-w8a8/face_attrib_net.tflite";
    std::string gaze_model = "eyegaze_float/eyegaze-tflite-float/eyegaze.tflite";
    std::string bs_model = "mediapipe_face_landmarker_v2/face_blendshapes.tflite";
    std::string det_dev = "qnn_gpu", lm_dev = "htp", attr_dev = "htp", gaze_dev = "gpu", bs_dev = "cpu";
    double det_hz = 5, attr_hz = 10, gaze_hz = 10, bs_hz = 0;
    std::string pose = "none", pose_draw = "pnp";  // none|pnp|3dmm|both ; pnp|3dmm|both
    std::string fm_model = "facemap_3dmm_w8a8/facemap_3dmm-tflite-w8a8/facemap_3dmm.tflite";
    std::string fm_basis = "facemap_3dmm_w8a8", fm_dev = "htp";
    int width = 1280, height = 720, fps = 0;  // 0 = source default (camera picks, files use their own)
    bool display = false, realtime = false, verbose = false, draw_iris = false;
    std::string out, csv;
    long max_frames = -1;
    double alarm_s = 10.0;
};

void usage() {
    std::puts(
        "usage: dms [options]\n"
        "  --source S        cam[:N] (MIPI) | usb[:/dev/videoN] (UVC) | gst:<pipeline> | video file | image (default cam)\n"
        "  --models DIR      model root (default bringup/models)\n"
        "  --det-dev D       cpu|gpu|qnn_gpu|htp (default qnn_gpu), also --lm-dev --attr-dev --gaze-dev\n"
        "  --det-type T      yolo (yolov5_face, default) | blaze (MediaPipe BlazeFace short-range)\n"
        "  --det-model P     path under --models, also --lm-model --attr-model --gaze-model\n"
        "  --det-hz F        face detector rate (default 5), also --attr-hz --gaze-hz (10); 0 disables\n"
        "  --pose P          head pose: none (default) | pnp (v2 landmarks) | 3dmm (facemap_3dmm) | both\n"
        "  --pose-draw P     overlay axes for pnp | 3dmm | both; --fm-model, --fm-dev (htp), --fm-basis DIR\n"
        "  --bs-hz F         blendshapes rate (default 0 = off; needs a v2 478-point landmark model), --bs-dev, --bs-model\n"
        "  --size WxH        camera size (default 1280x720), --fps N (default: camera picks, 14 on IMX708)\n"
        "  --display         show window (Wayland)\n"
        "  --out FILE.avi    write overlay video\n"
        "  --csv FILE.csv    per-frame log (EAR, eye state, attrib, gaze)\n"
        "  --realtime        pace file input at its native fps\n"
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
        else if (k == "--det-type") a.det_type = need(i);
        else if (k == "--det-model") a.det_model = need(i);
        else if (k == "--lm-model") a.lm_model = need(i);
        else if (k == "--attr-model") a.attr_model = need(i);
        else if (k == "--gaze-model") a.gaze_model = need(i);
        else if (k == "--det-dev") a.det_dev = need(i);
        else if (k == "--lm-dev") a.lm_dev = need(i);
        else if (k == "--attr-dev") a.attr_dev = need(i);
        else if (k == "--gaze-dev") a.gaze_dev = need(i);
        else if (k == "--bs-dev") a.bs_dev = need(i);
        else if (k == "--pose") a.pose = need(i);
        else if (k == "--pose-draw") a.pose_draw = need(i);
        else if (k == "--fm-model") a.fm_model = need(i);
        else if (k == "--fm-dev") a.fm_dev = need(i);
        else if (k == "--fm-basis") a.fm_basis = need(i);
        else if (k == "--bs-model") a.bs_model = need(i);
        else if (k == "--bs-hz") a.bs_hz = std::stod(need(i));
        else if (k == "--det-hz") a.det_hz = std::stod(need(i));
        else if (k == "--attr-hz") a.attr_hz = std::stod(need(i));
        else if (k == "--gaze-hz") a.gaze_hz = std::stod(need(i));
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
        else if (k == "--draw-iris") a.draw_iris = true;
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
    std::unique_ptr<FaceDetector> det_ptr;
    if (a.det_type == "yolo") {
        det_ptr = std::make_unique<YoloFaceDetector>(
            path(a.det_model.empty() ? "yolov5_face_float_tflite_320/yolov5_face-tflite-float/yolov5_face.tflite" : a.det_model),
            device_from_string(a.det_dev));
    } else if (a.det_type == "blaze") {
        det_ptr = std::make_unique<BlazeFaceDetector>(
            path(a.det_model.empty() ? "mediapipe_face_landmarker_v2/face_detector.tflite" : a.det_model),
            device_from_string(a.det_dev));
    } else {
        throw std::invalid_argument("unknown --det-type " + a.det_type);
    }
    FaceDetector& det = *det_ptr;
    FaceLandmarker lm(path(a.lm_model), device_from_string(a.lm_dev));
    std::unique_ptr<FaceAttribNet> attr;
    std::unique_ptr<EyeGazeNet> gaze;
    if (a.attr_hz > 0) attr = std::make_unique<FaceAttribNet>(path(a.attr_model), device_from_string(a.attr_dev));
    if (a.gaze_hz > 0) gaze = std::make_unique<EyeGazeNet>(path(a.gaze_model), device_from_string(a.gaze_dev));
    const bool use_pnp = a.pose == "pnp" || a.pose == "both", use_fm = a.pose == "3dmm" || a.pose == "both";
    PnPHeadPose pnp;
    std::unique_ptr<Facemap3dmm> fmap;
    if (use_fm) fmap = std::make_unique<Facemap3dmm>(path(a.fm_model), device_from_string(a.fm_dev), path(a.fm_basis));
    std::unique_ptr<FaceBlendshapes> bs;
    if (a.bs_hz > 0) {
        if (!lm.is_v2()) throw std::invalid_argument("--bs-hz needs a v2 (478-point) --lm-model");
        bs = std::make_unique<FaceBlendshapes>(path(a.bs_model), device_from_string(a.bs_dev));
    }
    std::printf("models loaded in %.1fs\n", now_s() - t_load);
    if (a.verbose) std::printf("%s", det.model().describe().c_str());

    auto src = FrameSource::open(a.source, a.width, a.height, a.fps);
    std::printf("source: %s (%d fps)\n", src->description().c_str(), src->fps());

    // Stats slots; landmark has no rate of its own here (runs on every frame while tracking).
    std::vector<ModelStat> stats(6);
    enum { DET, LM, ATTR, GAZE, BS, FM };
    stats[DET] = {det.name(), to_string(device_from_string(a.det_dev)), a.det_hz};
    stats[LM] = {"landmark", to_string(device_from_string(a.lm_dev)), static_cast<double>(src->fps())};
    stats[ATTR] = {"face_attrib", to_string(device_from_string(a.attr_dev)), a.attr_hz};
    stats[GAZE] = {"eye_gaze", to_string(device_from_string(a.gaze_dev)), a.gaze_hz};
    stats[BS] = {"blendshape", to_string(device_from_string(a.bs_dev)), a.bs_hz};
    stats[FM] = {"facemap_3dmm", to_string(device_from_string(a.fm_dev)), use_fm ? a.det_hz : 0.0};

    EyeStateConfig ecfg;
    ecfg.alarm_s = a.alarm_s;
    EyeStateMachine eyes(ecfg);

    cv::VideoWriter writer;
    FILE* csv = nullptr;
    if (!a.csv.empty()) {
        csv = std::fopen(a.csv.c_str(), "w");
        if (!csv) throw std::runtime_error("cannot write " + a.csv);
        std::fprintf(csv, "t,face,ear_l,ear_r,ear,state,closed_s,alarm,perclos,det_ran,det_n,det_score,attr_open_l,attr_open_r,glasses,gaze_pitch,gaze_yaw,lid_open_l,lid_open_r,bs_blink_l,bs_blink_r,bs_jaw,pnp_yaw,pnp_pitch,pnp_roll,fm_yaw,fm_pitch,fm_roll,fm_ear_l,fm_ear_r,iris_yaw,iris_pitch,iris_yaw_l,iris_yaw_r,iris_pitch_l,iris_pitch_r,eg_yaw,eg_pitch,eg_yaw_0,eg_yaw_1,eg_pitch_0,eg_pitch_1,bs_look_down_l,bs_look_down_r,bs_look_up_l,bs_look_up_r,bs_look_in_l,bs_look_in_r,bs_look_out_l,bs_look_out_r,fgaze_yaw,fgaze_pitch,fgaze_eye\n");
    }
    if (a.display) cv::namedWindow("dms", cv::WINDOW_AUTOSIZE);

    std::optional<FaceDet> last_det;
    bool det_ran = false;
    int det_n = 0;
    std::optional<Roi> roi;  // ROI for the next landmark run; set while tracking
    std::optional<FaceMesh> mesh;
    double mesh_t = -1;
    std::optional<FaceAttrib> attrib;
    std::optional<EyeGaze> gz;
    double gz_t = -1;
    std::optional<Blendshapes> blend;
    std::optional<HeadPose> pose_pnp;
    std::optional<Facemap> fm;
    std::optional<IrisGaze> iris;
    std::optional<FusedGaze> fgaze;
    constexpr double kLmScoreMin = 0.5;
    constexpr double kMeshStaleS = 0.3;

    cv::Mat bgr, rgb;
    double t = 0, fps = 0, last_log = -1;
    long frames = 0;
    const double wall0 = now_s();
    double prev_wall = wall0;

    while (src->read(bgr, t)) {
        if (a.max_frames >= 0 && frames >= a.max_frames) break;
        cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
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

        if (attr && mesh && due(stats[ATTR], t)) {
            const Roi face = square_roi_from_points(mesh->pts, mesh->pts[33], mesh->pts[263], 1.1f);
            attrib = attr->run(rgb, face);
            stats[ATTR].record(t, attr->last_ms());
        }
        if (gaze && mesh && due(stats[GAZE], t)) {
            gz = gaze->run(rgb, *mesh);
            gz_t = t;
            stats[GAZE].record(t, gaze->last_ms());
        }
        if (bs && mesh && due(stats[BS], t)) {
            blend = bs->run(*mesh);
            stats[BS].record(t, bs->last_ms());
        }
        pose_pnp.reset();
        if (use_pnp && mesh) {
            HeadPose hp = pnp.estimate(*mesh, rgb.size());
            if (hp.valid) pose_pnp = hp;
        }
        iris.reset();
        if (pose_pnp && mesh) {
            IrisGaze ig = iris_gaze(*mesh, *pose_pnp);
            if (ig.valid) iris = ig;
        }
        fgaze.reset();
        if (pose_pnp && blend && mesh) {
            FusedGaze fg = fuse_gaze(*pose_pnp, *blend, *mesh);
            if (fg.valid) fgaze = fg;
        }
        // facemap_3dmm takes the detector box; run it on frames where the detector ran.
        if (fmap && det_ran && last_det) {
            fm = fmap->run(rgb, last_det->box);
            stats[FM].record(t, fmap->last_ms());
        } else if (!last_det) {
            fm.reset();
        }
        if (!mesh) { attrib.reset(); gz.reset(); blend.reset(); }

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
            if (attrib) std::fprintf(csv, "%.3f,%.3f,%.3f,", attrib->left_eye_open, attrib->right_eye_open, attrib->glasses);
            else std::fprintf(csv, ",,,");
            if (gz) std::fprintf(csv, "%.4f,%.4f,%.4f,%.4f,", gz->pitch, gz->yaw, gz->openness[0], gz->openness[1]);
            else std::fprintf(csv, ",,,,");
            if (blend) std::fprintf(csv, "%.4f,%.4f,%.4f,", blend->v[Blendshapes::kEyeBlinkLeft], blend->v[Blendshapes::kEyeBlinkRight], blend->v[Blendshapes::kJawOpen]);
            else std::fprintf(csv, ",,,");
            if (pose_pnp) std::fprintf(csv, "%.2f,%.2f,%.2f,", pose_pnp->yaw, pose_pnp->pitch, pose_pnp->roll);
            else std::fprintf(csv, ",,,");
            if (fm && det_ran) {
                const auto e68 = eye_aspect_ratio68(fm->lm68);
                std::fprintf(csv, "%.2f,%.2f,%.2f,%.4f,%.4f,", fm->pose.yaw, fm->pose.pitch, fm->pose.roll, e68[0], e68[1]);
            } else {
                std::fprintf(csv, ",,,,,");
            }
            if (iris) std::fprintf(csv, "%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,", iris->yaw, iris->pitch, iris->eye_yaw[0], iris->eye_yaw[1],
                                   iris->eye_pitch[0], iris->eye_pitch[1]);
            else std::fprintf(csv, ",,,,,,");
            // eyegaze in the same camera-frame convention (its arrow is drawn as dx=-sin(yaw), dy=+sin(pitch)).
            if (gz && t - gz_t < 1e-6)
                std::fprintf(csv, "%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,", -gz->yaw * 57.29578f, -gz->pitch * 57.29578f,
                             -gz->eye_yaw[0] * 57.29578f, -gz->eye_yaw[1] * 57.29578f, -gz->eye_pitch[0] * 57.29578f,
                             -gz->eye_pitch[1] * 57.29578f);
            else std::fprintf(csv, ",,,,,,");
            // blendshapes 11..18: eyeLookDown L/R, eyeLookIn L/R, eyeLookOut L/R, eyeLookUp L/R (L = subject's left)
            if (blend) std::fprintf(csv, "%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,", blend->v[11], blend->v[12], blend->v[17],
                                    blend->v[18], blend->v[13], blend->v[14], blend->v[15], blend->v[16]);
            else std::fprintf(csv, ",,,,,,,,");
            if (fgaze) std::fprintf(csv, "%.2f,%.2f,%d\n", fgaze->yaw, fgaze->pitch, fgaze->eye_used);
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
            v.det_name = det.name();
            v.det_fresh = det_ran;
            v.roi = roi;
            v.mesh = mesh;
            v.ear = ear;
            v.attrib = attrib;
            v.gaze = gz;
            v.blend = blend;
            if (a.draw_iris) v.iris = iris;
            v.fgaze = fgaze;
            if (a.pose_draw == "pnp" || a.pose_draw == "both") v.pose_pnp = pose_pnp;
            if ((a.pose_draw == "3dmm" || a.pose_draw == "both") && fm) v.facemap = fm;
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
            std::printf("t=%6.1f fps=%5.1f eyes=%-7s closed=%4.1fs alarm=%d ear=%s |", t, fps, to_string(eyes.state()),
                        eyes.closed_duration(), eyes.alarm(), ear ? std::to_string(((*ear)[0] + (*ear)[1]) / 2).substr(0, 5).c_str() : "-");
            for (const auto& s : stats)
                if (s.runs) std::printf(" %s:%s %.1fms %.0fHz", s.name.c_str(), s.device.c_str(), s.ema_ms, s.measured_hz(t));
            std::printf("\n");
            std::fflush(stdout);
        }

        if (a.realtime && !src->is_live()) {
            const double ahead = t - (now_s() - wall0);
            if (ahead > 0) std::this_thread::sleep_for(std::chrono::duration<double>(ahead));
        }
        ++frames;
    }

    if (csv) std::fclose(csv);
    const double wall = now_s() - wall0;
    std::printf("done: %ld frames in %.1fs (%.1f fps)\n", frames, wall, frames / wall);
    for (const auto& s : stats)
        if (s.runs) std::printf("  %-12s %-8s runs=%-5ld ema=%.2fms\n", s.name.c_str(), s.device.c_str(), s.runs, s.ema_ms);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
