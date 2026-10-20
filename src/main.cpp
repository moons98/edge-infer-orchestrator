// DMS demo: capture thread -> device workers (orch/pipeline.h) -> this thread.
//
//   capture thread   : decode, keep the newest frame
//   GPU worker       : BlazeFace (lost / det_hz) -> landmark v2 (every frame, tracking)
//   CPU worker       : blendshapes (bs_hz) -> PnP head pose -> gaze
//   NPU worker       : face_attrib (attr_hz)
//   main thread      : eye state machine, overlay, display / recording, logs
//
// Each stage publishes its latest result; the main thread reads whatever is newest.

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include "app/config.h"
#include "dms/dms_monitor.h"
#include "io/capture.h"
#include "io/frame_source.h"
#include "io/recorder.h"
#include "orch/affinity.h"
#include "orch/pipeline.h"
#include "orch/trace.h"
#include "ui/overlay.h"

using namespace dms;

namespace {

// Per-run options. Everything tunable lives in AppConfig (config file, then the flags below).
struct Args {
    std::string source = "cam";
    int width = 1280, height = 720, fps = 0;  // 0 = source default (camera picks, files use their own)
    bool display = false, realtime = false, verbose = false, debug = false, perf = true, print_config = false;
    std::string out, csv, trace;
    long max_frames = -1;
    AppConfig cfg;
};

constexpr const char* kDefaultConfig = "config/dms.yaml";

void usage() {
    std::puts(
        "usage: dms [options]\n"
        "  --source S        cam[:N] (MIPI) | usb[:/dev/videoN] (UVC) | gst:<pipeline> | video file | image (default cam)\n"
        "  --config FILE     settings (default config/dms.yaml when it exists); --print-config shows the result\n"
        "  --set PATH=VALUE  override one setting, e.g. --set eyes/alarm_s=2.5 (repeatable)\n"
        "  --models DIR      model root (models/dir)\n"
        "  --det-model P     path under --models, also --lm-model --bs-model --attr-model\n"
        "  --det-dev D       cpu|gpu|qnn_gpu|htp, also --lm-dev --bs-dev --attr-dev\n"
        "  --det-hz F        face detector re-check rate, also --bs-hz --attr-hz; 0 disables bs / attr\n"
        "  --alarm-s S       eyes-closed seconds before the drowsiness alarm (eyes/alarm_s)\n"
        "  --distract-s S    off-road seconds before the distraction alarm (distraction/alarm_s, Euro NCAP 3-4)\n"
        "  --layout L        thread placement: big (every thread on cores 4-7) | none\n"
        "  --no-rt           keep capture and workers on the normal scheduler (default: SCHED_FIFO when\n"
        "                    allowed; needs CAP_SYS_NICE, scripts/board.sh build sets it)\n"
        "  --cache DIR       delegate cache dir (\"\" = compile every start)\n"
        "  --size WxH        camera size (default 1280x720), --fps N (default: camera picks, 14 on IMX708)\n"
        "  --display         show window (Wayland). Keys: d debug overlay, p performance panel,\n"
        "                    c recalibrate the road baseline, q / Esc quit\n"
        "  --debug           start with the debug overlay (mesh, ROI, head axes, raw numbers)\n"
        "  --no-perf         start without the performance panel\n"
        "  --out FILE.avi    write overlay video\n"
        "  --csv FILE.csv    per-frame log (EAR, eye state, head pose, gaze, attrib, judgement)\n"
        "  --trace FILE.json per-job timeline of every worker (open in ui.perfetto.dev)\n"
        "  --realtime        pace file input at its native fps and drop frames like a camera\n"
        "  --max-frames N    stop after N frames\n"
        "  --verbose         print model tensor info");
}

Args parse(int argc, char** argv) {
    Args a;
    // The config file first (wherever --config appears), then every flag on top of it.
    std::string config = kDefaultConfig;
    bool explicit_config = false;
    for (int i = 1; i + 1 < argc; ++i)
        if (std::string(argv[i]) == "--config") config = argv[i + 1], explicit_config = true;
    if (!config.empty() && (explicit_config || std::ifstream(config).good())) {
        for (const auto& w : load_config(config, a.cfg)) std::fprintf(stderr, "warning: %s\n", w.c_str());
        std::printf("config: %s\n", config.c_str());
    }

    AppConfig& c = a.cfg;
    auto need = [&](int& i) -> std::string {
        if (i + 1 >= argc) throw std::invalid_argument(std::string("missing value for ") + argv[i]);
        return argv[++i];
    };
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        if (k == "--source") a.source = need(i);
        else if (k == "--config") need(i);  // already loaded
        else if (k == "--set") set_config_value(c, need(i));
        else if (k == "--print-config") a.print_config = true;
        else if (k == "--models") c.model_dir = need(i);
        else if (k == "--det-model") c.blazeface.path = need(i);
        else if (k == "--lm-model") c.landmark.path = need(i);
        else if (k == "--bs-model") c.blendshape.path = need(i);
        else if (k == "--attr-model") c.face_attrib.path = need(i);
        else if (k == "--det-dev") c.blazeface.device = need(i);
        else if (k == "--lm-dev") c.landmark.device = need(i);
        else if (k == "--bs-dev") c.blendshape.device = need(i);
        else if (k == "--attr-dev") c.face_attrib.device = need(i);
        else if (k == "--det-hz") c.blazeface.hz = std::stod(need(i));
        else if (k == "--bs-hz") c.blendshape.hz = std::stod(need(i));
        else if (k == "--attr-hz") c.face_attrib.hz = std::stod(need(i));
        else if (k == "--alarm-s") c.dms.eyes.alarm_s = std::stod(need(i));
        else if (k == "--distract-s") c.dms.distraction.alarm_s = std::stod(need(i));
        else if (k == "--layout") c.layout = need(i);
        else if (k == "--no-rt") c.realtime_priority = 0;
        else if (k == "--cache") c.cache_dir = need(i);
        else if (k == "--size") {
            const std::string s = need(i);
            if (std::sscanf(s.c_str(), "%dx%d", &a.width, &a.height) != 2) throw std::invalid_argument("bad --size " + s);
        } else if (k == "--fps") a.fps = std::stoi(need(i));
        else if (k == "--display") a.display = true;
        else if (k == "--debug") a.debug = true;
        else if (k == "--no-perf") a.perf = false;
        else if (k == "--out") a.out = need(i);
        else if (k == "--csv") a.csv = need(i);
        else if (k == "--trace") a.trace = need(i);
        else if (k == "--realtime") a.realtime = true;
        else if (k == "--max-frames") a.max_frames = std::stol(need(i));
        else if (k == "--verbose") a.verbose = true;
        else if (k == "-h" || k == "--help") { usage(); std::exit(0); }
        else throw std::invalid_argument("unknown option " + k);
    }
    return a;
}

constexpr double kFaceWaitS = 0.015;

// Thread placement. QCS6490: 0-3 Cortex-A55, 4-6 A78, 7 A78 prime.
// Measured (30 fps camera + overlay/recording, p50/p99 frame->landmarks):
//   unpinned 17.4/26.4 ms; big cores 7.1/13.8; big + SCHED_FIFO 6.2/9.4 (with all 8 cores
//   saturated by stress-ng: 12.5/23.7 -> 5.5/13.2, blendshapes p99 187 -> 3.1 ms).
//   Moving display/output to the A55s makes overlay + encode 105 ms (9 fps), so it stays big.
struct Layout {
    Placement main, capture;  // main = display / output / logs (and the feeder it starts)
    std::map<std::string, Placement> workers;
};

Layout make_layout(const std::string& name, bool rt) {
    Layout l;
    const auto big = parse_cpus("4-7");
    if (name == "big") {
        l.main.cpus = big;  // inherited by every thread started later
    } else if (name != "none") {
        throw std::invalid_argument("unknown --layout " + name);
    }
    if (rt) {
        l.capture.rt_prio = 1;
        l.workers["CPU"].rt_prio = 2;
        l.workers["GPU"].rt_prio = 3;  // landmark feeds everything else
        l.workers["NPU"].rt_prio = 3;
    }
    return l;
}

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

}  // namespace

int main(int argc, char** argv) try {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);  // stdout is usually a pipe (ssh, tee); keep log lines in order
    const Args a = parse(argc, argv);
    const AppConfig& cfg = a.cfg;
    if (a.print_config) {
        std::fputs(dump_config(cfg).c_str(), stdout);
        return 0;
    }
    // Before any thread starts: the workers sleep between jobs, and unpinned they tend to wake
    // on the little cores (measured: landmark 4.5 ms on 4-7, 8.4 ms on 0-3, 7.5 ms unpinned).
    const Layout layout = make_layout(cfg.layout, cfg.realtime_priority > 0);
    if (const std::string err = apply_to_this_thread(layout.main); !err.empty()) std::printf("main placement: %s\n", err.c_str());
    auto path = [&](const std::string& p) { return p.empty() || p[0] == '/' ? p : cfg.model_dir + "/" + p; };

    auto source = FrameSource::open(a.source, a.width, a.height, a.fps);
    // Files without --realtime run every frame to completion (same result on every run).
    const bool lockstep = !source->is_live() && !a.realtime;
    std::printf("source: %s (%d fps)\n", source->description().c_str(), source->fps());

    PipelineConfig pc;
    pc.det_model = path(cfg.blazeface.path);
    pc.lm_model = path(cfg.landmark.path);
    pc.bs_model = cfg.blendshape.hz > 0 ? path(cfg.blendshape.path) : "";
    pc.attr_model = cfg.face_attrib.hz > 0 ? path(cfg.face_attrib.path) : "";
    pc.det_dev = device_from_string(cfg.blazeface.device);
    pc.lm_dev = device_from_string(cfg.landmark.device);
    pc.bs_dev = device_from_string(cfg.blendshape.device);
    pc.attr_dev = device_from_string(cfg.face_attrib.device);
    pc.det_hz = cfg.blazeface.hz;
    pc.bs_hz = cfg.blendshape.hz;
    pc.attr_hz = cfg.face_attrib.hz;
    pc.landmark_min_score = cfg.landmark_min_score;
    pc.mesh_hold_s = cfg.mesh_hold_s;
    pc.eye_select = cfg.eye_select;
    pc.filter_head = cfg.filter_head;
    pc.filter_gaze = cfg.filter_gaze;
    pc.lm_hz = source->fps();
    pc.lockstep = lockstep;
    pc.placement = layout.workers;

    std::printf("loading models...\n");
    const double t_load = now_s();
    TfliteModel::set_cache_dir(cfg.cache_dir);
    Trace trace(!a.trace.empty());
    Pipeline pipe(pc, &trace);
    std::printf("models loaded in %.1fs\n%s", now_s() - t_load, pipe.describe().c_str());

    CaptureThread cap(std::move(source), a.realtime, layout.capture);
    const FrameSource* src = &cap.source();

    DmsMonitor dms(cfg.dms);

    std::unique_ptr<Recorder> recorder;
    if (!a.out.empty()) recorder = std::make_unique<Recorder>(a.out, src->fps(), lockstep);
    FILE* csv = nullptr;
    if (!a.csv.empty()) {
        csv = std::fopen(a.csv.c_str(), "w");
        if (!csv) throw std::runtime_error("cannot write " + a.csv);
        std::fprintf(csv, "t,face,ear_l,ear_r,ear,state,closed_s,alarm,perclos,det_ran,det_n,det_score,"
                          "bs_blink_l,bs_blink_r,bs_jaw,bs_look_down_l,bs_look_down_r,bs_look_up_l,bs_look_up_r,"
                          "bs_look_in_l,bs_look_in_r,bs_look_out_l,bs_look_out_r,head_yaw,head_pitch,head_roll,"
                          "gaze_yaw,gaze_pitch,gaze_eye,glasses,sunglasses,mask,seq,mesh_seq,face_seq,attr_seq,"
                          "present,calibrated,zone,off_road_s,distract_alarm,alert,glasses_on,sunglasses_on,mask_on,"
                          "blinks,microsleeps,eye_note,head_yaw_raw,head_pitch_raw,gaze_yaw_raw,gaze_pitch_raw\n");
    }
    if (a.display) cv::namedWindow("dms", cv::WINDOW_AUTOSIZE);
    bool show_debug = a.debug, show_perf = a.perf;

    Frame frame;
    double fps = 0, last_log = -1, lat_ema = 0;
    long frames = 0, last_seq = -1, face_checked = 0, face_mismatch = 0;
    const double wall0 = now_s();
    double prev_wall = wall0;

    // Live: a feeder thread hands frames to the pipeline, so slow drawing / encoding here never
    // holds up inference; this thread shows whatever the landmark worker finished last.
    // Lockstep (files): one frame at a time on this thread, every frame shown.
    std::atomic<bool> feeding_done{false};
    std::thread feeder;
    if (!lockstep)
        feeder = std::thread([&] {
            Frame f;
            while (cap.next(f)) pipe.submit(f);
            feeding_done = true;
        });

    int idle_after_done = 0;
    for (;;) {
        if (a.max_frames >= 0 && frames >= a.max_frames) break;
        std::optional<Stamped<TrackResult>> tr;
        if (lockstep) {
            if (!cap.next(frame)) break;
            pipe.submit(frame);
            tr = pipe.track();
        } else {
            tr = pipe.wait_track(last_seq + 1, 0.1);
            if (!tr || tr->seq <= last_seq) {
                if (feeding_done && ++idle_after_done > 3) break;  // let the last jobs finish
                continue;
            }
        }
        if (!tr || tr->seq <= last_seq) continue;
        // Show each tracked frame once, on that frame's own image.
        last_seq = tr->seq;
        TrackResult& r = tr->value;
        const double t = tr->frame_t;
        cv::Mat& bgr = r.frame.bgr;
        // Draw head pose / gaze from the mesh being shown: give the CPU stage (a few ms after the
        // landmarks) a short deadline, then fall back to the held result.
        const auto fs = r.mesh && r.mesh_seq == r.frame.seq ? pipe.wait_face(r.frame.seq, kFaceWaitS) : pipe.face();
        const auto at = pipe.attrib();
        const FaceState face = fs ? fs->value : FaceState{};
        const std::optional<FaceAttrib> attrib = at ? std::optional<FaceAttrib>(at->value) : std::nullopt;
        const double lat_ms = (tr->done_wall - r.frame.wall) * 1e3;  // frame ready -> landmarks published
        lat_ema = frames == 0 ? lat_ms : 0.9 * lat_ema + 0.1 * lat_ms;
        // Head pose / gaze must come from the mesh being shown; in lockstep always, live may lag.
        if (r.mesh && fs && fs->value.pose) {
            ++face_checked;
            if (fs->seq != r.mesh_seq) ++face_mismatch;
        }

        std::optional<std::array<float, 2>> ear;
        if (r.mesh) ear = eye_aspect_ratio(*r.mesh);
        DmsInput din;
        din.t = t;
        din.face = r.mesh.has_value();
        // Only fresh signals: a mesh held after losing the face gives no EAR (the eye state's own
        // grace covers the gap), and stale head pose / gaze / face_attrib results are dropped.
        const bool mesh_fresh = r.mesh && r.mesh_seq == r.frame.seq;
        const bool face_valid = fs && t - fs->frame_t <= cfg.face_max_age_s;
        if (!mesh_fresh) ear.reset();
        // EAR of the eyes the head yaw allows (the far eye is foreshortened when turned).
        if (ear && face_valid && fs->seq == r.mesh_seq) {
            switch (face.eye_use) {
                case EyeUse::BOTH: din.ear = ((*ear)[0] + (*ear)[1]) / 2; break;
                case EyeUse::IMG_LEFT: din.ear = (*ear)[0]; break;
                case EyeUse::IMG_RIGHT: din.ear = (*ear)[1]; break;
                case EyeUse::NONE: break;
            }
        } else if (ear) {
            din.ear = ((*ear)[0] + (*ear)[1]) / 2;  // no head pose for this mesh yet
        }
        if (face_valid && face.gaze) din.gaze = Angles{face.gaze->yaw, face.gaze->pitch};
        if (face_valid && face.pose) din.head = Angles{face.pose->yaw, face.pose->pitch};
        if (attrib && t - at->frame_t <= cfg.attrib_max_age_s)
            din.attrib = AccessoryProbs{attrib->glasses, attrib->sunglasses, attrib->mask};
        for (const auto& e : dms.update(din))
            std::printf("EVENT t=%.2f %s %s\n", e.t, to_string(e.alert), e.on ? "on" : "off");
        const EyeStateMachine& eyes = dms.eyes();

        if (csv) {
            std::fprintf(csv, "%.4f,%d,", t, r.mesh ? 1 : 0);
            if (ear) std::fprintf(csv, "%.4f,%.4f,%.4f,", (*ear)[0], (*ear)[1], ((*ear)[0] + (*ear)[1]) / 2);
            else std::fprintf(csv, ",,,");
            std::fprintf(csv, "%s,%.3f,%d,%.4f,", to_string(eyes.state()), eyes.closed_duration(), eyes.alarm(), eyes.perclos());
            if (r.det_ran) std::fprintf(csv, "1,%d,%.3f,", r.det_n, r.det ? r.det->score : 0.f);
            else std::fprintf(csv, "0,,,");
            // blendshapes 9, 10 eyeBlink L/R, 25 jawOpen; 11..18 eyeLookDown/In/Out/Up L/R (L = subject's left)
            if (face.blend) {
                const auto& v = face.blend->v;
                std::fprintf(csv, "%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,", v[Blendshapes::kEyeBlinkLeft],
                             v[Blendshapes::kEyeBlinkRight], v[Blendshapes::kJawOpen], v[11], v[12], v[17], v[18], v[13], v[14],
                             v[15], v[16]);
            } else {
                std::fprintf(csv, ",,,,,,,,,,,");
            }
            if (face.pose) std::fprintf(csv, "%.2f,%.2f,%.2f,", face.pose->yaw, face.pose->pitch, face.pose->roll);
            else std::fprintf(csv, ",,,");
            if (face.gaze) std::fprintf(csv, "%.2f,%.2f,%d,", face.gaze->yaw, face.gaze->pitch, face.gaze->eye_used);
            else std::fprintf(csv, ",,,");
            if (attrib) std::fprintf(csv, "%.3f,%.3f,%.3f,", attrib->glasses, attrib->sunglasses, attrib->mask);
            else std::fprintf(csv, ",,,");
            // Which frame each shown result came from (equal to seq = computed on this very frame).
            std::fprintf(csv, "%ld,%ld,%ld,%ld,", r.frame.seq, r.mesh_seq, fs ? fs->seq : -1L, at ? at->seq : -1L);
            const auto& acc = dms.accessories();
            std::fprintf(csv, "%d,%d,%s,%.3f,%d,%s,%d,%d,%d,%ld,%ld,%s,", dms.present(), dms.baseline().ready(),
                         to_string(dms.distraction().zone()), dms.distraction().off_road_s(), dms.distraction().alarm(),
                         to_string(dms.alerts().shown()), acc.worn(AccessoryMonitor::GLASSES),
                         acc.worn(AccessoryMonitor::SUNGLASSES), acc.worn(AccessoryMonitor::MASK), eyes.blinks(),
                         eyes.microsleeps(), to_string(dms.eye_note()));
            if (face.pose) std::fprintf(csv, "%.2f,%.2f,", face.raw_head_yaw, face.raw_head_pitch);
            else std::fprintf(csv, ",,");
            if (face.gaze) std::fprintf(csv, "%.2f,%.2f\n", face.raw_gaze_yaw, face.raw_gaze_pitch);
            else std::fprintf(csv, ",\n");
        }

        const double wall = now_s();
        const double dt = wall - prev_wall;
        prev_wall = wall;
        if (dt > 0) fps = fps == 0 ? 1 / dt : 0.9 * fps + 0.1 / dt;
        const auto stats = pipe.stats();

        if (a.display || !a.out.empty()) {
            FrameView v;
            v.t = t;
            v.display_fps = fps;
            v.e2e_ms = lat_ema;
            v.drop_capture = cap.dropped();
            v.drop_pipeline = pipe.dropped();
            v.debug = show_debug;
            v.perf = show_perf;
            v.det = r.det;
            v.det_fresh = r.det_ran;
            v.roi = r.roi;
            v.mesh = r.mesh;
            v.ear = ear;
            v.attrib = attrib;
            v.blend = face.blend;
            v.pose = face.pose;
            v.gaze = face.gaze;
            v.dms = &dms;
            v.stats = &stats;
            {
                TraceScope ts(&trace, "main", "overlay", r.frame.seq);
                draw_overlay(bgr, v);
            }
            if (recorder) {
                TraceScope ts(&trace, "main", "record", r.frame.seq);  // copy only; encoding is on its own thread
                recorder->push(bgr);
            }
            if (a.display) {
                TraceScope ts(&trace, "main", "display", r.frame.seq);
                cv::imshow("dms", bgr);
                const int key = cv::waitKey(1) & 0xff;
                if (key == 27 || key == 'q') break;
                if (key == 'd') show_debug = !show_debug;
                if (key == 'p') show_perf = !show_perf;
                if (key == 'c') dms.recalibrate();
            }
        }

        if (t - last_log >= 2.0) {
            last_log = t;
            // age = how old each shown result's input frame is at display time (sample-and-hold).
            auto age = [&](double frame_wall) { return (wall - frame_wall) * 1e3; };
            std::printf("t=%6.1f fps=%5.1f drop cap=%ld pipe=%ld lat=%.1fms age lm=%.0f face=%.0f attr=%.0fms %s eyes=%-7s zone=%-5s alert=%s ear=%s |",
                        t, fps, cap.dropped(), pipe.dropped(), lat_ema, age(r.frame.wall), fs ? age(fs->frame_wall) : -1.0,
                        at ? age(at->frame_wall) : -1.0, dms.present() ? "PRESENT" : "ABSENT", to_string(eyes.state()),
                        to_string(dms.distraction().zone()), to_string(dms.alerts().shown()),
                        ear ? std::to_string(((*ear)[0] + (*ear)[1]) / 2).substr(0, 5).c_str() : "-");
            for (const auto& s : stats)
                if (s.runs) std::printf(" %s:%s %.1fms %.0f/%.0fHz skip=%ld", s.name.c_str(), s.device.c_str(), s.ema_ms,
                                        s.measured_hz(t), s.target_hz, s.skipped);
            std::printf("\n");
        }
        ++frames;
    }

    cap.stop();
    if (feeder.joinable()) feeder.join();
    if (recorder) {
        const long skipped = recorder->skipped();
        recorder.reset();  // flush
        std::printf("recorded %s (%ld frames skipped while encoding)\n", a.out.c_str(), skipped);
    }
    if (csv) std::fclose(csv);
    const double wall = now_s() - wall0;
    std::printf("done: %ld frames shown in %.1fs (%.1f fps), captured %ld (%.1f fps), dropped capture %ld pipeline %ld\n",
                frames, wall, frames / wall, cap.captured(), cap.captured() / wall, cap.dropped(), pipe.dropped());
    for (const auto& s : pipe.stats())
        if (s.runs)
            std::printf("  %-12s %-8s runs=%-5ld skipped=%-4ld ema=%.2fms\n", s.name.c_str(), s.device.c_str(), s.runs, s.skipped,
                        s.ema_ms);
    std::printf("  head pose from the shown mesh: %ld/%ld frames\n", face_checked - face_mismatch, face_checked);
    if (trace.enabled()) {
        trace.write_json(a.trace);
        std::printf("trace: %s\n", a.trace.c_str());
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
