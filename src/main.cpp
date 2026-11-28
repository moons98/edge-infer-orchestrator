// DMS demo: capture thread -> stages on the device workers (orch/pipeline.h) -> this thread.
//
//   capture      : decode, keep the newest frame in a one-frame slot
//   track stage  : takes the newest frame whenever free: BlazeFace (lost / det_hz) -> landmark v2,
//                  then hands the mesh on. Runs on the worker of the landmark's device.
//   face stage   : blendshapes (bs_hz) -> PnP head pose -> gaze (CPU worker)
//   attrib stage : face_attrib (attr_hz), alongside the landmarks
//   main thread  : results of the same frame -> judgement, overlay, display / recording, logs
//
// Which device worker runs each model comes from models.yaml. Each stage publishes its latest
// result tagged with its frame; this thread judges a frame only with results of that frame
// (face_attrib, a slow signal, within an age limit).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include "app/config.h"
#include "dms/display_gaze.h"
#include "dms/dms_monitor.h"
#include "dms/recent_median.h"
#include "io/capture.h"
#include "io/frame_source.h"
#include "io/mjpeg_server.h"
#include "io/recorder.h"
#include "orch/affinity.h"
#include "orch/model_stat.h"
#include "orch/pipeline.h"
#include "orch/trace.h"
#include "ui/overlay.h"

using namespace dms;

namespace {

// Per-run options. Everything tunable lives in AppConfig (config file, then the flags below).
struct Args {
    std::string source = "cam";
    int width = 1280, height = 720, fps = 0;  // 0 = source default (camera picks, files use their own)
    bool display = false, realtime = false, loop = false, verbose = false, debug = false, perf = true, print_config = false;
    std::string out, record, csv, trace, timing, stats;
    int http_port = 0;  // 0 = off
    long max_frames = -1;
    AppConfig cfg;
    std::vector<std::string> config_files;  // read, in order
};

constexpr const char* kDefaultConfigDir = "config";

void usage() {
    std::puts(
        "usage: dms [options]\n"
        "  --source S        cam[:N] (MIPI) | usb[:/dev/videoN] (UVC; usb = first USB camera) | gst:<pipeline> | video file | image (default cam)\n"
        "  --config-dir DIR  settings: DIR/camera.yaml, models.yaml, runtime.yaml, dms.yaml (default config;\n"
        "                    \"\" = built-in defaults only); --print-config shows the result\n"
        "  --models FILE     use FILE instead of DIR/models.yaml (experiments: config/experiments/*.yaml)\n"
        "  --set PATH=VALUE  override one setting, e.g. --set eyes/alarm_s=2.5 (repeatable)\n"
        "  --model-dir DIR   model root (models/dir)\n"
        "  --det-model P     path under --model-dir, also --lm-model --bs-model --attr-model --adas-model\n"
        "  --det-dev D       cpu|gpu|qnn_gpu|htp, also --lm-dev --bs-dev --attr-dev --adas-dev\n"
        "  --det-hz F        face detector re-check rate, also --bs-hz --attr-hz --adas-hz; 0 disables bs / attr / adas\n"
        "  --alarm-s S       eyes-closed seconds before the drowsiness alarm (eyes/alarm_s)\n"
        "  --distract-s S    off-road seconds before the distraction alarm (distraction/alarm_s, Euro NCAP 3-4)\n"
        "  --layout L        thread placement: big (every thread on cores 4-7) | none\n"
        "  --no-rt           keep capture and workers on the normal scheduler (default: SCHED_FIFO when\n"
        "                    allowed; needs CAP_SYS_NICE, scripts/board.sh build sets it)\n"
        "  --cache DIR       delegate cache dir (\"\" = compile every start)\n"
        "  --size WxH        camera size (default 1280x720), --fps N (default: camera picks, 14 on IMX708)\n"
        "  --display         show window (Wayland). Keys: d debug overlay, p performance panel,\n"
        "                    c recalibrate the road baseline, q / Esc quit\n"
        "  --http PORT       serve the overlay as MJPEG at http://<board>:PORT/ with buttons for the same\n"
        "                    keys (no monitor needed; ssh -L PORT:localhost:PORT to reach it through ssh)\n"
        "  --debug           start with the debug overlay (mesh, ROI, head axes, raw numbers)\n"
        "  --no-perf         start without the performance panel\n"
        "  --out FILE.avi    write overlay video\n"
        "  --record F.mjpeg  save the webcam stream as received (no overlay, no re-encoding) with every\n"
        "                    frame's timestamp in F.mjpeg.ts.csv; --source F.mjpeg replays it on that clock\n"
        "  --csv FILE.csv    per-frame log (EAR, eye state, head pose, gaze, attrib, judgement)\n"
        "  --trace FILE.json per-job timeline of every worker (open in ui.perfetto.dev)\n"
        "  --timing FILE.csv per-frame stage times: queue / pre / infer / post per model, judged, shown\n"
        "  --stats FILE.csv  latency summary of the run (p50 / p95 / p99 per model and stage, e2e)\n"
        "  --realtime        pace file input at its native fps and drop frames like a camera\n"
        "  --loop            play a file over and over (timestamps keep increasing); stop with --max-frames\n"
        "  --max-frames N    stop after N frames\n"
        "  --verbose         print model tensor info");
}

Args parse(int argc, char** argv) {
    Args a;
    // The config files first (wherever --config-dir / --models appear), then every flag on top.
    std::string dir = kDefaultConfigDir, models_file;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--config-dir") dir = argv[i + 1];
        if (std::string(argv[i]) == "--models") models_file = argv[i + 1];
    }
    for (const auto& file : config_files()) {
        const bool chosen = file == "models" && !models_file.empty();
        if (dir.empty() && !chosen) continue;
        const std::string path = chosen ? models_file : dir + "/" + file + ".yaml";
        if (!chosen && !std::ifstream(path).good()) {
            std::fprintf(stderr, "warning: %s not found, built-in %s settings\n", path.c_str(), file.c_str());
            continue;
        }
        for (const auto& w : load_config(path, file, a.cfg)) std::fprintf(stderr, "warning: %s\n", w.c_str());
        a.config_files.push_back(path);
    }

    AppConfig& c = a.cfg;
    auto need = [&](int& i) -> std::string {
        if (i + 1 >= argc) throw std::invalid_argument(std::string("missing value for ") + argv[i]);
        return argv[++i];
    };
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        if (k == "--source") a.source = need(i);
        else if (k == "--config-dir" || k == "--models") need(i);  // already loaded
        else if (k == "--set") set_config_value(c, need(i));
        else if (k == "--print-config") a.print_config = true;
        else if (k == "--model-dir") c.model_dir = need(i);
        else if (k == "--det-model") c.blazeface.path = need(i);
        else if (k == "--lm-model") c.landmark.path = need(i);
        else if (k == "--bs-model") c.blendshape.path = need(i);
        else if (k == "--attr-model") c.face_attrib.path = need(i);
        else if (k == "--adas-model") c.adas_gaze.path = need(i);
        else if (k == "--det-dev") c.blazeface.device = need(i);
        else if (k == "--lm-dev") c.landmark.device = need(i);
        else if (k == "--bs-dev") c.blendshape.device = need(i);
        else if (k == "--attr-dev") c.face_attrib.device = need(i);
        else if (k == "--adas-dev") c.adas_gaze.device = need(i);
        else if (k == "--det-hz") c.blazeface.hz = std::stod(need(i));
        else if (k == "--bs-hz") c.blendshape.hz = std::stod(need(i));
        else if (k == "--attr-hz") c.face_attrib.hz = std::stod(need(i));
        else if (k == "--adas-hz") c.adas_gaze.hz = std::stod(need(i));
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
        else if (k == "--http") a.http_port = std::stoi(need(i));
        else if (k == "--debug") a.debug = true;
        else if (k == "--no-perf") a.perf = false;
        else if (k == "--out") a.out = need(i);
        else if (k == "--record") a.record = need(i);
        else if (k == "--csv") a.csv = need(i);
        else if (k == "--trace") a.trace = need(i);
        else if (k == "--timing") a.timing = need(i);
        else if (k == "--stats") a.stats = need(i);
        else if (k == "--realtime") a.realtime = true;
        else if (k == "--loop") a.loop = true;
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
    Placement main, capture;  // main = display / output / logs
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
        // Below the workers: capture wakes the track stage and goes straight on to decode the next
        // frame; a worker that has to wait out that decode loses the time it saves (measured with
        // the old feeder thread: frame ready -> submitted 4.5 ms p50 at normal priority).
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
    std::printf("config:");
    for (const auto& f : a.config_files) std::printf(" %s", f.c_str());
    std::printf("%s\n", a.config_files.empty() ? " built-in defaults" : "");
    // What this run actually used, next to its results: run.csv -> run.config.yaml.
    if (const std::string& out = !a.csv.empty() ? a.csv : a.stats; !out.empty()) {
        const auto dot = out.find_last_of('.'), slash = out.find_last_of('/');
        const std::string path = (dot != std::string::npos && (slash == std::string::npos || dot > slash) ? out.substr(0, dot) : out) +
                                 ".config.yaml";
        if (std::ofstream f(path); f) f << dump_config(cfg);
        else std::fprintf(stderr, "warning: cannot write %s\n", path.c_str());
    }
    // Before any thread starts: the workers sleep between jobs, and unpinned they tend to wake
    // on the little cores (measured: landmark 4.5 ms on 4-7, 8.4 ms on 0-3, 7.5 ms unpinned).
    const Layout layout = make_layout(cfg.layout, cfg.realtime_priority > 0);
    if (const std::string err = apply_to_this_thread(layout.main); !err.empty()) std::printf("main placement: %s\n", err.c_str());
    auto path = [&](const std::string& p) { return p.empty() || p[0] == '/' ? p : cfg.model_dir + "/" + p; };

    auto source = FrameSource::open(a.source, a.width, a.height, a.fps, cfg.camera);
    source->set_loop(a.loop);
    if (!a.record.empty()) {
        if (!source->record(a.record)) throw std::invalid_argument("--record needs a USB webcam source (--source usb)");
        std::printf("recording raw stream: %s (+ .ts.csv)\n", a.record.c_str());
    }
    // Files without --realtime run every frame to completion (same result on every run).
    const bool lockstep = !source->is_live() && !a.realtime;
    std::printf("source: %s (%d fps)\n", source->description().c_str(), source->fps());

    PipelineConfig pc;
    pc.det_model = path(cfg.blazeface.path);
    pc.lm_model = path(cfg.landmark.path);
    pc.bs_model = cfg.blendshape.hz > 0 ? path(cfg.blendshape.path) : "";
    pc.attr_model = cfg.face_attrib.hz > 0 ? path(cfg.face_attrib.path) : "";
    pc.adas_model = cfg.adas_gaze.hz > 0 ? path(cfg.adas_gaze.path) : "";
    pc.det_dev = device_from_string(cfg.blazeface.device);
    pc.lm_dev = device_from_string(cfg.landmark.device);
    pc.bs_dev = device_from_string(cfg.blendshape.device);
    pc.attr_dev = device_from_string(cfg.face_attrib.device);
    pc.adas_dev = device_from_string(cfg.adas_gaze.device);
    pc.det_hz = cfg.blazeface.hz;
    pc.bs_hz = cfg.blendshape.hz;
    pc.attr_hz = cfg.face_attrib.hz;
    pc.adas_hz = cfg.adas_gaze.hz;
    if (cfg.gaze_source == "adas" || cfg.gaze_source == "fused") {
        if (pc.adas_model.empty())
            throw std::invalid_argument("models/gaze_source " + cfg.gaze_source + " needs models/adas_gaze/hz > 0");
        pc.gaze_source = PipelineConfig::GazeSource::ADAS;  // fused: the judgement picks (DmsConfig::fuse_gaze)
    } else if (cfg.gaze_source != "blendshape") {
        throw std::invalid_argument("models/gaze_source must be blendshape, adas or fused, not " + cfg.gaze_source);
    }
    const bool fused = cfg.gaze_source == "fused";
    pc.landmark_min_score = cfg.landmark_min_score;
    pc.mesh_hold_s = cfg.mesh_hold_s;
    pc.reseed_dist = cfg.reseed_dist;
    pc.reseed_scale_lo = cfg.reseed_scale_lo;
    pc.reseed_scale_hi = cfg.reseed_scale_hi;
    pc.assoc_max_age_s = cfg.assoc_max_age_s;
    pc.eye_select = cfg.eye_select;
    pc.filter_head = cfg.filter_head;
    pc.filter_gaze = cfg.filter_gaze;
    pc.gate.on = cfg.gate_on != 0;
    pc.gate.face_shift = cfg.gate_face_shift;
    pc.gate.face_scale = cfg.gate_face_scale;
    pc.gate.head_deg = cfg.gate_head_deg;
    pc.gate.gaze_deg = cfg.gate_gaze_deg;
    pc.gate.gate.accept_after = cfg.gate_accept_after;
    pc.gate.gate.max_gap_s = cfg.gate_max_gap_s;
    pc.lm_hz = source->fps();
    pc.lockstep = lockstep;
    pc.placement = layout.workers;

    std::printf("loading models...\n");
    const double t_load = now_s();
    TfliteModel::set_cache_dir(cfg.cache_dir);
    Trace trace(!a.trace.empty());
    Pipeline pipe(pc, &trace);
    std::printf("models loaded in %.1fs\n%s", now_s() - t_load, pipe.describe().c_str());

    // Files without --realtime: this thread takes each frame and runs it through (lockstep).
    // Live: the track stage takes the newest frame itself whenever it is free, so slow drawing /
    // encoding here never holds up inference; this thread shows whatever it finished last.
    CaptureThread cap(std::move(source), a.realtime, layout.capture,
                      lockstep ? std::function<void()>() : [&pipe] { pipe.frame_ready(); });
    struct StopPull {  // before `cap` goes away (also on an exception): no more takes from it
        Pipeline& p;
        ~StopPull() { p.stop_pull(); }
    } stop_pull{pipe};
    if (!lockstep) pipe.start_pull([&cap](Frame& f) { return cap.try_next(f); });
    const FrameSource* src = &cap.source();

    DmsConfig dms_cfg = cfg.dms;
    dms_cfg.fuse_gaze = fused;
    DmsMonitor dms(dms_cfg);
    DisplayGaze display_gaze;  // the arrow on screen: bridges short gaps, fades out (not judged on)
    RecentMedian ear_med[2] = {RecentMedian(cfg.ear_median_n), RecentMedian(cfg.ear_median_n)};
    DebugTrace debug_trace;  // last seconds of judgement inputs, for the debug view

    std::unique_ptr<Recorder> recorder;
    if (!a.out.empty()) recorder = std::make_unique<Recorder>(a.out, src->fps(), lockstep);
    std::unique_ptr<MjpegServer> http;
    if (a.http_port > 0) {
        http = std::make_unique<MjpegServer>(a.http_port);
        std::printf("http: serving the overlay on port %d\n", a.http_port);
    }
    FILE* csv = nullptr;
    if (!a.csv.empty()) {
        csv = std::fopen(a.csv.c_str(), "w");
        if (!csv) throw std::runtime_error("cannot write " + a.csv);
        std::fprintf(csv, "t,face,ear_l,ear_r,ear,state,closed_s,alarm,perclos,det_ran,det_n,det_score,"
                          "bs_blink_l,bs_blink_r,bs_jaw,bs_look_down_l,bs_look_down_r,bs_look_up_l,bs_look_up_r,"
                          "bs_look_in_l,bs_look_in_r,bs_look_out_l,bs_look_out_r,head_yaw,head_pitch,head_roll,"
                          "gaze_yaw,gaze_pitch,gaze_eye,glasses,sunglasses,mask,seq,mesh_seq,face_seq,attr_seq,"
                          "present,calibrated,zone,off_road_s,distract_alarm,alert,glasses_on,sunglasses_on,mask_on,"
                          "blinks,microsleeps,eye_note,head_yaw_raw,head_pitch_raw,gaze_yaw_raw,gaze_pitch_raw,"
                          "adas_yaw,adas_pitch,adas_yaw_raw,adas_pitch_raw,adas_seq,"
                          "bs_gaze_yaw,bs_gaze_pitch,bs_gaze_yaw_raw,bs_gaze_pitch_raw,"
                          "track_ok,pose_ok,bs_gaze_ok,adas_ok,gaze_src,det_dist,det_scale,reseeded,ear_blink\n");
    }
    // Per-frame stage times (ms after the frame was ready, unless noted): enough to follow any
    // frame from decode to display. Model columns are empty when that model did not run on it.
    // decode / rgb (capture thread, before "ready") and judge (inputs -> judged) are durations.
    FILE* timing = nullptr;
    if (!a.timing.empty()) {
        timing = std::fopen(a.timing.c_str(), "w");
        if (!timing) throw std::runtime_error("cannot write " + a.timing);
        std::fprintf(timing, "seq,t,decode,rgb,track_posted,track_start,track_queue,det_pre,det_infer,det_post,lm_pre,lm_infer,lm_post,track_done,"
                             "face_seq,face_queue,bs_pre,bs_infer,bs_post,pnp_gaze,adas_pre,adas_infer,adas_post,face_done,"
                             "attr_seq,attr_queue,attr_pre,attr_infer,attr_post,attr_done,main_recv,inputs,judge,judged,shown\n");
    }
    // End to end, from the frame being ready (decoded): landmarks published, judgement made, shown.
    // For a webcam add the ~7 ms MJPEG decode before "ready"; files in lockstep also count the
    // time a decoded frame waits for the previous one, so these are meaningful live / --realtime.
    LatencySeries e2e_lm, e2e_judged, e2e_shown, age_face, age_attr;
    LatencySeries lat_decode, lat_rgb, lat_judge, lat_output;  // capture-thread work; judgement; drawing + output
    if (a.display) cv::namedWindow("dms", cv::WINDOW_AUTOSIZE);
    bool show_debug = a.debug, show_perf = a.perf;

    Frame frame;
    double fps = 0, last_log = -1, lat_ema = 0, first_t = 0, last_t = 0;
    long frames = 0, last_seq = -1, face_checked = 0, face_missed = 0;
    long gate_frames = 0, gate_track = 0, gate_pose = 0, gate_bs = 0, gate_adas = 0, gate_ear = 0;  // rejections
    long gaze_src_n[2] = {0, 0}, gaze_src_switches = 0;  // judged gaze from blendshape / adas
    int last_gaze_src = -1;
    const double wall0 = now_s();
    double prev_wall = wall0;

    // Live input below kLowFps for kLowFpsHoldS (after a settling time): warn on screen.
    constexpr double kLowFps = 25, kLowFpsHoldS = 3;
    double low_fps_since = -1;
    double calib_restart_t = -10;
    bool calib_ready = false;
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
                if (cap.done() && ++idle_after_done > 3) break;  // let the last jobs finish
                continue;
            }
        }
        if (!tr || tr->seq <= last_seq) continue;
        // Show each tracked frame once, on that frame's own image.
        last_seq = tr->seq;
        const double recv_wall = now_s();
        TrackResult& r = tr->value;
        const double t = tr->frame_t;
        if (frames == 0) first_t = t;
        last_t = t;
        cv::Mat& bgr = r.frame.bgr;
        // Results of this very frame only. The landmarks are (mesh_fresh), unless the face was lost
        // and the last mesh is held for drawing; head pose / gaze / eye choice come from the CPU
        // stage a few ms later, so it gets a short deadline. A result from another frame is not
        // used at all: that frame is judged without it (the judgement holds its state over short
        // gaps) and counted as a miss. face_attrib is the exception: 2 Hz, a slow signal, judged
        // while younger than attrib_max_age_s.
        const bool mesh_fresh = r.mesh && r.mesh_seq == r.frame.seq;
        const auto fs = mesh_fresh ? pipe.wait_face(r.frame.seq, kFaceWaitS) : std::nullopt;
        const bool face_ok = fs && fs->seq == r.frame.seq;
        const auto at = pipe.attrib();
        const double inputs_wall = now_s();  // every model result for this frame in hand; judgement starts
        const FaceState face = face_ok ? fs->value : FaceState{};
        const std::optional<FaceAttrib> attrib = at ? std::optional<FaceAttrib>(at->value.attrib) : std::nullopt;
        const double lat_ms = (tr->done_wall - r.frame.wall) * 1e3;  // frame ready -> landmarks published
        lat_ema = frames == 0 ? lat_ms : 0.9 * lat_ema + 0.1 * lat_ms;
        if (mesh_fresh) {
            ++face_checked;
            if (!face_ok) ++face_missed;
        }

        std::optional<std::array<float, 2>> ear;
        if (r.mesh) ear = eye_aspect_ratio(*r.mesh);
        DmsInput din;
        din.t = t;
        din.face = r.mesh.has_value();
        // A held mesh gives no EAR (the eye state's own grace covers the gap).
        if (!mesh_fresh) ear.reset();
        // A mesh or head pose that jumped against the track gives no EAR; neither do two eyes
        // that disagree a lot while both are used (one of them misread; a wink is rare).
        bool ear_asym = false;
        if (ear && face_ok && (!face.track_ok || !face.pose_ok)) ear.reset();
        if (ear && face_ok && face.eye_use == EyeUse::BOTH && cfg.gate_ear_asym > 0 &&
            std::abs((*ear)[0] - (*ear)[1]) > cfg.gate_ear_asym) {
            ear.reset();
            ear_asym = true;
        }
        if (face_ok) {
            gate_frames += 1;
            gate_track += !face.track_ok;
            gate_pose += face.track_ok && !face.pose_ok;
            gate_bs += !face.bs_gaze_ok;
            gate_adas += !face.adas_ok;
            gate_ear += ear_asym;
        }
        // Blinks are counted on the EAR before the median: a quick blink may bottom out in one frame.
        const std::optional<std::array<float, 2>> ear_raw = ear;
        // Per-eye median of the last frames: a one-frame lid misread does not reach the eye state.
        {
            const auto l = ear_med[0].update(t, ear ? std::optional<float>((*ear)[0]) : std::nullopt);
            const auto r = ear_med[1].update(t, ear ? std::optional<float>((*ear)[1]) : std::nullopt);
            if (ear) ear = std::array<float, 2>{*l, *r};
        }
        // EAR of the eyes this frame's head yaw allows (the far eye is foreshortened when turned);
        // without this frame's head pose the choice is unknown, so no EAR either.
        auto used = [&](const std::optional<std::array<float, 2>>& e) -> std::optional<float> {
            if (!e || !face_ok) return std::nullopt;
            switch (face.eye_use) {
                case EyeUse::BOTH: return ((*e)[0] + (*e)[1]) / 2;
                case EyeUse::IMG_LEFT: return (*e)[0];
                case EyeUse::IMG_RIGHT: return (*e)[1];
                case EyeUse::NONE: break;
            }
            return std::nullopt;
        };
        din.ear = used(ear);
        // Blinks only with both eyes in use: switching to one eye steps the EAR, which reads as a dip.
        if (face_ok && face.eye_use == EyeUse::BOTH) din.ear_blink = used(ear_raw);
        if (face.gaze && (!fused || face.gaze_src == 1)) din.gaze = Angles{face.gaze->yaw, face.gaze->pitch};
        if (fused && face.bs_gaze) din.gaze_alt = Angles{face.bs_gaze->yaw, face.bs_gaze->pitch};
        if (face.pose) din.head = Angles{face.pose->yaw, face.pose->pitch};
        if (attrib && t - at->frame_t <= cfg.attrib_max_age_s)
            din.attrib = AccessoryProbs{attrib->glasses, attrib->sunglasses, attrib->mask};
        for (const auto& e : dms.update(din))
            std::printf("EVENT t=%.2f %s %s\n", e.t, to_string(e.alert), e.on ? "on" : "off");
        // Which estimate the judged gaze came from: -1 none, 0 blendshape, 1 adas.
        const int gaze_src = fused ? static_cast<int>(dms.gaze_used()) : face_ok ? face.gaze_src : -1;
        {
            DebugSample ds;
            ds.t = t;
            ds.ear = ear;
            ds.ear_used = din.ear;
            ds.raw_closed = dms.eyes().raw_closed();
            ds.state = dms.eyes().state();
            const Baseline& b = dms.baseline();
            ds.calibrated = b.ready();
            auto rel = [&](std::optional<Angles> a, Angles o) {
                return a && b.ready() ? std::optional<Angles>(Angles{a->yaw - o.yaw, a->pitch - o.pitch}) : a;
            };
            ds.gaze = rel(din.gaze, b.gaze());
            ds.gaze_alt = fused && (!b.ready() || b.has_gaze2()) ? rel(din.gaze_alt, b.gaze2()) : std::nullopt;
            ds.head = rel(din.head, b.head());
            ds.judged = dms.gaze_rel();
            ds.gaze_held = dms.eyes().state() == EyeState::CLOSED && dms.eye_note() == DmsMonitor::EyeNote::NONE;
            debug_trace.add(ds);
        }
        if (gaze_src >= 0) {
            ++gaze_src_n[gaze_src];
            if (last_gaze_src >= 0 && gaze_src != last_gaze_src) ++gaze_src_switches;
            last_gaze_src = gaze_src;
        }
        {
            const Baseline& b = dms.baseline();
            // Once per episode: while the head keeps moving it restarts on every frame.
            if (b.last_restart_t() >= 0 && b.last_restart_t() - calib_restart_t > 1.0)
                std::printf("CALIB t=%.2f starting over (%s)\n", b.last_restart_t(), to_string(b.last_restart()));
            if (b.last_restart_t() != calib_restart_t) calib_restart_t = b.last_restart_t();
            if (b.ready() != calib_ready && b.ready())
                std::printf("CALIB t=%.2f done: head yaw %+.1f pitch %+.1f, gaze yaw %+.1f pitch %+.1f\n", b.ready_t(), b.head().yaw,
                            b.head().pitch, b.gaze().yaw, b.gaze().pitch);
            calib_ready = b.ready();
        }
        const double judged_wall = now_s();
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
            if (face.gaze) std::fprintf(csv, "%.2f,%.2f,", face.raw_gaze_yaw, face.raw_gaze_pitch);
            else std::fprintf(csv, ",,");
            // Second gaze (eye images); held between its runs, adas_seq = the frame it came from.
            if (face.adas)
                std::fprintf(csv, "%.2f,%.2f,%.2f,%.2f,%ld,", face.adas->yaw, face.adas->pitch, face.raw_adas_yaw,
                             face.raw_adas_pitch, face.adas_seq);
            else std::fprintf(csv, ",,,,,");
            // gaze_* above is the judged one (models/gaze_source); the blendshape one is always here.
            if (face.bs_gaze)
                std::fprintf(csv, "%.2f,%.2f,%.2f,%.2f,", face.bs_gaze->yaw, face.bs_gaze->pitch, face.raw_bs_gaze_yaw,
                             face.raw_bs_gaze_pitch);
            else std::fprintf(csv, ",,,,");
            // Plausibility flags of this frame's values (empty: no CPU-stage result for it).
            if (face_ok)
                std::fprintf(csv, "%d,%d,%d,%d,%d,", face.track_ok, face.pose_ok, face.bs_gaze_ok, face.adas_ok, gaze_src);
            else std::fprintf(csv, ",,,,,");
            // Detector re-check while tracking: chosen face vs the tracked mesh.
            if (r.det_dist >= 0) std::fprintf(csv, "%.3f,%.3f,%d,", r.det_dist, r.det_scale, r.reseeded);
            else std::fprintf(csv, ",,,");
            if (din.ear_blink) std::fprintf(csv, "%.4f\n", *din.ear_blink);
            else std::fprintf(csv, "\n");
        }

        const double wall = now_s();
        const double dt = wall - prev_wall;
        prev_wall = wall;
        if (dt > 0) fps = fps == 0 ? 1 / dt : 0.9 * fps + 0.1 / dt;
        if (!src->is_live() || t - first_t < kLowFpsHoldS || fps >= kLowFps) low_fps_since = -1;
        else if (low_fps_since < 0) low_fps_since = t;
        const bool low_fps = low_fps_since >= 0 && t - low_fps_since >= kLowFpsHoldS;
        const auto stats = pipe.stats();

        if (a.display || !a.out.empty() || http) {
            FrameView v;
            v.t = t;
            v.display_fps = fps;
            v.e2e_ms = lat_ema;
            v.dropped = cap.dropped();
            v.face_missed = face_missed;
            v.low_fps = low_fps ? fps : 0;
            v.debug = show_debug;
            v.perf = show_perf;
            v.mirror = cfg.display_mirror != 0;
            v.det = r.det;
            v.det_fresh = r.det_ran;
            v.roi = r.roi;
            v.mesh = r.mesh;
            v.ear = ear;
            v.attrib = attrib;
            v.blend = face.blend;
            v.pose = face.pose;
            // The arrow shows the estimate the judgement used (fused: blendshape while adas is off),
            // carried over short gaps and faded out (DisplayGaze); hidden with the eyes closed.
            {
                const std::optional<FusedGaze> live =
                    fused && dms.gaze_used() == GazeSelector::Source::BLENDSHAPE ? face.bs_gaze : face.gaze;
                const bool closed = dms.eyes().state() == EyeState::CLOSED && dms.eye_note() == DmsMonitor::EyeNote::NONE;
                const auto shown = display_gaze.update(
                    t, live ? std::optional<Angles>(Angles{live->yaw, live->pitch}) : std::nullopt, live ? live->origin.x : 0,
                    live ? live->origin.y : 0, closed || !dms.present());
                if (shown) {
                    FusedGaze g = live ? *live : FusedGaze{};
                    g.valid = true;
                    g.yaw = shown->gaze.yaw;
                    g.pitch = shown->gaze.pitch;
                    g.origin = {shown->x, shown->y};
                    const float d2r = static_cast<float>(M_PI / 180);
                    cv::Vec3f d(std::tan(g.yaw * d2r), -std::tan(g.pitch * d2r), -1.f);
                    d /= static_cast<float>(cv::norm(d));
                    g.dir2d = {d[0], d[1]};
                    v.gaze = g;
                    v.gaze_strength = shown->strength;
                }
            }
            v.adas = face.adas;
            v.bs_gaze = face.bs_gaze;
            v.dms = &dms;
            v.stats = &stats;
            v.trace = &debug_trace;
            v.fused = fused;
            {
                TraceScope ts(&trace, "main", "overlay", r.frame.seq);
                draw_overlay(bgr, v);
            }
            if (recorder) {
                TraceScope ts(&trace, "main", "record", r.frame.seq);  // copy only; encoding is on its own thread
                recorder->push(bgr);
            }
            if (http) http->push(bgr);  // copy only; encoding and sending are on the server's thread
            int key = -1;
            if (a.display) {
                TraceScope ts(&trace, "main", "display", r.frame.seq);
                cv::imshow("dms", bgr);
                key = cv::waitKey(1);
                if (key >= 0) key &= 0xff;
            }
            if (http && key < 0) key = http->poll_key();
            if (key == 27 || key == 'q') break;
            if (key == 'd') show_debug = !show_debug;
            if (key == 'p') show_perf = !show_perf;
            if (key == 'c') dms.recalibrate();
        }

        const double shown_wall = now_s();
        const double ready = r.frame.wall;
        e2e_lm.add((r.job.done - ready) * 1e3);
        e2e_judged.add((judged_wall - ready) * 1e3);
        e2e_shown.add((shown_wall - ready) * 1e3);
        if (r.frame.decode_ms >= 0) lat_decode.add(r.frame.decode_ms);
        lat_rgb.add(r.frame.rgb_ms);
        lat_judge.add((judged_wall - inputs_wall) * 1e3);
        lat_output.add((shown_wall - judged_wall) * 1e3);
        // Result age at judgement: how old the input frame of each sample-and-held result is.
        if (fs) age_face.add((judged_wall - fs->frame_wall) * 1e3);
        if (at) age_attr.add((judged_wall - at->frame_wall) * 1e3);

        if (timing) {
            auto ms = [&](double w) { return (w - ready) * 1e3; };
            auto stage = [&](const std::optional<StageTimes>& st) {
                if (st) std::fprintf(timing, "%.3f,%.3f,%.3f,", st->pre_ms, st->infer_ms, st->post_ms);
                else std::fprintf(timing, ",,,");
            };
            std::fprintf(timing, "%ld,%.4f,", r.frame.seq, t);
            if (r.frame.decode_ms >= 0) std::fprintf(timing, "%.3f,", r.frame.decode_ms);
            else std::fprintf(timing, ",");
            std::fprintf(timing, "%.3f,%.3f,%.3f,%.3f,", r.frame.rgb_ms, ms(r.job.posted), ms(r.job.start), r.job.queue_ms());
            stage(r.det_times);
            stage(r.lm_times);
            std::fprintf(timing, "%.3f,", ms(r.job.done));
            // CPU-stage and face_attrib columns only when their result is for this frame.
            if (fs && fs->seq == r.frame.seq) {
                std::fprintf(timing, "%ld,%.3f,", fs->seq, face.job.queue_ms());
                stage(face.bs_times);
                std::fprintf(timing, "%.3f,", face.pnp_gaze_ms);
                stage(face.adas_times);
                std::fprintf(timing, "%.3f,", ms(face.job.done));
            } else {
                std::fprintf(timing, ",,,,,,,,,,");
            }
            if (at && at->seq == r.frame.seq) {
                const auto& ar = at->value;
                std::fprintf(timing, "%ld,%.3f,%.3f,%.3f,%.3f,%.3f,", at->seq, ar.job.queue_ms(), ar.times.pre_ms,
                             ar.times.infer_ms, ar.times.post_ms, ms(ar.job.done));
            } else {
                std::fprintf(timing, ",,,,,,");
            }
            std::fprintf(timing, "%.3f,%.3f,%.3f,%.3f,%.3f\n", ms(recv_wall), ms(inputs_wall), (judged_wall - inputs_wall) * 1e3,
                         ms(judged_wall), ms(shown_wall));
        }

        if (t - last_log >= 1.0) {
            last_log = t;
            std::printf("t=%6.1f %4.1ffps drop %ld miss %ld | e2e p50/p99 lm %.1f/%.1f judged %.1f/%.1f shown %.1f/%.1f ms"
                        " | age face %.0f attr %.0f ms |",
                        t, fps, cap.dropped(), face_missed, e2e_lm.window_pct(50), e2e_lm.window_pct(99),
                        e2e_judged.window_pct(50), e2e_judged.window_pct(99), e2e_shown.window_pct(50), e2e_shown.window_pct(99),
                        age_face.window_pct(50), age_attr.window_pct(50));
            for (const auto& s : stats)
                if (s.runs)
                    std::printf(" %s %.0fHz %.1f/%.1f q%.1f", s.name.c_str(), s.measured_hz(t), s.total.window_pct(50),
                                s.total.window_pct(99), s.queue.window_pct(50));
            std::printf(" | %s %s %s %s\n", dms.present() ? "PRESENT" : "ABSENT", to_string(eyes.state()),
                        to_string(dms.distraction().zone()), to_string(dms.alerts().shown()));
        }
        ++frames;
    }

    cap.stop();
    if (recorder) {
        const long skipped = recorder->skipped();
        recorder.reset();  // flush
        std::printf("recorded %s (%ld frames skipped while encoding)\n", a.out.c_str(), skipped);
    }
    if (http) std::printf("http: %ld frames sent, %ld skipped while encoding\n", http->sent(), http->skipped());
    http.reset();
    if (csv) std::fclose(csv);
    if (!a.record.empty()) std::printf("raw recording %s: %ld frames\n", a.record.c_str(), cap.source().recorded());
    const double wall = now_s() - wall0;
    std::printf("done: %ld frames shown in %.1fs (%.1f fps), captured %ld (%.1f fps), dropped %ld (replaced before the track stage took them)\n",
                frames, wall, frames / wall, cap.captured(), cap.captured() / wall, cap.dropped());
    // A frame can be tracked and still not judged: this thread found a newer track result
    // already published (it was busy drawing / encoding). The judgement runs on timestamps, so
    // that only thins it out.
    long tracked = 0;
    for (const auto& s : pipe.stats())
        if (s.name == "landmark") tracked = s.runs;
    std::printf("  judged %ld of %ld tracked frames\n", frames, tracked);
    std::printf("  head pose / gaze from the same frame: %ld/%ld frames (others judged without them)\n",
                face_checked - face_missed, face_checked);
    std::printf("  rejected as implausible (of %ld): mesh %ld, head pose %ld, blendshape gaze %ld, adas gaze %ld,"
                " EAR (eyes disagree) %ld\n",
                gate_frames, gate_track, gate_pose, gate_bs, gate_adas, gate_ear);
    std::printf("  judged gaze (%s): blendshape %ld, adas %ld frames, %ld switches\n", cfg.gaze_source.c_str(),
                gaze_src_n[0], gaze_src_n[1], gaze_src_switches);
    std::printf("  track: found again %ld times, restarted from a detector re-check %ld times\n", pipe.reacquired(),
                pipe.reseeds());
    std::printf("  face_attrib moved off a detector re-check frame: %ld times\n", pipe.attr_deferred());
    if (timing) std::fclose(timing);

    // Run summary: whole-run percentiles per model and stage, then end to end.
    const auto final_stats = pipe.stats();
    const double span_s = frames > 1 ? std::max(1e-6, last_t - first_t) : 1.0;
    FILE* sf = a.stats.empty() ? nullptr : std::fopen(a.stats.c_str(), "w");
    if (!a.stats.empty() && !sf) std::fprintf(stderr, "cannot write %s\n", a.stats.c_str());
    if (sf) std::fprintf(sf, "metric,device,runs,skipped,hz,stage,p50,p95,p99,mean\n");
    auto cell = [](const LatencySeries& v) {
        char b[48];
        std::snprintf(b, sizeof(b), "%5.2f/%5.2f/%5.2f", v.run_pct(50), v.run_pct(95), v.run_pct(99));
        return std::string(b);
    };
    std::printf("\nlatency, whole run, ms p50/p95/p99\n");
    std::printf("  %-12s %-7s %5s %5s %5s  %-17s %-17s %-17s %-17s %-17s\n", "model", "device", "runs", "skip", "Hz", "queue", "pre",
                "infer", "post", "total");
    for (const auto& s : final_stats) {
        if (!s.runs) continue;
        const double hz = static_cast<double>(s.runs) / span_s;
        std::printf("  %-12s %-7s %5ld %5ld %5.1f  %-17s %-17s %-17s %-17s %-17s\n", s.name.c_str(), s.device.c_str(), s.runs,
                    s.skipped, hz, cell(s.queue).c_str(), cell(s.pre).c_str(), cell(s.infer).c_str(), cell(s.post).c_str(),
                    cell(s.total).c_str());
        if (sf)
            for (const auto& [stage, v] : {std::pair<const char*, const LatencySeries*>{"queue", &s.queue}, {"pre", &s.pre},
                                           {"infer", &s.infer}, {"post", &s.post}, {"total", &s.total}})
                std::fprintf(sf, "%s,%s,%ld,%ld,%.2f,%s,%.3f,%.3f,%.3f,%.3f\n", s.name.c_str(), s.device.c_str(), s.runs, s.skipped,
                             hz, stage, v->run_pct(50), v->run_pct(95), v->run_pct(99), v->run_mean());
    }
    for (const auto& [name, v] : {std::pair<const char*, const LatencySeries*>{"decode", &lat_decode}, {"bgr->rgb", &lat_rgb},
                                  {"judge (cpu)", &lat_judge}, {"draw + output", &lat_output}, {"frame->landmarks", &e2e_lm},
                                  {"frame->judged", &e2e_judged}, {"frame->shown", &e2e_shown},
                                  {"age face (judged)", &age_face}, {"age attrib (judged)", &age_attr}}) {
        std::printf("  %-20s %s\n", name, cell(*v).c_str());
        if (sf)
            std::fprintf(sf, "%s,,%zu,,,,%.3f,%.3f,%.3f,%.3f\n", name, v->count(), v->run_pct(50), v->run_pct(95), v->run_pct(99),
                         v->run_mean());
    }
    if (sf) {
        std::fclose(sf);
        std::printf("stats: %s\n", a.stats.c_str());
    }
    if (trace.enabled()) {
        trace.write_json(a.trace);
        std::printf("trace: %s\n", a.trace.c_str());
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
