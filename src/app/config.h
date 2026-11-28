#pragma once

#include <string>
#include <variant>
#include <vector>

#include "dms/dms_monitor.h"
#include "dms/eye_select.h"
#include "dms/one_euro.h"
#include "io/frame_source.h"

namespace dms {

// Everything that changes behaviour without a rebuild, in four files by role (config/):
//   camera.yaml   what the demo site needs: exposure, gain, white balance, focus
//   models.yaml   model files, devices, rates, and the thresholds tied to the landmark model
//   runtime.yaml  threads, delegate cache, result ages, filters
//   dms.yaml      judgement: presence, eyes, baseline, distraction, accessories, alerts
// Every key belongs to exactly one file (a key in the wrong file is an error). Experiments swap
// models.yaml for a file under config/experiments/ (--models). Precedence: built-in defaults
// below < files < command line (--det-dev ..., --set path=value).
struct ModelSpec {
    std::string path;    // relative to model_dir unless absolute
    std::string device;  // cpu | gpu | qnn_gpu | htp
    double hz;           // 0 = off (blendshape / face_attrib); landmark runs every frame regardless
};

struct AppConfig {
    std::string model_dir = "models";
    ModelSpec blazeface{"face_detector.tflite", "gpu", 5};
    ModelSpec landmark{"face_landmarks_detector.tflite", "gpu", 0};
    ModelSpec blendshape{"face_blendshapes.tflite", "cpu", 30};
    ModelSpec face_attrib{"quantized/face_attrib_net_w8a8.tflite", "htp", 2};  // accessories rarely change
    // Gaze from the eye crops. Float on the GPU: the int8 NPU file loses ~4.6 deg pitch (median)
    // and int16 activations do not run on v68.
    ModelSpec adas_gaze{"gaze_estimation_adas_0002_float32.tflite", "gpu", 30};
    // Gaze the judgement uses: blendshape (eyeLook + head pose) | adas | fused (adas while the two
    // agree, blendshape while they do not; adas / fused need adas_gaze on).
    std::string gaze_source = "blendshape";

    CameraControls camera;       // usb webcam: fixed exposure / gain / white balance / focus
    int display_mirror = 1;      // show the video mirrored, like a mirror in front of the driver (overlay text stays readable)

    std::string layout = "big";  // big | none
    int realtime_priority = 1;   // SCHED_FIFO for capture and workers when allowed (0 = off)
    std::string cache_dir = "cache";

    float landmark_min_score = 0.5f;  // landmark presence below this = tracking lost
    double mesh_hold_s = 0.3;         // keep the last mesh this long after losing the face
    float reseed_dist = 0.5f, reseed_scale_lo = 0.8f, reseed_scale_hi = 1.8f;  // PipelineConfig
    double assoc_max_age_s = 2.0;
    EyeSelectConfig eye_select;
    OneEuroConfig filter_head{0.5, 0.03}, filter_gaze{0.5, 0.01};
    // Per-frame plausibility against the track (PipelineConfig::gate, dms/gate.h).
    int gate_on = 1;
    float gate_face_shift = 0.3f, gate_face_scale = 0.2f, gate_head_deg = 15.f, gate_gaze_deg = 25.f;
    int gate_accept_after = 3;
    double gate_max_gap_s = 0.3;
    float gate_ear_asym = 0.15f;  // both eyes used and their EARs this far apart: no EAR (0 = off)
    int ear_median_n = 3;         // EAR: median of the last n frames per eye (1 = off)

    DmsConfig dms;
    double attrib_max_age_s = 1.5;  // face_attrib result age limit
};

// One settable value: the file it belongs to ("dms"), its path there ("eyes/alarm_s"), and
// where it lives.
using ConfigRef = std::variant<double*, float*, int*, std::string*>;
struct ConfigEntry {
    std::string file;
    std::string path;
    ConfigRef ref;
};
std::vector<ConfigEntry> config_entries(AppConfig& c);
const std::vector<std::string>& config_files();  // camera, models, runtime, dms

// Reads `path`, the `file` part of the configuration ("camera", ...), over `c`; keys missing
// from it keep their value. A key that belongs to another file throws; unknown keys are
// returned as warnings, so a typo does not silently fall back to the default.
std::vector<std::string> load_config(const std::string& path, const std::string& file, AppConfig& c);
// "path=value" for one entry (the --set option).
void set_config_value(AppConfig& c, const std::string& assignment);
// The effective configuration as YAML: one file's part, or everything ("") with a comment line
// before each file's keys.
std::string dump_config(AppConfig c, const std::string& file = "");

}  // namespace dms
