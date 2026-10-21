#pragma once

#include <string>
#include <variant>
#include <vector>

#include "dms/dms_monitor.h"
#include "dms/eye_select.h"
#include "dms/one_euro.h"
#include "io/frame_source.h"

namespace dms {

// Everything that changes behaviour without a rebuild: model files and devices, rates, thread
// placement, judgement thresholds, filter parameters. Precedence: built-in defaults below <
// config file (YAML) < command line (--det-dev ..., --set path=value).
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
    ModelSpec face_attrib{"face_attrib_net_w8a8.tflite", "htp", 2};  // accessories rarely change

    CameraControls camera;       // usb webcam: fixed exposure / gain / white balance / focus

    std::string layout = "big";  // big | none
    int realtime_priority = 1;   // SCHED_FIFO for capture and workers when allowed (0 = off)
    std::string cache_dir = "cache";

    float landmark_min_score = 0.5f;  // landmark presence below this = tracking lost
    double mesh_hold_s = 0.3;         // keep the last mesh this long after losing the face
    EyeSelectConfig eye_select;
    OneEuroConfig filter_head{0.5, 0.03}, filter_gaze{0.5, 0.01};

    DmsConfig dms;
    double face_max_age_s = 0.2;    // head pose / gaze older than this are not judged
    double attrib_max_age_s = 1.5;  // face_attrib result age limit
};

// One settable value: its path in the file ("eyes/alarm_s") and where it lives.
struct ConfigEntry {
    std::string path;
    std::variant<double*, float*, int*, std::string*> ref;
};
std::vector<ConfigEntry> config_entries(AppConfig& c);

// Reads `path` over `c` (keys missing from the file keep their value). Unknown keys are returned
// as warnings, so a typo does not silently fall back to the default.
std::vector<std::string> load_config(const std::string& path, AppConfig& c);
// "path=value" for one entry (the --set option).
void set_config_value(AppConfig& c, const std::string& assignment);
// The effective configuration as YAML, readable by load_config.
std::string dump_config(AppConfig c);

}  // namespace dms
