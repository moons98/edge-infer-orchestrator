#pragma once

#include <condition_variable>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "infer/tflite_model.h"
#include "io/capture.h"
#include "models/face_models.h"
#include "models/head_pose.h"
#include "orch/mailbox.h"
#include "orch/model_stat.h"
#include "orch/trace.h"
#include "orch/worker.h"

namespace dms {

struct PipelineConfig {
    std::string det_model, lm_model, bs_model, attr_model;  // full paths; empty bs/attr = off
    Device det_dev = Device::GPU, lm_dev = Device::GPU, bs_dev = Device::CPU, attr_dev = Device::HTP;
    double det_hz = 5, bs_hz = 30, attr_hz = 10;
    double lm_hz = 30;  // nominal (= source fps), only for the stats panel
    // true : every submitted frame runs to completion before submit() returns (files: same
    //        result on every run). Devices still overlap inside a frame.
    // false: submit() never waits; a frame is skipped when the landmark worker is still busy,
    //        and later stages are skipped when their worker is busy (live camera).
    bool lockstep = false;
};

// Landmark-worker output, one per processed frame.
struct TrackResult {
    Frame frame;
    std::optional<FaceDet> det;  // latest detection (held between detector runs)
    bool det_ran = false;
    int det_n = 0;
    std::optional<Roi> roi;       // crop for the next frame's landmark run (unset = lost)
    std::optional<FaceMesh> mesh;
};

// CPU-stage output: everything computed from one mesh.
struct FaceState {
    std::optional<Blendshapes> blend;  // held between blendshape runs
    std::optional<HeadPose> pose;
    std::optional<FusedGaze> gaze;
};

// Device workers and the per-frame flow between them:
//
//   submit(frame) -> [landmark worker] BlazeFace (lost / det_hz) -> landmark -> track mailbox
//                         |   '-> [CPU worker] blendshape (bs_hz) -> PnP -> gaze -> face mailbox
//                         '-> [attr worker] face_attrib (attr_hz), on the ROI predicted from the
//                             previous mesh, in parallel with landmark       -> attrib mailbox
//
// Each model lives on the worker of its device (CPU / GPU + QNN_GPU / NPU). When a stage needs a
// model on another worker it hands the call to that worker and waits.
class Pipeline {
public:
    Pipeline(const PipelineConfig& cfg, Trace* trace);
    ~Pipeline();

    bool submit(const Frame& f);  // false: dropped (landmark worker busy)
    // Wait until the track result for `seq` (or a later one) is published.
    std::optional<Stamped<TrackResult>> wait_track(long seq, double timeout_s);

    std::optional<Stamped<TrackResult>> track() const { return track_.get(); }
    std::optional<Stamped<FaceState>> face() const { return face_.get(); }
    std::optional<Stamped<FaceAttrib>> attrib() const { return attrib_.get(); }

    std::vector<ModelStat> stats() const;
    long dropped() const;
    std::string describe() const;

private:
    enum Slot { DET, LM, BS, ATTR, NSLOTS };

    Worker& worker_for(Device d);
    bool due(Slot s, double t) const;
    void record(Slot s, double t, double ms);
    void publish_track(TrackResult r, const Frame& f);
    void run_track(const Frame& f);                                  // landmark worker
    void run_face(std::optional<FaceMesh> mesh, const Frame& f);     // CPU worker
    void run_attrib(Roi face, const Frame& f);                       // attr worker
    bool dispatch(Worker& w, std::function<void()> job);             // post or try_post per mode

    PipelineConfig cfg_;
    Trace* trace_;
    std::map<std::string, std::unique_ptr<Worker>> workers_;
    Worker *det_w_, *lm_w_, *cpu_w_, *bs_w_ = nullptr, *attr_w_ = nullptr;

    std::unique_ptr<BlazeFaceDetector> det_;
    std::unique_ptr<FaceLandmarker> lm_;
    std::unique_ptr<FaceBlendshapes> bs_;
    std::unique_ptr<FaceAttribNet> attr_;
    PnPHeadPose pnp_;

    // Tracker state, touched only on the landmark worker.
    std::optional<FaceDet> last_det_;
    std::optional<Roi> roi_;
    std::optional<FaceMesh> mesh_;
    double mesh_t_ = -1;
    // Held blendshapes, touched only on the CPU worker.
    std::optional<Blendshapes> blend_;

    Mailbox<TrackResult> track_;
    Mailbox<FaceState> face_;
    Mailbox<FaceAttrib> attrib_;
    std::mutex track_mu_;
    std::condition_variable track_cv_;

    mutable std::mutex stats_mu_;
    std::vector<ModelStat> stats_;
    long dropped_ = 0;
};

}  // namespace dms
