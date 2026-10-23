#pragma once

#include <atomic>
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
#include "dms/gate.h"
#include "dms/one_euro.h"
#include "orch/affinity.h"
#include "orch/mailbox.h"
#include "orch/model_stat.h"
#include "orch/trace.h"
#include "orch/worker.h"

namespace dms {

// Per-frame plausibility limits (dms/gate.h): how far this frame's value may be from the track's
// constant-velocity prediction.
struct GateSettings {
    bool on = true;
    float face_shift = 0.3f;  // face center, fraction of the face size
    float face_scale = 0.2f;  // face size, relative change
    float head_deg = 15.f;    // head yaw / pitch / roll
    float gaze_deg = 25.f;    // each gaze estimate (raw)
    GateConfig gate;
};

struct PipelineConfig {
    std::string det_model, lm_model, bs_model, attr_model, adas_model;  // full paths; empty bs/attr/adas = off
    Device det_dev = Device::GPU, lm_dev = Device::GPU, bs_dev = Device::CPU, attr_dev = Device::HTP, adas_dev = Device::GPU;
    double det_hz = 5, bs_hz = 30, attr_hz = 10, adas_hz = 30;
    // Which gaze the judgement gets (FaceState::gaze). ADAS: the adas gaze of this mesh; none when
    // it did not run on it (no switching between the two, their offsets differ), the blendshape
    // head-only gaze when the head is turned too far for the eyes (EyeUse::NONE). (fused is
    // ADAS here: the judgement picks between `gaze` and `bs_gaze`, see dms/gaze_select.h.)
    enum class GazeSource { BLENDSHAPE, ADAS } gaze_source = GazeSource::BLENDSHAPE;
    double lm_hz = 30;  // nominal (= source fps), only for the stats panel
    // true : every submitted frame runs to completion before submit() returns (files: same
    //        result on every run). Devices still overlap inside a frame.
    // false: the track stage takes the newest frame itself whenever it is free (start_pull);
    //        later stages are skipped when their worker is busy (live camera).
    bool lockstep = false;
    // Thread placement per worker ("CPU", "GPU", "NPU"), applied before the models load so the
    // threads a delegate starts (XNNPACK pool, ...) inherit it.
    std::map<std::string, Placement> placement;

    float landmark_min_score = 0.5f;  // landmark presence below this = tracking lost
    double mesh_hold_s = 0.3;         // keep showing the last mesh this long after losing the face
    // Detector re-check while tracking: the chosen face against the tracked mesh. Center distance
    // (in detector-box sizes) above reseed_dist, or mesh / box size outside the scale range,
    // means the track drifted: restart it from the detection.
    float reseed_dist = 0.5f, reseed_scale_lo = 0.8f, reseed_scale_hi = 1.8f;
    // Finding the face again: the detection nearest the last track (within 1 box size, if the
    // track was seen in the last assoc_max_age_s), not the largest one (a passenger).
    double assoc_max_age_s = 2.0;
    EyeSelectConfig eye_select;
    // Tuned on my_video / my_video2 (frame-to-frame jitter vs lag during head turns):
    // head -71..-86% jitter at 33-50 ms lag, gaze -69..-79% at 33-50 ms (tools/euro_tune.py).
    OneEuroConfig filter_head{0.5, 0.03}, filter_gaze{0.5, 0.01};
    GateSettings gate;
};

// When a job was handed to its worker, started and finished (steady-clock seconds).
struct JobTiming {
    double posted = 0, start = 0, done = 0;
    double queue_ms() const { return (start - posted) * 1e3; }
};

// Landmark-worker output, one per processed frame.
struct TrackResult {
    Frame frame;
    std::optional<FaceDet> det;  // latest detection (held between detector runs)
    bool det_ran = false;
    int det_n = 0;
    std::optional<Roi> roi;       // crop for the next frame's landmark run (unset = lost)
    std::optional<FaceMesh> mesh;
    long mesh_seq = -1;           // frame the mesh came from (older than frame.seq while held)
    JobTiming job;
    std::optional<StageTimes> det_times, lm_times;  // set when that model ran on this frame
    // Detector re-check while tracking (det_ran with a mesh): chosen face vs the tracked mesh.
    float det_dist = -1, det_scale = -1;  // -1 = not checked
    bool reseeded = false;                // the track was restarted from the detection
};

// CPU-stage output: everything computed from one mesh. pose / gaze angles are One Euro
// filtered (the head-pose axes drawn on the image stay raw); raw_* keep the unfiltered values.
struct FaceState {
    std::optional<Blendshapes> blend;  // held between blendshape runs
    long blend_seq = -1;               // frame the blendshapes came from (gaze only when = this mesh's)
    std::optional<HeadPose> pose;
    std::optional<FusedGaze> gaze;     // the one judged on (PipelineConfig::gaze_source)
    std::optional<FusedGaze> bs_gaze;  // blendshape eyeLook + head pose, filtered
    float raw_bs_gaze_yaw = 0, raw_bs_gaze_pitch = 0;
    EyeUse eye_use = EyeUse::BOTH;  // which eyes this frame's head yaw allows (EAR and eyeLook)
    float raw_head_yaw = 0, raw_head_pitch = 0, raw_gaze_yaw = 0, raw_gaze_pitch = 0;
    // Gaze from the eye images (gaze-estimation-adas-0002), held between runs like `blend`.
    std::optional<AdasGaze> adas;  // One Euro filtered (same settings as `gaze`)
    long adas_seq = -1;            // frame it came from
    float raw_adas_yaw = 0, raw_adas_pitch = 0;
    // Plausibility of this frame's values (GateSettings); false = left out of the judgement.
    // track_ok false (the mesh jumped) also clears pose_ok; each gaze is checked on its own.
    bool track_ok = true, pose_ok = true, bs_gaze_ok = true, adas_ok = true;
    int gaze_src = -1;  // which estimate `gaze` came from: -1 none, 0 blendshape, 1 adas
    JobTiming job;
    std::optional<StageTimes> bs_times;    // set when blendshapes ran on this mesh
    std::optional<StageTimes> adas_times;  // set when adas gaze ran on this mesh
    double pnp_gaze_ms = 0;                // PnP + eye selection + gaze fusion + filters
};

struct AttribResult {
    FaceAttrib attrib;
    StageTimes times;
    JobTiming job;
};

// Device workers and the per-frame flow between them:
//
//   frame -> [landmark worker] BlazeFace (only when lost) -> landmark -> BlazeFace re-check
//                         |                                (det_hz) -> track mailbox
//                         |   '-> [CPU worker] blendshape (bs_hz) -> PnP -> gaze -> adas gaze
//                         |                    (adas_hz, eye crops + PnP pose)    -> face mailbox
//                         '-> [attr worker] face_attrib (attr_hz), on the ROI predicted from the
//                             previous mesh, in parallel with landmark       -> attrib mailbox
//
// Landmark comes first on its worker: the detector re-check while tracking runs after it, so it
// delays neither the landmarks nor the CPU stage. A stage that is due while its worker is still
// busy is skipped (counted in ModelStat::skipped) and tried again on the next frame.
//
// Each model lives on the worker of its device (CPU / GPU + QNN_GPU / NPU). When a stage needs a
// model on another worker it hands the call to that worker and waits.
class Pipeline {
public:
    Pipeline(const PipelineConfig& cfg, Trace* trace);
    ~Pipeline();

    // Lockstep (files): run one frame through every stage; returns when all of them are done.
    void submit(const Frame& f);
    // Live: the track stage pulls frames. `take` hands over the newest waiting frame (never
    // blocks); frame_ready() is called whenever one arrives. Whenever the track stage finishes a
    // frame it takes the next one at once, so a frame that arrives while it is busy waits in the
    // source's one-frame slot (replaced if a newer one comes) instead of being turned away.
    void start_pull(std::function<bool(Frame&)> take);
    void frame_ready();
    void stop_pull();  // no more take() calls once this returns
    // Wait (at most timeout_s) until the track / face result for `seq` or a later one is published.
    std::optional<Stamped<TrackResult>> wait_track(long seq, double timeout_s);
    std::optional<Stamped<FaceState>> wait_face(long seq, double timeout_s);

    std::optional<Stamped<TrackResult>> track() const { return track_.get(); }
    std::optional<Stamped<FaceState>> face() const { return face_.get(); }
    std::optional<Stamped<AttribResult>> attrib() const { return attrib_.get(); }

    std::vector<ModelStat> stats() const;
    long reseeds() const { return reseeds_.load(); }        // track restarted from a re-check
    long reacquired() const { return reacquired_.load(); }  // face found again after losing it
    long attr_deferred() const { return attr_deferred_.load(); }  // face_attrib moved off a re-check frame
    std::string describe() const;

private:
    enum Slot { DET, LM, BS, ATTR, ADAS, NSLOTS };

    Worker& worker_for(Device d);
    bool due(Slot s, double t) const;
    void record(Slot s, double t, const StageTimes& st, double queue_ms);
    void publish_track(TrackResult r, const Frame& f);
    void run_track(const Frame& f, double posted);                    // landmark worker
    void pull_track();                                                // landmark worker
    void detect(const Frame& f, TrackResult& r);                      // landmark worker
    // rgb: the mesh's frame (adas eye crops); shares the pixels, no copy.
    void run_face(std::optional<FaceMesh> mesh, Stamp from, cv::Mat rgb, double posted);  // CPU worker
    void run_attrib(Roi face, const Frame& f, double posted);         // attr worker
    // post (lockstep) or try_post (live); a refused job counts as a skip for `slot`.
    bool dispatch(Worker& w, Slot slot, std::function<void()> job);

    PipelineConfig cfg_;
    Trace* trace_;
    std::map<std::string, std::unique_ptr<Worker>> workers_;
    Worker *det_w_, *lm_w_, *cpu_w_, *bs_w_ = nullptr, *attr_w_ = nullptr, *adas_w_ = nullptr;

    std::unique_ptr<BlazeFaceDetector> det_;
    std::unique_ptr<FaceLandmarker> lm_;
    std::unique_ptr<FaceBlendshapes> bs_;
    std::unique_ptr<FaceAttribNet> attr_;
    std::unique_ptr<AdasGazeNet> adas_;
    PnPHeadPose pnp_;

    // Tracker state, touched only on the landmark worker.
    std::optional<FaceDet> last_det_;
    std::optional<cv::Rect2f> last_track_box_;  // mesh extent of the last tracked frame
    double last_track_t_ = -1;
    std::atomic<long> reseeds_{0}, reacquired_{0}, attr_deferred_{0};
    std::optional<Roi> roi_;
    std::optional<FaceMesh> mesh_;
    Stamp mesh_from_;            // frame the held mesh came from
    bool face_cleared_ = false;  // CPU stage already told there is no face
    // Held blendshapes and the eye choice, touched only on the CPU worker.
    std::optional<Blendshapes> blend_;
    long blend_seq_ = -1;
    std::optional<AdasGaze> adas_gaze_;
    long adas_seq_ = -1;
    float raw_adas_yaw_ = 0, raw_adas_pitch_ = 0;
    EyeSelector eye_sel_;
    OneEuro f_head_yaw_, f_head_pitch_, f_head_roll_, f_gaze_yaw_, f_gaze_pitch_, f_adas_yaw_, f_adas_pitch_;
    MotionGate<3> g_face_, g_head_;    // face center x / y / log size; head yaw / pitch / roll
    MotionGate<2> g_bs_gaze_, g_adas_;  // raw gaze yaw / pitch

    Mailbox<TrackResult> track_;
    Mailbox<FaceState> face_;
    Mailbox<AttribResult> attrib_;
    std::mutex pub_mu_;  // signals "a mailbox got a new value" to waiters
    std::condition_variable pub_cv_;
    void notify_published();

    std::vector<std::string> load_info_;  // per slot, for describe()
    std::string place_info_;

    mutable std::mutex stats_mu_;
    std::vector<ModelStat> stats_;

    // Live input (start_pull): at most one pull job is queued or running on the landmark worker.
    std::mutex pull_mu_;
    std::function<bool(Frame&)> take_;
    bool pull_scheduled_ = false;
};

}  // namespace dms
