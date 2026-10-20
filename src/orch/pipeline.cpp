#include "orch/pipeline.h"

#include <chrono>
#include <sstream>

namespace dms {

namespace {

constexpr float kLmScoreMin = 0.5f;  // landmark presence below this = tracking lost
constexpr double kMeshStaleS = 0.3;  // keep showing the last mesh this long after losing the face
// Landmark ROIs are 1.5x the face; face_attrib wants 1.1x around the same center and angle.
constexpr float kAttrRoiScale = 1.1f / 1.5f;

const char* worker_key(Device d) {
    switch (d) {
        case Device::CPU: return "CPU";
        case Device::GPU:
        case Device::QNN_GPU: return "GPU";
        case Device::HTP: return "NPU";
    }
    return "CPU";
}

}  // namespace

Pipeline::Pipeline(const PipelineConfig& cfg, Trace* trace) : cfg_(cfg), trace_(trace) {
    worker_for(Device::CPU);  // the face stage (PnP, gaze) always runs on the CPU worker
    det_w_ = &worker_for(cfg.det_dev);
    lm_w_ = &worker_for(cfg.lm_dev);
    cpu_w_ = &worker_for(Device::CPU);

    // Create each model on the thread that will invoke it.
    det_w_->run_sync([&] { det_ = std::make_unique<BlazeFaceDetector>(cfg.det_model, cfg.det_dev); });
    lm_w_->run_sync([&] { lm_ = std::make_unique<FaceLandmarker>(cfg.lm_model, cfg.lm_dev); });
    if (!cfg.bs_model.empty() && cfg.bs_hz > 0) {
        bs_w_ = &worker_for(cfg.bs_dev);
        bs_w_->run_sync([&] { bs_ = std::make_unique<FaceBlendshapes>(cfg.bs_model, cfg.bs_dev); });
    }
    if (!cfg.attr_model.empty() && cfg.attr_hz > 0) {
        attr_w_ = &worker_for(cfg.attr_dev);
        attr_w_->run_sync([&] { attr_ = std::make_unique<FaceAttribNet>(cfg.attr_model, cfg.attr_dev); });
    }

    stats_.resize(NSLOTS);
    stats_[DET] = {"blazeface", to_string(cfg.det_dev), cfg.det_hz};
    stats_[LM] = {"landmark", to_string(cfg.lm_dev), cfg.lm_hz};
    stats_[BS] = {"blendshape", to_string(cfg.bs_dev), bs_ ? cfg.bs_hz : 0};
    stats_[ATTR] = {"face_attrib", to_string(cfg.attr_dev), attr_ ? cfg.attr_hz : 0};
}

Pipeline::~Pipeline() {
    for (int pass = 0; pass < 2; ++pass)
        for (auto& kv : workers_) kv.second->wait_idle();
    // Release each interpreter (and its delegate) on its own thread.
    det_w_->run_sync([&] { det_.reset(); });
    lm_w_->run_sync([&] { lm_.reset(); });
    if (bs_w_) bs_w_->run_sync([&] { bs_.reset(); });
    if (attr_w_) attr_w_->run_sync([&] { attr_.reset(); });
}

Worker& Pipeline::worker_for(Device d) {
    auto& w = workers_[worker_key(d)];
    if (!w) w = std::make_unique<Worker>(worker_key(d));
    return *w;
}

bool Pipeline::due(Slot s, double t) const {
    std::lock_guard<std::mutex> lk(stats_mu_);
    const ModelStat& st = stats_[s];
    if (st.target_hz <= 0) return false;
    return st.last_run_t < 0 || t - st.last_run_t >= 1.0 / st.target_hz - 1e-3;
}

void Pipeline::record(Slot s, double t, double ms) {
    std::lock_guard<std::mutex> lk(stats_mu_);
    stats_[s].record(t, ms);
}

std::vector<ModelStat> Pipeline::stats() const {
    std::lock_guard<std::mutex> lk(stats_mu_);
    return stats_;
}

long Pipeline::dropped() const {
    std::lock_guard<std::mutex> lk(stats_mu_);
    return dropped_;
}

std::string Pipeline::describe() const {
    std::ostringstream o;
    auto line = [&](const char* model, Device d, const Worker* w) {
        if (w) o << "  " << model << " -> " << w->name() << " worker (" << to_string(d) << ")\n";
    };
    line("blazeface  ", cfg_.det_dev, det_w_);
    line("landmark   ", cfg_.lm_dev, lm_w_);
    line("blendshape ", cfg_.bs_dev, bs_w_);
    line("face_attrib", cfg_.attr_dev, attr_w_);
    o << "  pnp+gaze    -> CPU worker\n";
    o << "  mode: " << (cfg_.lockstep ? "lockstep (every frame, deterministic)" : "live (skip when busy)") << "\n";
    return o.str();
}

bool Pipeline::dispatch(Worker& w, std::function<void()> job) {
    if (cfg_.lockstep) {
        w.post(std::move(job));
        return true;
    }
    return w.try_post(std::move(job));
}

bool Pipeline::submit(const Frame& f) {
    if (cfg_.lockstep) {
        lm_w_->post([this, f] { run_track(f); });
        // The track job fans out to the CPU / attr workers before it finishes, and those may call
        // back into another worker; two passes over all workers covers that depth.
        for (int pass = 0; pass < 2; ++pass)
            for (auto& kv : workers_) kv.second->wait_idle();
        return true;
    }
    if (lm_w_->try_post([this, f] { run_track(f); })) return true;
    std::lock_guard<std::mutex> lk(stats_mu_);
    ++dropped_;
    return false;
}

std::optional<Stamped<TrackResult>> Pipeline::wait_track(long seq, double timeout_s) {
    std::unique_lock<std::mutex> lk(track_mu_);
    track_cv_.wait_for(lk, std::chrono::duration<double>(timeout_s), [&] {
        const auto r = track_.get();
        return r && r->seq >= seq;
    });
    return track_.get();
}

void Pipeline::publish_track(TrackResult r, const Frame& f) {
    track_.put(std::move(r), f.t, f.seq, Trace::now());
    { std::lock_guard<std::mutex> lk(track_mu_); }
    track_cv_.notify_all();
}

void Pipeline::run_track(const Frame& f) {
    const double t = f.t;
    TrackResult r;
    // Detector: re-acquire immediately when tracking is lost, otherwise re-check at det_hz.
    if (!roi_ || due(DET, t)) {
        std::vector<FaceDet> dets;
        det_w_->run_sync([&] {
            TraceScope ts(trace_, det_w_->name(), "blazeface", f.seq);
            dets = det_->run(f.rgb);
        });
        record(DET, t, det_->last_ms());
        r.det_ran = true;
        r.det_n = static_cast<int>(dets.size());
        if (!dets.empty()) {
            last_det_ = dets[0];
            if (!roi_) roi_ = FaceLandmarker::roi_from_detection(*last_det_);
        } else {
            last_det_.reset();
        }
    }
    // face_attrib takes the same predicted ROI the landmark model is about to use, so the NPU runs
    // alongside the GPU instead of waiting for this frame's mesh.
    if (attr_ && roi_ && due(ATTR, t)) {
        Roi face = *roi_;
        face.width *= kAttrRoiScale;
        face.height *= kAttrRoiScale;
        dispatch(*attr_w_, [this, face, f] { run_attrib(face, f); });
    }
    // Landmarks whenever there is a ROI; the mesh gives the next frame's ROI.
    if (roi_) {
        FaceMesh m;
        lm_w_->run_sync([&] {
            TraceScope ts(trace_, lm_w_->name(), "landmark", f.seq);
            m = lm_->run(f.rgb, *roi_);
        });
        record(LM, t, lm_->last_ms());
        if (m.score >= kLmScoreMin) {
            mesh_ = std::move(m);
            mesh_t_ = t;
            roi_ = FaceLandmarker::roi_from_mesh(*mesh_);
        } else {
            roi_.reset();
        }
    }
    if (mesh_ && t - mesh_t_ > kMeshStaleS) mesh_.reset();

    // The CPU stage needs this frame's mesh (blendshapes and PnP must match the landmarks).
    dispatch(*cpu_w_, [this, mesh = mesh_, f] { run_face(mesh, f); });
    if (!mesh_) attrib_.clear();

    r.frame = f;
    r.det = last_det_;
    r.roi = roi_;
    r.mesh = mesh_;
    publish_track(std::move(r), f);
}

void Pipeline::run_face(std::optional<FaceMesh> mesh, const Frame& f) {
    FaceState s;
    if (!mesh) {
        blend_.reset();
        face_.put(s, f.t, f.seq, Trace::now());
        return;
    }
    if (bs_ && due(BS, f.t)) {
        Blendshapes b;
        bs_w_->run_sync([&] {
            TraceScope ts(trace_, bs_w_->name(), "blendshape", f.seq);
            b = bs_->run(*mesh);
        });
        record(BS, f.t, bs_->last_ms());
        blend_ = b;
    }
    {
        TraceScope ts(trace_, cpu_w_->name(), "pnp+gaze", f.seq);
        const HeadPose hp = pnp_.estimate(*mesh, f.rgb.size());
        if (hp.valid) s.pose = hp;
        if (s.pose && blend_) {
            const FusedGaze g = fuse_gaze(*s.pose, *blend_, *mesh);
            if (g.valid) s.gaze = g;
        }
    }
    s.blend = blend_;
    face_.put(std::move(s), f.t, f.seq, Trace::now());
}

void Pipeline::run_attrib(Roi face, const Frame& f) {
    FaceAttrib a;
    {
        TraceScope ts(trace_, attr_w_->name(), "face_attrib", f.seq);
        a = attr_->run(f.rgb, face);
    }
    record(ATTR, f.t, attr_->last_ms());
    attrib_.put(a, f.t, f.seq, Trace::now());
}

}  // namespace dms
