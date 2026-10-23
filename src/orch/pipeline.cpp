#include "orch/pipeline.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <future>
#include <sstream>

namespace dms {

namespace {

// Landmark ROIs are 1.5x the mesh extent; face_attrib gets 1.1x around the same center and
// angle. Checked on my_video frontal frames (the ones DmsMonitor uses): 0.9-1.5x all give
// glasses > 0.7 on 99-100% and no false mask / sunglasses; below 1.0 sunglasses creep up
// (p90 0.16 at 0.9x), from 1.3x mask does (p90 0.11). Turned / pitched faces fail at any scale.
constexpr float kAttrRoiScale = 1.1f / 1.5f;
constexpr int kWarmupRuns = 3;

// Axis-aligned extent of a mesh, frame pixels.
cv::Rect2f mesh_box(const FaceMesh& m) {
    float x0 = 1e9f, y0 = 1e9f, x1 = -1e9f, y1 = -1e9f;
    for (const auto& p : m.pts) {
        x0 = std::min(x0, p.x), x1 = std::max(x1, p.x);
        y0 = std::min(y0, p.y), y1 = std::max(y1, p.y);
    }
    return {x0, y0, x1 - x0, y1 - y0};
}

cv::Point2f center(const cv::Rect2f& b) { return {b.x + b.width / 2, b.y + b.height / 2}; }
float box_size(const cv::Rect2f& b) { return std::max(1.f, std::max(b.width, b.height)); }

// Image-plane arrow direction for a gaze (inverse of yaw = atan2(x, -z), pitch = atan2(-y, -z)).
cv::Point2f gaze_dir2d(float yaw_deg, float pitch_deg) {
    const float d2r = static_cast<float>(M_PI / 180);
    cv::Vec3f d(std::tan(yaw_deg * d2r), -std::tan(pitch_deg * d2r), -1.f);
    d /= static_cast<float>(cv::norm(d));
    return {d[0], d[1]};
}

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

Pipeline::Pipeline(const PipelineConfig& cfg, Trace* trace)
    : cfg_(cfg),
      trace_(trace),
      eye_sel_(cfg.eye_select),
      f_head_yaw_(cfg.filter_head),
      f_head_pitch_(cfg.filter_head),
      f_head_roll_(cfg.filter_head),
      f_gaze_yaw_(cfg.filter_gaze),
      f_gaze_pitch_(cfg.filter_gaze),
      f_adas_yaw_(cfg.filter_gaze),
      f_adas_pitch_(cfg.filter_gaze),
      g_face_(cfg.gate.gate),
      g_head_(cfg.gate.gate),
      g_bs_gaze_(cfg.gate.gate),
      g_adas_(cfg.gate.gate) {
    cpu_w_ = &worker_for(Device::CPU);  // the face stage (PnP, gaze) always runs on the CPU worker
    det_w_ = &worker_for(cfg.det_dev);
    lm_w_ = &worker_for(cfg.lm_dev);
    const bool use_bs = !cfg.bs_model.empty() && cfg.bs_hz > 0, use_attr = !cfg.attr_model.empty() && cfg.attr_hz > 0;
    const bool use_adas = !cfg.adas_model.empty() && cfg.adas_hz > 0;
    if (use_bs) bs_w_ = &worker_for(cfg.bs_dev);
    if (use_attr) attr_w_ = &worker_for(cfg.attr_dev);
    if (use_adas) adas_w_ = &worker_for(cfg.adas_dev);
    for (auto& [name, w] : workers_) {
        const auto it = cfg.placement.find(name);
        if (it == cfg.placement.end()) continue;
        std::string err;
        w->run_sync([&] { err = apply_to_this_thread(it->second); });
        place_info_ += "  " + name + " worker: cpus " + (it->second.cpus.empty() ? "inherited" : format_cpus(it->second.cpus)) +
                       (it->second.rt_prio ? ", SCHED_FIFO " + std::to_string(it->second.rt_prio) : "") +
                       (err.empty() ? "" : "  (not applied: " + err + ")") + "\n";
    }

    // Create (and warm up) each model on the thread that will invoke it. Workers load in parallel;
    // models sharing a worker load one after another.
    load_info_.resize(NSLOTS);
    std::vector<std::future<void>> loads;
    auto load = [&](Worker& w, Slot slot, auto create) {
        loads.push_back(w.run_async([this, slot, create] {
            const double t0 = Trace::now();
            TfliteModel& m = create();
            const double warm = m.warmup(kWarmupRuns);
            char buf[160];
            std::snprintf(buf, sizeof(buf), "init %6.0f ms, warmup %5.1f ms/run (total %6.0f ms)", m.init_ms(), warm,
                          (Trace::now() - t0) * 1e3);
            load_info_[slot] = buf;
        }));
    };
    load(*det_w_, DET, [&]() -> TfliteModel& {
        det_ = std::make_unique<BlazeFaceDetector>(cfg_.det_model, cfg_.det_dev);
        return det_->model();
    });
    load(*lm_w_, LM, [&]() -> TfliteModel& {
        lm_ = std::make_unique<FaceLandmarker>(cfg_.lm_model, cfg_.lm_dev);
        return lm_->model();
    });
    if (use_bs) {
        load(*bs_w_, BS, [&]() -> TfliteModel& {
            bs_ = std::make_unique<FaceBlendshapes>(cfg_.bs_model, cfg_.bs_dev);
            return bs_->model();
        });
    }
    if (use_attr) {
        load(*attr_w_, ATTR, [&]() -> TfliteModel& {
            attr_ = std::make_unique<FaceAttribNet>(cfg_.attr_model, cfg_.attr_dev);
            return attr_->model();
        });
    }
    if (use_adas) {
        load(*adas_w_, ADAS, [&]() -> TfliteModel& {
            adas_ = std::make_unique<AdasGazeNet>(cfg_.adas_model, cfg_.adas_dev);
            return adas_->model();
        });
    }
    // Wait for all before reporting the first failure (the jobs reference this object).
    std::exception_ptr err;
    for (auto& f : loads) {
        try {
            f.get();
        } catch (...) {
            if (!err) err = std::current_exception();
        }
    }
    if (err) std::rethrow_exception(err);

    stats_.resize(NSLOTS);
    stats_[DET] = {"blazeface", to_string(cfg.det_dev), cfg.det_hz};
    stats_[LM] = {"landmark", to_string(cfg.lm_dev), cfg.lm_hz};
    stats_[BS] = {"blendshape", to_string(cfg.bs_dev), bs_ ? cfg.bs_hz : 0};
    stats_[ATTR] = {"face_attrib", to_string(cfg.attr_dev), attr_ ? cfg.attr_hz : 0};
    stats_[ADAS] = {"adas_gaze", to_string(cfg.adas_dev), adas_ ? cfg.adas_hz : 0};
}

Pipeline::~Pipeline() {
    for (int pass = 0; pass < 2; ++pass)
        for (auto& kv : workers_) kv.second->wait_idle();
    // Release each interpreter (and its delegate) on its own thread.
    det_w_->run_sync([&] { det_.reset(); });
    lm_w_->run_sync([&] { lm_.reset(); });
    if (bs_w_) bs_w_->run_sync([&] { bs_.reset(); });
    if (attr_w_) attr_w_->run_sync([&] { attr_.reset(); });
    if (adas_w_) adas_w_->run_sync([&] { adas_.reset(); });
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

void Pipeline::record(Slot s, double t, const StageTimes& st, double queue_ms) {
    std::lock_guard<std::mutex> lk(stats_mu_);
    stats_[s].record(t, st.pre_ms, st.infer_ms, st.post_ms, queue_ms);
}

std::vector<ModelStat> Pipeline::stats() const {
    std::lock_guard<std::mutex> lk(stats_mu_);
    return stats_;
}

std::string Pipeline::describe() const {
    std::ostringstream o;
    auto line = [&](const char* model, Device d, const Worker* w, Slot s) {
        if (w) o << "  " << model << " -> " << w->name() << " worker (" << to_string(d) << ")  " << load_info_[s] << "\n";
    };
    line("blazeface  ", cfg_.det_dev, det_w_, DET);
    line("landmark   ", cfg_.lm_dev, lm_w_, LM);
    line("blendshape ", cfg_.bs_dev, bs_w_, BS);
    line("face_attrib", cfg_.attr_dev, attr_w_, ATTR);
    line("adas_gaze  ", cfg_.adas_dev, adas_w_, ADAS);
    if (bs_ && bs_->normalizes_input()) o << "  blendshape  input points normalized on the CPU (int8 model)\n";
    o << "  pnp+gaze    -> CPU worker\n" << place_info_;
    o << "  mode: " << (cfg_.lockstep ? "lockstep (every frame, deterministic)" : "live (skip when busy)") << "\n";
    return o.str();
}

bool Pipeline::dispatch(Worker& w, Slot slot, std::function<void()> job) {
    // Called from that worker's own job (models sharing a device, e.g. everything on the CPU):
    // it is "busy" by definition, so queue the job right behind the current one instead.
    if (cfg_.lockstep || w.on_this_thread()) {
        w.post(std::move(job));
        return true;
    }
    if (w.try_post(std::move(job))) return true;
    std::lock_guard<std::mutex> lk(stats_mu_);
    ++stats_[slot].skipped;
    return false;
}

void Pipeline::submit(const Frame& f) {
    lm_w_->post([this, f, posted = Trace::now()] { run_track(f, posted); });
    // The track job fans out to the CPU / attr workers before it finishes, and those may call
    // back into another worker; two passes over all workers covers that depth.
    for (int pass = 0; pass < 2; ++pass)
        for (auto& kv : workers_) kv.second->wait_idle();
}

void Pipeline::start_pull(std::function<bool(Frame&)> take) {
    {
        std::lock_guard<std::mutex> lk(pull_mu_);
        take_ = std::move(take);
    }
    frame_ready();  // a frame may have arrived before this
}

void Pipeline::frame_ready() {
    std::lock_guard<std::mutex> lk(pull_mu_);
    if (!take_ || pull_scheduled_) return;  // the running pull job takes it when it is done
    pull_scheduled_ = true;
    lm_w_->post([this] { pull_track(); });
}

void Pipeline::stop_pull() {
    {
        std::lock_guard<std::mutex> lk(pull_mu_);
        take_ = nullptr;
    }
    lm_w_->wait_idle();
}

void Pipeline::pull_track() {
    Frame f;
    {
        // take_ under the lock: a frame put in after an empty take() calls frame_ready(), which
        // waits here and then sees pull_scheduled_ = false and posts a new pull job.
        std::lock_guard<std::mutex> lk(pull_mu_);
        if (!take_ || !take_(f)) {
            pull_scheduled_ = false;
            return;
        }
    }
    run_track(f, f.wall);  // queue time = frame ready -> track start (includes the wait in the slot)
    // Behind any job another worker handed to this one meanwhile (e.g. blendshapes on the NPU).
    lm_w_->post([this] { pull_track(); });
}

namespace {
template <class T>
std::optional<Stamped<T>> wait_for_seq(const Mailbox<T>& box, long seq, double timeout_s, std::mutex& mu,
                                       std::condition_variable& cv) {
    std::unique_lock<std::mutex> lk(mu);
    cv.wait_for(lk, std::chrono::duration<double>(timeout_s), [&] {
        const auto r = box.get();
        return r && r->seq >= seq;
    });
    return box.get();
}
}  // namespace

std::optional<Stamped<TrackResult>> Pipeline::wait_track(long seq, double timeout_s) {
    return wait_for_seq(track_, seq, timeout_s, pub_mu_, pub_cv_);
}

std::optional<Stamped<FaceState>> Pipeline::wait_face(long seq, double timeout_s) {
    return wait_for_seq(face_, seq, timeout_s, pub_mu_, pub_cv_);
}

void Pipeline::notify_published() {
    { std::lock_guard<std::mutex> lk(pub_mu_); }  // a waiter between its check and its sleep cannot miss this
    pub_cv_.notify_all();
}

void Pipeline::publish_track(TrackResult r, const Frame& f) {
    const double now = Trace::now();
    track_.put(std::move(r), f.stamp(), now);
    if (trace_) trace_->add("e2e", "frame->landmarks", f.wall, now, f.seq);
    notify_published();
}

void Pipeline::detect(const Frame& f, TrackResult& r) {
    std::vector<FaceDet> dets;
    det_w_->run_sync([&] {
        TraceScope ts(trace_, det_w_->name(), "blazeface", f.seq);
        dets = det_->run(f.rgb);
    });
    record(DET, f.t, det_->times(), r.job.queue_ms());
    r.det_times = det_->times();
    r.det_ran = true;
    r.det_n = static_cast<int>(dets.size());
    if (dets.empty()) {
        last_det_.reset();
        return;
    }
    // Which face is the driver: the one nearest the track (the current mesh, or the last one if
    // it was seen recently), else the largest (dets are sorted by area).
    std::optional<cv::Rect2f> ref;
    if (mesh_) ref = mesh_box(*mesh_);
    else if (last_track_box_ && f.t - last_track_t_ <= cfg_.assoc_max_age_s) ref = last_track_box_;
    const FaceDet* pick = &dets[0];
    if (ref) {
        float best = 1.f;  // within one box size
        for (const auto& d : dets) {
            const float dist = static_cast<float>(cv::norm(center(d.box) - center(*ref))) / box_size(d.box);
            if (dist < best) best = dist, pick = &d;
        }
    }
    last_det_ = *pick;
    if (!roi_) {
        roi_ = FaceLandmarker::roi_from_detection(*last_det_);
        ++reacquired_;
    } else if (mesh_) {
        // Re-check while tracking: has the track drifted off the face the detector sees?
        const cv::Rect2f mb = mesh_box(*mesh_);
        r.det_dist = static_cast<float>(cv::norm(center(pick->box) - center(mb))) / box_size(pick->box);
        r.det_scale = box_size(mb) / box_size(pick->box);
        if (r.det_dist > cfg_.reseed_dist || r.det_scale < cfg_.reseed_scale_lo || r.det_scale > cfg_.reseed_scale_hi) {
            roi_ = FaceLandmarker::roi_from_detection(*last_det_);
            r.reseeded = true;
            ++reseeds_;
        }
    }
}

void Pipeline::run_track(const Frame& f, double posted) {
    const double t = f.t;
    TrackResult r;
    r.job.posted = posted;
    r.job.start = Trace::now();
    const bool tracking = roi_.has_value();
    if (!tracking) detect(f, r);  // lost: find the face before anything else

    // face_attrib takes the same predicted ROI the landmark model is about to use, so the NPU runs
    // alongside the GPU instead of waiting for this frame's mesh. Not on a frame with a detector
    // re-check: the two low-rate models would meet every second and stack up on one frame (on
    // the NPU both queue ahead of the blendshapes); a frame later is fine for a 2 Hz signal.
    const bool recheck = tracking && due(DET, t);
    if (attr_ && roi_ && due(ATTR, t) && recheck) ++attr_deferred_;
    if (attr_ && roi_ && due(ATTR, t) && !recheck) {
        Roi face = *roi_;
        face.width *= kAttrRoiScale;
        face.height *= kAttrRoiScale;
        dispatch(*attr_w_, ATTR, [this, face, f, posted = Trace::now()] { run_attrib(face, f, posted); });
    }
    // Landmarks whenever there is a ROI; the mesh gives the next frame's ROI.
    bool fresh = false;
    if (roi_) {
        FaceMesh m;
        lm_w_->run_sync([&] {
            TraceScope ts(trace_, lm_w_->name(), "landmark", f.seq);
            m = lm_->run(f.rgb, *roi_);
        });
        record(LM, t, lm_->times(), r.job.queue_ms());
        r.lm_times = lm_->times();
        if (m.score >= cfg_.landmark_min_score) {
            mesh_ = std::move(m);
            mesh_from_ = f.stamp();
            last_track_box_ = mesh_box(*mesh_);
            last_track_t_ = t;
            roi_ = FaceLandmarker::roi_from_mesh(*mesh_);
            fresh = true;
        } else {
            roi_.reset();
        }
    }
    if (mesh_ && t - mesh_from_.t > cfg_.mesh_hold_s) mesh_.reset();

    // CPU stage on new meshes only, stamped with the mesh's own frame (blendshapes and PnP must
    // match the landmarks). A held mesh would give the same result again, so it is not re-sent.
    if (fresh) {
        if (dispatch(*cpu_w_, BS, [this, mesh = mesh_, from = mesh_from_, rgb = f.rgb, posted = Trace::now()] {
                run_face(mesh, from, rgb, posted);
            }))
            face_cleared_ = false;
    } else if (!mesh_ && !face_cleared_) {
        face_cleared_ =
            dispatch(*cpu_w_, BS, [this, from = f.stamp(), posted = Trace::now()] { run_face(std::nullopt, from, {}, posted); });
    }
    if (!mesh_) attrib_.clear();

    // Detector re-check while tracking, after the landmarks so it does not delay them.
    if (recheck) detect(f, r);

    r.frame = f;
    r.det = last_det_;
    r.roi = roi_;
    r.mesh = mesh_;
    r.mesh_seq = mesh_ ? mesh_from_.seq : -1;
    r.job.done = Trace::now();
    publish_track(std::move(r), f);
}

void Pipeline::run_face(std::optional<FaceMesh> mesh, Stamp from, cv::Mat rgb, double posted) {
    FaceState s;
    s.job.posted = posted;
    s.job.start = Trace::now();
    if (!mesh) {
        blend_.reset();
        blend_seq_ = -1;
        adas_gaze_.reset();
        adas_seq_ = -1;
        eye_sel_.reset();
        for (OneEuro* f : {&f_head_yaw_, &f_head_pitch_, &f_head_roll_, &f_gaze_yaw_, &f_gaze_pitch_, &f_adas_yaw_, &f_adas_pitch_})
            f->reset();
        g_face_.reset();
        g_head_.reset();
        g_bs_gaze_.reset();
        g_adas_.reset();
        s.job.done = Trace::now();
        face_.put(s, from, s.job.done);
        notify_published();
        return;
    }
    // Plausibility against the track, before anything is filtered: a jump in the face position /
    // size rejects the whole mesh, a jump in the head pose rejects the pose (and what is built on
    // it), a jump in a gaze rejects that gaze. Rejected values stay out of the judgement and the
    // filters; the state machines hold over the gap (dms/gate.h).
    const GateSettings& gs = cfg_.gate;
    {
        float x0 = 1e9f, y0 = 1e9f, x1 = -1e9f, y1 = -1e9f;
        for (const auto& p : mesh->pts) {
            x0 = std::min(x0, p.x), x1 = std::max(x1, p.x);
            y0 = std::min(y0, p.y), y1 = std::max(y1, p.y);
        }
        const float size = std::max(1.f, std::max(x1 - x0, y1 - y0)), shift = gs.face_shift * size;
        s.track_ok = !gs.on || g_face_.update(from.t, {(x0 + x1) / 2, (y0 + y1) / 2, std::log(size)},
                                               {shift, shift, std::log1p(gs.face_scale)});
    }
    std::optional<HeadPose> raw_pose;  // unfiltered, for the adas gaze input
    double pnp_ms = 0;
    {
        TraceScope ts(trace_, cpu_w_->name(), "pnp", from.seq);
        const double t0 = Trace::now();
        const HeadPose hp = pnp_.estimate(*mesh, rgb.size());
        if (hp.valid) {
            const float h = gs.head_deg;
            s.pose_ok = s.track_ok && (!gs.on || g_head_.update(from.t, {hp.yaw, hp.pitch, hp.roll}, {h, h, h}));
            if (s.pose_ok) {
                raw_pose = hp;
                s.pose = hp;
                s.eye_use = eye_sel_.update(from.t, hp.yaw);
            }
        }
        pnp_ms = (Trace::now() - t0) * 1e3;
    }

    // adas (eye images, needs this mesh's head pose) and the blendshapes (only the mesh) at the
    // same time when they are on different devices; on one device, one after the other.
    const bool run_adas = adas_ && raw_pose && due(ADAS, from.t);
    AdasGaze ag;
    auto adas_call = [&] {
        TraceScope ts(trace_, adas_w_->name(), "adas_gaze", from.seq);
        ag = adas_->run(rgb, *mesh, raw_pose->yaw, raw_pose->pitch, raw_pose->roll);
    };
    const bool adas_parallel = run_adas && adas_w_ != cpu_w_ && adas_w_ != bs_w_;
    std::future<void> adas_job;
    struct WaitFor {  // the job uses this frame's locals: never leave before it is done
        std::future<void>& f;
        ~WaitFor() {
            if (f.valid()) f.wait();
        }
    } wait_adas{adas_job};
    if (adas_parallel) adas_job = adas_w_->run_async(adas_call);
    if (bs_ && due(BS, from.t)) {
        Blendshapes b;
        bs_w_->run_sync([&] {
            TraceScope ts(trace_, bs_w_->name(), "blendshape", from.seq);
            b = bs_->run(*mesh);
        });
        record(BS, from.t, bs_->times(), s.job.queue_ms());
        s.bs_times = bs_->times();
        blend_ = b;
        blend_seq_ = from.seq;
    }
    if (run_adas) {
        if (adas_parallel) adas_job.get();  // rethrows the job's exception
        else adas_w_->run_sync(adas_call);
    }

    {
        TraceScope ts(trace_, cpu_w_->name(), "gaze", from.seq);
        const double t0 = Trace::now();
        // Gaze = this mesh's head pose + this mesh's eyeLook; held blendshapes from an older mesh
        // would pair one frame's eyes with another frame's head.
        if (s.pose && blend_ && blend_seq_ == from.seq) {
            const FusedGaze g = fuse_gaze(*s.pose, *blend_, *mesh, s.eye_use);
            if (g.valid) {
                s.bs_gaze_ok = !gs.on || g_bs_gaze_.update(from.t, {g.yaw, g.pitch}, {gs.gaze_deg, gs.gaze_deg});
                if (s.bs_gaze_ok) s.gaze = g;
            }
        }
        if (s.pose) {
            s.raw_head_yaw = s.pose->yaw;
            s.raw_head_pitch = s.pose->pitch;
            s.pose->yaw = static_cast<float>(f_head_yaw_(from.t, s.pose->yaw));
            s.pose->pitch = static_cast<float>(f_head_pitch_(from.t, s.pose->pitch));
            s.pose->roll = static_cast<float>(f_head_roll_(from.t, s.pose->roll));
        }
        if (s.gaze) {
            s.raw_gaze_yaw = s.gaze->yaw;
            s.raw_gaze_pitch = s.gaze->pitch;
            s.gaze->yaw = static_cast<float>(f_gaze_yaw_(from.t, s.gaze->yaw));
            s.gaze->pitch = static_cast<float>(f_gaze_pitch_(from.t, s.gaze->pitch));
            s.gaze->dir2d = gaze_dir2d(s.gaze->yaw, s.gaze->pitch);
        }
        s.pnp_gaze_ms = pnp_ms + (Trace::now() - t0) * 1e3;
    }
    if (run_adas) {
        AdasGaze g = ag;
        record(ADAS, from.t, adas_->times(), s.job.queue_ms());
        s.adas_times = adas_->times();
        s.adas_ok = !gs.on || g_adas_.update(from.t, {g.yaw, g.pitch}, {gs.gaze_deg, gs.gaze_deg});
        if (s.adas_ok) {  // a rejected one leaves the held value (and adas_seq_) from an older frame
            raw_adas_yaw_ = g.yaw;
            raw_adas_pitch_ = g.pitch;
            g.yaw = static_cast<float>(f_adas_yaw_(from.t, g.yaw));
            g.pitch = static_cast<float>(f_adas_pitch_(from.t, g.pitch));
            g.dir2d = gaze_dir2d(g.yaw, g.pitch);
            adas_gaze_ = g;
            adas_seq_ = from.seq;
        }
    }
    s.adas = adas_gaze_;
    s.adas_seq = adas_seq_;
    s.bs_gaze = s.gaze;
    s.raw_bs_gaze_yaw = s.raw_gaze_yaw;
    s.raw_bs_gaze_pitch = s.raw_gaze_pitch;
    s.gaze_src = s.gaze ? 0 : -1;
    const bool adas_now = adas_gaze_ && adas_seq_ == from.seq && s.eye_use != EyeUse::NONE;
    if (cfg_.gaze_source == PipelineConfig::GazeSource::ADAS && s.eye_use != EyeUse::NONE) {
        s.gaze.reset();
        s.gaze_src = -1;
        if (adas_now) {
            s.gaze_src = 1;
            FusedGaze g;
            g.valid = true;
            g.yaw = adas_gaze_->yaw;
            g.pitch = adas_gaze_->pitch;
            g.origin = adas_gaze_->origin;
            g.dir2d = adas_gaze_->dir2d;
            s.gaze = g;
            s.raw_gaze_yaw = raw_adas_yaw_;
            s.raw_gaze_pitch = raw_adas_pitch_;
        }
    }
    s.raw_adas_yaw = raw_adas_yaw_;
    s.raw_adas_pitch = raw_adas_pitch_;
    s.blend = blend_;
    s.blend_seq = blend_seq_;
    s.job.done = Trace::now();
    face_.put(std::move(s), from, s.job.done);
    notify_published();
}

void Pipeline::run_attrib(Roi face, const Frame& f, double posted) {
    AttribResult a;
    a.job.posted = posted;
    a.job.start = Trace::now();
    {
        TraceScope ts(trace_, attr_w_->name(), "face_attrib", f.seq);
        a.attrib = attr_->run(f.rgb, face);
    }
    a.times = attr_->times();
    record(ATTR, f.t, a.times, a.job.queue_ms());
    a.job.done = Trace::now();
    attrib_.put(a, f.stamp(), a.job.done);
}

}  // namespace dms
