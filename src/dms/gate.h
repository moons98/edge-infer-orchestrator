#pragma once

#include <array>
#include <cmath>

namespace dms {

// Per-frame plausibility check of a tracked signal (head pose, face position, gaze): is this
// frame's value one the track could have produced? It is compared with a constant-velocity
// prediction from the last two accepted values, so a fast but smooth head turn passes and only a
// jump does not. Rejected values are left out of the judgement and of the filters; the state
// machines hold over the gap.
//   accept_after : that many rejections in a row means the scene really changed (or the track
//                  was wrong): accept the value and restart from it, so the gate never locks out.
//   max_gap_s    : no accepted value for this long (face lost, frames skipped): nothing to
//                  predict from, accept and restart.
struct GateConfig {
    int accept_after = 3;
    double max_gap_s = 0.3;
};

template <size_t N>
class MotionGate {
public:
    using Vec = std::array<float, N>;
    explicit MotionGate(GateConfig cfg = {}) : cfg_(cfg) {}

    // tol: largest allowed |value - prediction| per component. Returns true when accepted.
    bool update(double t, const Vec& x, const Vec& tol) {
        if (n_ == 0 || t - t1_ > cfg_.max_gap_s) return accept(t, x, true);
        const Vec p = predict(t);
        bool ok = true;
        for (size_t i = 0; i < N; ++i) ok &= std::abs(x[i] - p[i]) <= tol[i];
        if (ok) return accept(t, x, false);
        ++rejected_;
        if (++streak_ >= cfg_.accept_after) return accept(t, x, true);
        return false;
    }
    void reset() { n_ = 0, streak_ = 0; }
    long rejected() const { return rejected_; }  // frames rejected so far
    long restarts() const { return restarts_; }  // accepted after accept_after rejections in a row

private:
    Vec predict(double t) const {
        if (n_ < 2 || t1_ - t0_ <= 1e-6) return x1_;
        Vec p;
        const double k = (t - t1_) / (t1_ - t0_);
        for (size_t i = 0; i < N; ++i) p[i] = static_cast<float>(x1_[i] + (x1_[i] - x0_[i]) * k);
        return p;
    }
    bool accept(double t, const Vec& x, bool restart) {
        if (restart && streak_ >= cfg_.accept_after) ++restarts_;
        if (restart) n_ = 0;  // no velocity across a jump
        x0_ = x1_, t0_ = t1_;
        x1_ = x, t1_ = t;
        n_ = n_ < 2 ? n_ + 1 : 2;
        streak_ = 0;
        return true;
    }

    GateConfig cfg_;
    Vec x0_{}, x1_{};
    double t0_ = 0, t1_ = 0;
    int n_ = 0, streak_ = 0;
    long rejected_ = 0, restarts_ = 0;
};

}  // namespace dms
