#pragma once

#include <cmath>

namespace dms {

// One Euro filter (Casiez et al. 2012): a low-pass whose cutoff rises with the signal's speed,
// so it smooths a still head strongly and follows a turn with little lag. Works on real time
// steps (dt), so models at different rates use the same parameters.
//   min_cutoff (Hz): smoothing when still (lower = smoother)
//   beta           : how fast the cutoff opens up with speed (higher = less lag)
// A gap longer than reset_s restarts the filter at the next sample.
struct OneEuroConfig {
    double min_cutoff = 0.5, beta = 0.03, d_cutoff = 1.0, reset_s = 0.5;
};

class OneEuro {
public:
    explicit OneEuro(OneEuroConfig cfg = {}) : cfg_(cfg) {}

    double operator()(double t, double x) {
        if (!init_ || t - t_ > cfg_.reset_s) {
            init_ = true;
            t_ = t;
            x_ = x;
            dx_ = 0;
            return x;
        }
        const double dt = t - t_;
        if (dt <= 0) return x_;
        t_ = t;
        dx_ += alpha(dt, cfg_.d_cutoff) * ((x - x_) / dt - dx_);
        x_ += alpha(dt, cfg_.min_cutoff + cfg_.beta * std::abs(dx_)) * (x - x_);
        return x_;
    }
    void reset() { init_ = false; }

private:
    static double alpha(double dt, double fc) {
        const double r = 2 * M_PI * fc * dt;
        return r / (r + 1);
    }
    OneEuroConfig cfg_;
    bool init_ = false;
    double t_ = 0, x_ = 0, dx_ = 0;
};

}  // namespace dms
