#include "orch/model_stat.h"

#include <algorithm>
#include <numeric>

namespace dms {

namespace {

double pct(std::vector<double> v, double q) {
    if (v.empty()) return 0;
    const size_t k = std::min(v.size() - 1, static_cast<size_t>(q / 100.0 * (v.size() - 1) + 0.5));
    std::nth_element(v.begin(), v.begin() + k, v.end());
    return v[k];
}

}  // namespace

void LatencySeries::add(double ms) {
    if (window_.size() < kWindow) window_.push_back(ms);
    else window_[pos_] = ms;
    pos_ = (pos_ + 1) % kWindow;
    if (all_.size() < kMaxAll) all_.push_back(ms);
}

double LatencySeries::window_pct(double q) const { return pct(window_, q); }
double LatencySeries::run_pct(double q) const { return pct(all_, q); }
double LatencySeries::run_mean() const {
    return all_.empty() ? 0 : std::accumulate(all_.begin(), all_.end(), 0.0) / static_cast<double>(all_.size());
}

void ModelStat::record(double t, double pre_ms, double infer_ms, double post_ms, double queue_ms) {
    const double ms = pre_ms + infer_ms + post_ms;
    ema_ms = runs == 0 ? ms : 0.9 * ema_ms + 0.1 * ms;
    ++runs;
    last_run_t = t;
    total.add(ms);
    pre.add(pre_ms);
    infer.add(infer_ms);
    post.add(post_ms);
    queue.add(queue_ms);
    run_times.push_back(t);
    while (!run_times.empty() && t - run_times.front() > 1.0) run_times.erase(run_times.begin());
}

double ModelStat::measured_hz(double now) const {
    // Half-open window (now-1, now]: counting both edges overstates the rate by one.
    return static_cast<double>(std::count_if(run_times.begin(), run_times.end(), [&](double x) { return now - x < 1.0 - 1e-6; }));
}

}  // namespace dms
