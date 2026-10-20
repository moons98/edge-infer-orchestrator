#include "orch/model_stat.h"

#include <algorithm>

namespace dms {

void ModelStat::record(double t, double ms) {
    last_ms = ms;
    ema_ms = runs == 0 ? ms : 0.9 * ema_ms + 0.1 * ms;
    ++runs;
    last_run_t = t;
    if (recent_ms.size() < kRecent) recent_ms.push_back(ms);
    else recent_ms[recent_pos] = ms;
    recent_pos = (recent_pos + 1) % kRecent;
    run_times.push_back(t);
    while (!run_times.empty() && t - run_times.front() > 1.0) run_times.erase(run_times.begin());
}

double ModelStat::percentile_ms(double q) const {
    if (recent_ms.empty()) return 0;
    std::vector<double> v = recent_ms;
    const size_t k = std::min(v.size() - 1, static_cast<size_t>(q / 100.0 * (v.size() - 1) + 0.5));
    std::nth_element(v.begin(), v.begin() + k, v.end());
    return v[k];
}

double ModelStat::measured_hz(double now) const {
    // Half-open window (now-1, now]: counting both edges overstates the rate by one.
    return static_cast<double>(std::count_if(run_times.begin(), run_times.end(), [&](double x) { return now - x < 1.0 - 1e-6; }));
}

}  // namespace dms
