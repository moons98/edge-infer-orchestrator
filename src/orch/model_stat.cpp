#include "orch/model_stat.h"

#include <algorithm>

namespace dms {

void ModelStat::record(double t, double ms) {
    last_ms = ms;
    ema_ms = runs == 0 ? ms : 0.9 * ema_ms + 0.1 * ms;
    ++runs;
    last_run_t = t;
    run_times.push_back(t);
    while (!run_times.empty() && t - run_times.front() > 1.0) run_times.erase(run_times.begin());
}

double ModelStat::measured_hz(double now) const {
    // Half-open window (now-1, now]: counting both edges overstates the rate by one.
    return static_cast<double>(std::count_if(run_times.begin(), run_times.end(), [&](double x) { return now - x < 1.0 - 1e-6; }));
}

}  // namespace dms
