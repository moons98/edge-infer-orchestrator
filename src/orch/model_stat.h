#pragma once

#include <string>
#include <vector>

namespace dms {

// Per-model runtime numbers shown in the overlay panel and the periodic log.
struct ModelStat {
    std::string name;
    std::string device;
    double target_hz = 0;
    double last_ms = 0;
    double ema_ms = 0;
    long runs = 0;
    long skipped = 0;        // due, but its worker was still busy (live mode)
    double last_run_t = -1;  // source time of the frame it last ran on
    std::vector<double> run_times;  // for measured rate over the last second

    void record(double t, double ms);
    double measured_hz(double now) const;
};

}  // namespace dms
