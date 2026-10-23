#pragma once

#include <string>
#include <vector>

namespace dms {

// Latency samples (ms): the last kWindow for live percentiles, and the whole run for the summary.
class LatencySeries {
public:
    static constexpr size_t kWindow = 300;
    static constexpr size_t kMaxAll = 1'000'000;

    void add(double ms);
    size_t count() const { return all_.size(); }
    double window_pct(double q) const;  // q in 0..100, over the last kWindow
    double run_pct(double q) const;     // over the whole run
    double run_mean() const;

private:
    std::vector<double> window_, all_;
    size_t pos_ = 0;
};

// Per-model runtime numbers shown in the overlay panel, the 1 s log and the run summary.
struct ModelStat {
    std::string name;
    std::string device;
    double target_hz = 0;
    double ema_ms = 0;       // total (pre + infer + post)
    long runs = 0;
    long skipped = 0;        // due, but its worker was still busy (live mode)
    double last_run_t = -1;  // source time of the frame it last ran on
    // Runs are scheduled on a fixed grid of 1 / target_hz from the first run, not timed from the
    // last run: webcam frames come 31..36 ms apart, so "33.3 ms since the last run" turned 30 Hz
    // into ~20 Hz on a 30 fps camera. A frame up to a quarter period early takes the slot.
    double next_due_t = -1;
    std::vector<double> run_times;  // for measured rate over the last second
    LatencySeries total, pre, infer, post;
    LatencySeries queue;  // job waited this long in its worker's queue before starting

    void record(double t, double pre_ms, double infer_ms, double post_ms, double queue_ms);
    bool due(double t) const {
        return target_hz > 0 && (next_due_t < 0 || t >= next_due_t - 0.25 / target_hz);
    }
    double measured_hz(double now) const;
    double percentile_ms(double q) const { return total.window_pct(q); }
};

}  // namespace dms
