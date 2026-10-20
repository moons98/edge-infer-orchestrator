#pragma once

#include <mutex>
#include <string>
#include <vector>

namespace dms {

// Records which job ran on which thread and when, then writes Chrome trace JSON
// (open in https://ui.perfetto.dev or chrome://tracing) to see device overlap.
class Trace {
public:
    explicit Trace(bool enabled) : enabled_(enabled) {}
    bool enabled() const { return enabled_; }

    // Steady-clock seconds; the same clock for every thread.
    static double now();

    void add(const std::string& track, const std::string& name, double t0, double t1, long seq);
    void write_json(const std::string& path) const;

private:
    struct Event {
        std::string track, name;
        double t0, t1;
        long seq;
    };
    bool enabled_;
    mutable std::mutex mu_;
    std::vector<Event> ev_;
};

// Adds one event covering its own lifetime.
class TraceScope {
public:
    TraceScope(Trace* tr, std::string track, std::string name, long seq)
        : tr_(tr && tr->enabled() ? tr : nullptr), track_(std::move(track)), name_(std::move(name)), seq_(seq),
          t0_(tr_ ? Trace::now() : 0) {}
    ~TraceScope() {
        if (tr_) tr_->add(track_, name_, t0_, Trace::now(), seq_);
    }

private:
    Trace* tr_;
    std::string track_, name_;
    long seq_;
    double t0_;
};

}  // namespace dms
