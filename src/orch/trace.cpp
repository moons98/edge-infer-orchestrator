#include "orch/trace.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <map>
#include <stdexcept>

namespace dms {

double Trace::now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void Trace::add(const std::string& track, const std::string& name, double t0, double t1, long seq) {
    if (!enabled_) return;
    std::lock_guard<std::mutex> lk(mu_);
    ev_.push_back({track, name, t0, t1, seq});
}

void Trace::write_json(const std::string& path) const {
    std::lock_guard<std::mutex> lk(mu_);
    FILE* f = std::fopen(path.c_str(), "w");
    if (!f) throw std::runtime_error("cannot write " + path);
    double t_min = 0;
    if (!ev_.empty())
        t_min = std::min_element(ev_.begin(), ev_.end(), [](const Event& a, const Event& b) { return a.t0 < b.t0; })->t0;
    // One "thread" row per track, in first-seen order.
    std::map<std::string, int> tid;
    std::fprintf(f, "{\"traceEvents\":[\n");
    bool first = true;
    for (const auto& e : ev_) {
        if (!tid.count(e.track)) {
            const int id = static_cast<int>(tid.size()) + 1;
            tid[e.track] = id;
            std::fprintf(f, "%s{\"ph\":\"M\",\"name\":\"thread_name\",\"pid\":1,\"tid\":%d,\"args\":{\"name\":\"%s\"}}",
                         first ? "" : ",\n", id, e.track.c_str());
            first = false;
        }
        std::fprintf(f, ",\n{\"ph\":\"X\",\"name\":\"%s\",\"pid\":1,\"tid\":%d,\"ts\":%.1f,\"dur\":%.1f,\"args\":{\"seq\":%ld}}",
                     e.name.c_str(), tid[e.track], (e.t0 - t_min) * 1e6, (e.t1 - e.t0) * 1e6, e.seq);
    }
    std::fprintf(f, "\n]}\n");
    std::fclose(f);
}

}  // namespace dms
