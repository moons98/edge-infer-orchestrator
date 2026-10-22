#include "orch/affinity.h"

#include <pthread.h>

#include <sched.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace dms {

std::vector<int> parse_cpus(const std::string& list) {
    std::vector<int> out;
    size_t i = 0;
    while (i < list.size()) {
        int a = 0, b = 0, n = 0;
        if (std::sscanf(list.c_str() + i, "%d-%d%n", &a, &b, &n) == 2) {
        } else if (std::sscanf(list.c_str() + i, "%d%n", &a, &n) == 1) {
            b = a;
        } else {
            throw std::invalid_argument("bad cpu list " + list);
        }
        for (int c = a; c <= b; ++c) out.push_back(c);
        i += n;
        if (i < list.size() && list[i] == ',') ++i;
    }
    return out;
}

std::string format_cpus(const std::vector<int>& cpus) {
    std::string s;
    for (size_t i = 0; i < cpus.size();) {
        size_t j = i;
        while (j + 1 < cpus.size() && cpus[j + 1] == cpus[j] + 1) ++j;
        if (!s.empty()) s += ",";
        s += std::to_string(cpus[i]);
        if (j > i) s += "-" + std::to_string(cpus[j]);
        i = j + 1;
    }
    return s.empty() ? "any" : s;
}

void name_this_thread(const std::string& name) { pthread_setname_np(pthread_self(), name.substr(0, 15).c_str()); }

std::string apply_to_this_thread(const Placement& p) {
    std::string err;
    if (!p.cpus.empty()) {
        cpu_set_t set;
        CPU_ZERO(&set);
        for (int c : p.cpus) CPU_SET(c, &set);
        if (sched_setaffinity(0, sizeof(set), &set) != 0) err += std::string("affinity: ") + std::strerror(errno) + "; ";
    }
    if (p.rt_prio > 0) {
        sched_param sp{};
        sp.sched_priority = p.rt_prio;
        if (sched_setscheduler(0, SCHED_FIFO, &sp) != 0) err += std::string("SCHED_FIFO: ") + std::strerror(errno) + "; ";
    } else if (p.nice != 0) {
        // Per-thread on Linux: PRIO_PROCESS with the thread id.
        if (setpriority(PRIO_PROCESS, static_cast<id_t>(syscall(SYS_gettid)), p.nice) != 0)
            err += std::string("nice: ") + std::strerror(errno) + "; ";
    }
    return err;
}

}  // namespace dms
