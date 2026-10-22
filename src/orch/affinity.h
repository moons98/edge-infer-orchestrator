#pragma once

#include <string>
#include <vector>

namespace dms {

// Where and how urgently one thread runs. QCS6490: cores 0-3 Cortex-A55, 4-6 A78, 7 A78 prime.
struct Placement {
    std::vector<int> cpus;  // empty = leave the affinity alone
    int nice = 0;           // > 0 lowers priority (always allowed); < 0 needs CAP_SYS_NICE
    int rt_prio = 0;        // > 0: SCHED_FIFO at this priority (needs CAP_SYS_NICE or root)
};

// "4-7", "4,6", "0-3,7"; "" = empty list.
std::vector<int> parse_cpus(const std::string& list);
std::string format_cpus(const std::vector<int>& cpus);

// Applies to the calling thread. Returns "" on success, otherwise what could not be applied
// (the rest is still applied).
std::string apply_to_this_thread(const Placement& p);

// Names the calling thread (shown by top -H, ps -L, /proc/<pid>/task/*/comm; 15 chars max).
void name_this_thread(const std::string& name);

}  // namespace dms
