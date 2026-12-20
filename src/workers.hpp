#pragma once

#include <algorithm>
#include <atomic>
#include <fstream>
#include <limits>
#include <omp.h>
#include <string>
#ifdef __linux__
#include <sched.h>
#endif

namespace workers {
// Only the CLI configures the team, before starting a batch or calibration.
inline std::atomic<int> team{4};
inline int count() { return team.load(std::memory_order_relaxed); }

inline int choose(int available, int limit, long long quota, long long period) {
    int usable = std::max(1, std::min({available, limit, 8}));
    if (quota > 0 && period > 0)
        usable = static_cast<int>(std::clamp<long long>(quota / period, 1, usable));
    return usable;
}

inline int automatic() {
    int available = omp_get_num_procs();
    long long quota = -1, period = 0;
#ifdef __linux__
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof(set), &set) == 0)
        available = std::min(available, CPU_COUNT(&set));
    // Container roots expose cpu.max directly. Also apply tighter limits
    // on the process's own path in a unified hierarchy.
    std::ifstream groups("/proc/self/cgroup");
    std::string path;
    while (std::getline(groups, path)) {
        if (path.rfind("0::/", 0) != 0 || path.find("..") != std::string::npos) continue;
        path.erase(0, 3);
        while (path.size() > 1) {
            std::ifstream cap("/sys/fs/cgroup" + path + "/cpu.max");
            long long q, p;
            if (cap >> q >> p) available = choose(available, available, q, p);
            path.resize(path.rfind('/'));
        }
        break;
    }
    std::ifstream cap("/sys/fs/cgroup/cpu.max");
    if (!(cap >> quota >> period)) {
        std::ifstream q("/sys/fs/cgroup/cpu/cpu.cfs_quota_us");
        std::ifstream p("/sys/fs/cgroup/cpu/cpu.cfs_period_us");
        if (!(q >> quota && p >> period)) quota = -1;
    }
#endif
    return choose(available, omp_get_thread_limit(), quota, period);
}
} // namespace workers
