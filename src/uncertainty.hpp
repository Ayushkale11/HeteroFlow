#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <string>
#include <string_view>

namespace uncertainty {

enum class Policy { none, balanced, separate, wait, work, total };

inline Policy policy(const std::string& mode) {
    if (mode == "balanced" || mode == "ready" || mode == "guarded" || mode == "dynamic" || mode == "pixel-dynamic") return Policy::balanced;
    if (mode == "adaptive") return Policy::separate;
    if (mode == "wait-only") return Policy::wait;
    if (mode == "work-only") return Policy::work;
    if (mode == "total-error") return Policy::total;
    return Policy::none;
}

inline size_t resolution(size_t pixels) {
    if (pixels <= 640 * 480) return 0;
    if (pixels <= 1280 * 720) return 1;
    return pixels <= 1920 * 1080 ? 2 : 3;
}

// Only veto an attempted transfer of a large queued image from GPU to CPU.
// Keep a 5% margin against noise in the remaining-time estimate.
inline bool keep_on_gpu(size_t pixels, double cpu_ms, double gpu_finish_ms) {
    return resolution(pixels) == 3 && cpu_ms * 1.05 >= gpu_finish_ms;
}

// Compare work behind the candidate, in units of one service on each device.
// The candidate and work ahead are already included in the finish forecast.
inline double transfer_factor(double cpu_backlog, double gpu_backlog) {
    return std::clamp(1.05 + 0.15 * (cpu_backlog - gpu_backlog), 0.65, 1.35);
}

// Reserve GPU capacity only when its backlog exceeds 1.5 services.
 // Never spend more than 0.8 of one GPU service to relieve that queue.
inline double pressure_ms(double wait, double service) {
    if (service <= 0) return 0;
    return std::clamp(0.4 * (wait - 1.5 * service), 0.0, 0.8 * service);
}

inline size_t state(bool active, size_t pending) {
    if (pending == 0) return active ? 1 : 0;
    return pending <= 2 ? 2 : 3;
}

struct Margin {
    double ms = 0;
    std::string_view source = "cold";
    size_t age = 0;
};

class History {
    std::array<double, 128> values{};
    size_t next = 0, count = 0, last = 0;

public:
    static constexpr size_t min_samples = 32, max_age = 256;

    void add(double error, size_t tick) {
        if (tick - last > max_age) next = count = 0;
        values[next] = error;
        next = (next + 1) % values.size();
        count = std::min(count + 1, values.size());
        last = tick;
    }

    Margin read(size_t tick, const char* source) const {
        const auto age = tick - last;
        if (count && age > max_age) return {0, "stale", age};
        if (count < min_samples) return {0, "cold", age};
        auto scratch = values;
        // Nearest rank, including when 0.9 * count is not integral.
        auto rank = scratch.begin() + (9 * count + 9) / 10 - 1;
        std::nth_element(scratch.begin(), rank, scratch.begin() + count);
        return {std::max(0.0, *rank), source, age};
    }
};

template<size_t N>
struct Groups {
    std::array<History, N> bins;
    History pooled;

    void add(size_t key, double error, size_t tick) {
        bins[key].add(error, tick);
        pooled.add(error, tick);
    }

    Margin read(size_t key, size_t tick) const {
        const auto specific = bins[key].read(tick, "group");
        if (specific.source == "group") return specific;
        auto broader = pooled.read(tick, "pooled");
        if (specific.source == "stale" && broader.source == "pooled")
            broader.source = "pooled_after_gap";
        return broader;
    }
};

struct Prediction {
    size_t queue = 0, size = 0;
    Margin wait, work, total;
    double score = 0;
};

// One model per device per operation. The scheduler lock protects all accesses.
class Model {
    Groups<4> wait, work;
    Groups<16> total;

public:
    Prediction predict(Policy mode, size_t queue, size_t size, double base,
                       size_t tick, double alpha = 0.5, double beta = 0.5) const {
        Prediction p;
        p.queue = queue;
        p.size = size;
        p.score = base;
        if (mode == Policy::total) {
            p.total = total.read(queue * 4 + size, tick);
            p.score += alpha * p.total.ms;
        } else {
            if (queue && mode != Policy::work) p.wait = wait.read(queue, tick);
            if (mode != Policy::wait) p.work = work.read(size, tick);
            if (mode == Policy::balanced) {
                // Limit the leverage of pooled errors on a short or idle queue.
                p.score += std::min(0.10 * base, 0.125 * (p.wait.ms + p.work.ms));
            } else {
                p.score += alpha * p.wait.ms + beta * p.work.ms;
            }
        }
        return p;
    }

    void observe(Policy mode, const Prediction& p, double predicted_wait, double base,
                 double actual_wait, double latency, size_t tick) {
        if (mode == Policy::total) {
            total.add(p.queue * 4 + p.size, latency - base, tick);
        } else {
            if (mode != Policy::work) wait.add(p.queue, actual_wait - predicted_wait, tick);
            if (mode != Policy::wait)
                work.add(p.size, (latency - actual_wait) - (base - predicted_wait), tick);
        }
    }
};
} // namespace uncertainty
