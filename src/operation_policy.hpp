#pragma once

#include "operation.hpp"
#include "uncertainty.hpp"

namespace operation_policy {

// Research ablation selected only by the benchmark driver.
inline int experiment = 0;

struct Decision {
    bool gpu;
    const char* reason;
};

// Both service estimates are updated from completed jobs. Waiting time is
// recomputed under the scheduler lock, including work already in flight.
inline Decision choose(Operation filter, double cpu, double gpu, double cpu_wait, double gpu_wait) {
    const double c = cpu_wait + cpu, g = gpu_wait + gpu;
    if (filter == Operation::Grayscale) {
        if (c <= 1.05 * g) return {false, "gray_cpu"};
        // Avoid pushing congestion onto a slower CPU.
        if (cpu <= gpu && c <= 1.05 * g + uncertainty::pressure_ms(gpu_wait, gpu))
            return {false, "gray_pressure"};
        return {true, "gray_gpu"};
    }
    if (filter == Operation::Sobel && gpu < cpu && experiment != 1) {
        // Bound the extra wait by a quarter of one GPU service.
        const double credit = 0.25 * (experiment == 2 ? gpu : std::min(cpu - gpu, gpu));
        if (c <= g && g - c < credit) return {true, "sobel_gpu_margin"};
    }
    return c <= g ? Decision{false, "cpu_sooner"} : Decision{true, "gpu_sooner"};
}

} // namespace operation_policy
