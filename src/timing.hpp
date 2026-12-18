#pragma once

#include "gpu.hpp"
#include <array>
#include <string>

enum class Backend { Single, Cpu, Gpu };

struct Measurement {
    cv::Mat image;
    double total_ms = 0;
    int cpu_workers = 0;
    GpuTimes gpu;
};

Measurement measure(const cv::Mat& input, bool blur, Backend backend);
using Samples = std::array<double, 10>;
double median(Samples values);
std::string calibrate();
