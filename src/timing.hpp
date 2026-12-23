#pragma once

#include "gpu.hpp"
#include <array>
#include <string>

enum class Backend { Single, Cpu, Gpu, GpuSharedBlur };

struct Measurement {
    cv::Mat image;
    double total_ms = 0;
    int cpu_workers = 0;
    GpuTimes gpu;
};

Measurement measure(const cv::Mat& input, Operation operation, Backend backend);
inline Measurement measure(const cv::Mat& input, bool blur, Backend backend) {
    return measure(input, blur ? Operation::Blur : Operation::Grayscale, backend);
}
using Execute = Measurement (*)(const cv::Mat&, Operation, Backend);
using Samples = std::array<double, 10>;
double median(Samples values);
std::string calibrate(const std::string& image_directory = "");
