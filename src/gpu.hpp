#pragma once

#include "operation.hpp"
#include <opencv2/core.hpp>

struct GpuTimes {
    float upload_ms = 0;
    float kernels_ms = 0;
    float filter_ms = 0;
    float download_ms = 0;
};

enum class BlurKernel { Basic, Shared };

cv::Mat process_gpu(const cv::Mat& bgr, Operation operation, GpuTimes* times = nullptr,
                    BlurKernel kernel = BlurKernel::Basic);

inline cv::Mat process_gpu(const cv::Mat& bgr, bool blur, GpuTimes* times = nullptr) {
    return process_gpu(bgr, blur ? Operation::Blur : Operation::Grayscale, times);
}
