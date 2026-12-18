#pragma once

#include <opencv2/core.hpp>

struct GpuTimes {
    float upload_ms = 0;
    float kernels_ms = 0;
    float download_ms = 0;
};

cv::Mat process_gpu(const cv::Mat& bgr, bool apply_blur, GpuTimes* times = nullptr);
