#pragma once

#include <opencv2/core.hpp>

cv::Mat grayscale_cpu(const cv::Mat& bgr, int workers = 1);
cv::Mat blur_cpu(const cv::Mat& gray, int workers = 1);
