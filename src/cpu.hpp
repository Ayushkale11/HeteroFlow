#pragma once

#include <opencv2/core.hpp>

// Optionally report the team size OpenMP actually assigned to the operation.
cv::Mat grayscale_cpu(const cv::Mat& bgr, int workers = 1, int* team_size = nullptr);
cv::Mat blur_cpu(const cv::Mat& gray, int workers = 1, int* team_size = nullptr);
cv::Mat sobel_cpu(const cv::Mat& gray, int workers = 1, int* team_size = nullptr);
