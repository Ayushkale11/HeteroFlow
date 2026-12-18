#include "cpu.hpp"

#include <algorithm>
#include <cmath>
#include <omp.h>

cv::Mat grayscale_cpu(const cv::Mat& bgr, int workers, int* team_size) {
    CV_Assert(workers > 0);
    CV_Assert(!bgr.empty() && bgr.type() == CV_8UC3);
    cv::Mat gray(bgr.rows, bgr.cols, CV_8UC1);

    #pragma omp parallel for schedule(static) num_threads(workers) if(workers > 1)
    for (int y = 0; y < bgr.rows; ++y) {
        // Only the worker assigned row zero writes the measurement.
        if (y == 0 && team_size) {
            *team_size = omp_get_num_threads();
        }
        const auto* input = bgr.ptr<cv::Vec3b>(y);
        auto* output = gray.ptr<unsigned char>(y);
        for (int x = 0; x < bgr.cols; ++x) {
            const auto& pixel = input[x];
            const int weighted = 114 * pixel[0] + 587 * pixel[1] + 299 * pixel[2];
            // Round to the nearest whole intensity, including exact half steps.
            output[x] = static_cast<unsigned char>((weighted + 500) / 1000);
        }
    }
    return gray;
}

cv::Mat blur_cpu(const cv::Mat& gray, int workers, int* team_size) {
    CV_Assert(workers > 0 && !gray.empty() && gray.type() == CV_8UC1);
    cv::Mat blurred(gray.rows, gray.cols, CV_8UC1);

    // Workers share the completed grayscale input and write separate rows.
    #pragma omp parallel for schedule(static) num_threads(workers) if(workers > 1)
    for (int y = 0; y < gray.rows; ++y) {
        if (y == 0 && team_size) {
            *team_size = omp_get_num_threads();
        }
        const auto* above = gray.ptr<unsigned char>(std::max(0, y - 1));
        const auto* middle = gray.ptr<unsigned char>(y);
        const auto* below = gray.ptr<unsigned char>(std::min(gray.rows - 1, y + 1));
        auto* output = blurred.ptr<unsigned char>(y);

        for (int x = 0; x < gray.cols; ++x) {
            const int left = std::max(0, x - 1);
            const int right = std::min(gray.cols - 1, x + 1);
            const int top = above[left] + 2 * above[x] + above[right];
            const int center = middle[left] + 2 * middle[x] + middle[right];
            const int bottom = below[left] + 2 * below[x] + below[right];
            // The weights sum to 16. Add half the divisor to round.
            output[x] = static_cast<unsigned char>((top + 2 * center + bottom + 8) / 16);
        }
    }
    return blurred;
}

cv::Mat sobel_cpu(const cv::Mat& gray, int workers, int* team_size) {
    CV_Assert(workers > 0 && !gray.empty() && gray.type() == CV_8UC1);
    cv::Mat edges(gray.size(), CV_8UC1);
    #pragma omp parallel for schedule(static) num_threads(workers) if(workers > 1)
    for (int y = 0; y < gray.rows; ++y) {
        if (y == 0 && team_size) {
            *team_size = omp_get_num_threads();
        }
        const auto* top = gray.ptr<unsigned char>(std::max(0, y - 1));
        const auto* mid = gray.ptr<unsigned char>(y);
        const auto* bottom = gray.ptr<unsigned char>(std::min(gray.rows - 1, y + 1));
        auto* output = edges.ptr<unsigned char>(y);
        for (int x = 0; x < gray.cols; ++x) {
            const int left = std::max(0, x - 1);
            const int right = std::min(gray.cols - 1, x + 1);
            const int gx = top[right] - top[left] + 2 * (mid[right] - mid[left])
                         + bottom[right] - bottom[left];
            const int gy = bottom[left] - top[left] + 2 * (bottom[x] - top[x])
                         + bottom[right] - top[right];
            const int magnitude = static_cast<int>(std::sqrt(gx * gx + gy * gy) + 0.5);
            output[x] = static_cast<unsigned char>(std::min(magnitude, 255));
        }
    }
    return edges;
}
