#include "cpu.hpp"

#include <iostream>
#include <omp.h>

int main() {
    // Odd dimensions exercise uneven row groups, including the final row.
    cv::Mat input(479, 641, CV_8UC3);
    cv::randu(input, 0, 256);
    const cv::Mat gray = grayscale_cpu(input);
    const cv::Mat blurred = blur_cpu(gray);

    constexpr int requested = 4;
    int gray_workers = 0;
    int blur_workers = 0;
    int sobel_workers = 0;
    const cv::Mat parallel_gray = grayscale_cpu(input, requested, &gray_workers);
    const cv::Mat parallel_blur = blur_cpu(parallel_gray, requested, &blur_workers);
    const cv::Mat parallel_edges = sobel_cpu(parallel_gray, requested, &sobel_workers);
    std::cout << "Grayscale workers: " << gray_workers
              << ", blur workers: " << blur_workers << ", Sobel workers: " << sobel_workers << '\n';

    if (cv::countNonZero(gray != parallel_gray) ||
        cv::countNonZero(blurred != parallel_blur) ||
        cv::countNonZero(sobel_cpu(gray) != parallel_edges)) {
        std::cerr << "Output differs from the single-threaded reference.\n";
        return 1;
    }
    if (gray_workers == requested && blur_workers == requested && sobel_workers == requested) {
        return 0;
    }
    if (omp_get_thread_limit() < requested) {
        std::cout << "Skipping four-worker check because the OpenMP thread limit is "
                  << omp_get_thread_limit() << '\n';
        return 77;
    }
    std::cerr << "Expected four workers in all three operations.\n";
    return 1;
}
