#include "cpu.hpp"

#include <iostream>

int main() {
    const cv::Mat flat(17, 33, CV_8UC1, cv::Scalar(123));
    const cv::Mat step = (cv::Mat_<unsigned char>(1, 4) << 0, 0, 255, 255);
    const cv::Mat edges = (cv::Mat_<unsigned char>(1, 4) << 0, 255, 255, 0);
    const cv::Mat ramp = (cv::Mat_<unsigned char>(3, 3) <<
        0, 1, 2, 1, 2, 3, 2, 3, 4);
    // Both gradients are 8 at the center, 4 at the replicated corners.
    const cv::Mat magnitude = (cv::Mat_<unsigned char>(3, 3) <<
        6, 9, 6, 9, 11, 9, 6, 9, 6);
    for (int workers : {1, 4}) {
        if (cv::countNonZero(sobel_cpu(flat, workers)) ||
            cv::countNonZero(sobel_cpu(step, workers) != edges) ||
            cv::countNonZero(sobel_cpu(step.t(), workers) != edges.t()) ||
            cv::countNonZero(sobel_cpu(ramp, workers) != magnitude) ||
            cv::countNonZero(sobel_cpu(255 - ramp, workers) != magnitude)) {
            std::cerr << "Incorrect Sobel result with " << workers << " workers\n";
            return 1;
        }
    }
}
