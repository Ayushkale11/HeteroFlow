#include "cpu.hpp"

#include <iostream>

int main() {
    const cv::Mat single(1, 1, CV_8UC1, cv::Scalar(123));
    if (blur_cpu(single).at<unsigned char>(0, 0) != 123) {
        std::cerr << "A single pixel must keep its brightness.\n";
        return 1;
    }

    cv::Mat impulse = cv::Mat::zeros(3, 3, CV_8UC1);
    impulse.at<unsigned char>(1, 1) = 255;
    const cv::Mat expected = (cv::Mat_<unsigned char>(3, 3) <<
        16, 32, 16,
        32, 64, 32,
        16, 32, 16);
    if (cv::countNonZero(blur_cpu(impulse) != expected)) {
        std::cerr << "Incorrect weights or rounding.\n";
        return 1;
    }

    const cv::Mat edge = (cv::Mat_<unsigned char>(1, 2) << 0, 255);
    const cv::Mat replicated = (cv::Mat_<unsigned char>(1, 2) << 64, 191);
    if (cv::countNonZero(blur_cpu(edge) != replicated)) {
        std::cerr << "Incorrect edge handling.\n";
        return 1;
    }
}
