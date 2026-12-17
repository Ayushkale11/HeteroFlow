#include "cpu.hpp"

#include <iostream>

int main() {
    // A crop checks that the conversion respects the original row stride.
    cv::Mat canvas(2, 4, CV_8UC3, cv::Scalar::all(0));
    cv::Mat input = canvas.colRange(0, 3);
    input.at<cv::Vec3b>(0, 0) = {0, 0, 255};
    input.at<cv::Vec3b>(0, 1) = {0, 255, 0};
    input.at<cv::Vec3b>(0, 2) = {255, 0, 0};
    input.at<cv::Vec3b>(1, 0) = {0, 0, 0};
    input.at<cv::Vec3b>(1, 1) = {255, 255, 255};
    input.at<cv::Vec3b>(1, 2) = {0, 0, 128};

    const cv::Mat expected = (cv::Mat_<unsigned char>(2, 3) << 76, 150, 29, 0, 255, 38);
    const cv::Mat actual = grayscale_cpu(input);
    if (actual.type() != CV_8UC1 || actual.size() != expected.size() ||
        cv::countNonZero(actual != expected) != 0) {
        std::cerr << "Expected " << expected << ", got " << actual << '\n';
        return 1;
    }
}
