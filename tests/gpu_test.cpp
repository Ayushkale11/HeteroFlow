#include "cpu.hpp"
#include "gpu.hpp"

#include <iostream>

int main() {
    for (const cv::Size size : {cv::Size(1, 1), cv::Size(1, 17), cv::Size(19, 1),
                                cv::Size(16, 16), cv::Size(17, 17), cv::Size(641, 479),
                                cv::Size(1920, 1080), cv::Size(3840, 2160)}) {
        // A crop with padding exercises uploads from non-contiguous OpenCV rows.
        cv::Mat canvas(size.height, size.width + 3, CV_8UC3);
        cv::randu(canvas, 0, 256);
        const cv::Mat input = canvas.colRange(1, size.width + 1);
        const cv::Mat gray = grayscale_cpu(input);
        const auto compare = [&](const char* name, const cv::Mat& expected, const cv::Mat& actual) {
            cv::Mat difference;
            cv::absdiff(expected, actual, difference);
            double maximum = 0;
            cv::Point location;
            cv::minMaxLoc(difference, nullptr, &maximum, nullptr, &location);
            std::cout << size << ' ' << name
                      << " max difference " << maximum << " at " << location << '\n';
            return maximum == 0;
        };
        const auto blurred = blur_cpu(gray);
        const auto basic = process_gpu(input, Operation::Blur, nullptr, BlurKernel::Basic);
        const auto shared = process_gpu(input, Operation::Blur, nullptr, BlurKernel::Shared);
        if (!compare("gray", gray, process_gpu(input, Operation::Grayscale)) ||
            !compare("basic blur", blurred, basic) || !compare("shared blur", blurred, shared) ||
            !compare("sobel", sobel_cpu(gray), process_gpu(input, Operation::Sobel))) {
            return 1;
        }
    }
}
