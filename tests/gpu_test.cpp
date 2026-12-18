#include "cpu.hpp"
#include "gpu.hpp"

#include <iostream>

int main() {
    for (const cv::Size size : {cv::Size(1, 1), cv::Size(1, 17), cv::Size(19, 1),
                                cv::Size(641, 479), cv::Size(1920, 1080)}) {
        // A crop with padding exercises uploads from non-contiguous OpenCV rows.
        cv::Mat canvas(size.height, size.width + 3, CV_8UC3);
        cv::randu(canvas, 0, 256);
        const cv::Mat input = canvas.colRange(1, size.width + 1);
        const cv::Mat gray = grayscale_cpu(input);
        for (bool blur : {false, true}) {
            const cv::Mat expected = blur ? blur_cpu(gray) : gray;
            const cv::Mat actual = process_gpu(input, blur);
            cv::Mat difference;
            cv::absdiff(expected, actual, difference);
            double maximum = 0;
            cv::Point location;
            cv::minMaxLoc(difference, nullptr, &maximum, nullptr, &location);
            std::cout << size << (blur ? " blur" : " grayscale")
                      << " max difference " << maximum << " at " << location << '\n';
            if (maximum != 0) {
                return 1;
            }
        }
    }
}
