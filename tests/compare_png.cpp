#include <iostream>
#include <opencv2/imgcodecs.hpp>

int main(int argc, char* argv[]) {
    if (argc != 3) {
        return 1;
    }
    const cv::Mat expected = cv::imread(argv[1], cv::IMREAD_UNCHANGED);
    const cv::Mat actual = cv::imread(argv[2], cv::IMREAD_UNCHANGED);
    if (expected.empty() || actual.empty() || expected.size() != actual.size() ||
        expected.type() != CV_8UC1 || actual.type() != CV_8UC1 ||
        cv::countNonZero(expected != actual)) {
        std::cerr << argv[2] << " does not match " << argv[1] << '\n';
        return 1;
    }
}
