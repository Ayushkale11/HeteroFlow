#include "cpu.hpp"
#include "workers.hpp"
#include <opencv2/imgcodecs.hpp>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 25) return 2;
    const int selected = workers::automatic();
    std::vector<cv::Mat> images;
    for (int i = 1; i < argc; ++i) {
        auto image = cv::imread(argv[i]);
        if (image.empty()) return 3;
        images.push_back(image);
    }
    std::cout << "trial,workers,images,ms\n";
    for (int trial = 0; trial <= 18; ++trial) {
        std::vector<cv::Mat> refs;
        for (int arm = 0; arm < 2; ++arm) {
            int n = (trial + arm) % 2 ? 4 : selected;
            double elapsed = 0;
            for (int i = 0; i < 24; ++i) {
                int a, b;
                const auto& image = images[(i + trial) % 24];
                auto start = std::chrono::steady_clock::now();
                auto edges = sobel_cpu(grayscale_cpu(image,n,&a),n,&b);
                elapsed += std::chrono::duration<double,std::milli>(
                    std::chrono::steady_clock::now()-start).count();
                if (a != n || b != n) throw std::runtime_error("Unexpected worker count");
                if (!arm) refs.push_back(edges);
                else if (cv::norm(edges,refs[i],cv::NORM_INF) != 0)
                    throw std::runtime_error("Sobel mismatch");
            }
            if (trial) std::cout << trial << "," << n << ",24," << elapsed << std::endl;
        }
    }
}
