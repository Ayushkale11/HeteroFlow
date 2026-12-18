#include "cpu.hpp"
#include "timing.hpp"

#include <chrono>
#include <iomanip>
#include <iostream>

struct Results {
    BlurKernel kernel;
    Samples filter{}, total{};
};

int main() {
    using Clock = std::chrono::steady_clock;
    std::cout << "width,height,kernel,trials,median_blur_ms,median_total_ms\n"
              << std::fixed << std::setprecision(6);
    cv::RNG random(123);
    for (const auto size : {cv::Size(320, 240), cv::Size(641, 479), cv::Size(1280, 720),
                            cv::Size(1920, 1080), cv::Size(3840, 2160)}) {
        cv::Mat input(size, CV_8UC3);
        random.fill(input, cv::RNG::UNIFORM, 0, 256);
        const cv::Mat expected = blur_cpu(grayscale_cpu(input));
        Results paths[] = {{BlurKernel::Basic}, {BlurKernel::Shared}};
        const int count = static_cast<int>(paths[0].total.size());
        // Warm both kernels, then alternate launch order on the same input.
        for (int trial = -2; trial < count; ++trial) {
            for (int i = 0; i < 2; ++i) {
                auto& path = paths[(trial + 2 + i) % 2];
                GpuTimes times;
                const auto start = Clock::now();
                const auto actual = process_gpu(input, Operation::Blur, &times, path.kernel);
                const auto elapsed = Clock::now() - start;
                if (cv::countNonZero(actual != expected)) {
                    std::cerr << "Incorrect blur at " << size << '\n';
                    return 1;
                }
                if (trial >= 0) {
                    path.filter[trial] = times.filter_ms;
                    path.total[trial] = std::chrono::duration<double, std::milli>(elapsed).count();
                }
            }
        }
        for (const auto& path : paths) {
            std::cout << size.width << ',' << size.height << ','
                      << (path.kernel == BlurKernel::Basic ? "basic" : "shared") << ','
                      << count << ',' << median(path.filter) << ',' << median(path.total) << '\n';
        }
    }
}
