#include "batch.hpp"

#include <chrono>
#include <future>
#include <iostream>
#include <opencv2/imgcodecs.hpp>

namespace {
std::promise<void> cpu_started;
std::promise<void> gpu_stopped;
bool inject_failure = false;

Measurement controlled_measure(const cv::Mat& input, Operation operation, Backend backend) {
    if (backend == Backend::Cpu) {
        static bool first_cpu = true;
        if (first_cpu) {
            first_cpu = false;
            cpu_started.set_value();
            // Keep the eight-job window full until recovery has drained the GPU queue.
            if (inject_failure && gpu_stopped.get_future().wait_for(std::chrono::seconds(10))
                                      != std::future_status::ready) {
                throw std::runtime_error("GPU recovery did not finish");
            }
        }
    } else {
        static bool first_gpu = true;
        if (first_gpu) {
            first_gpu = false;
            // Keep the GPU busy until the scheduler sends an image to the CPU.
            if (cpu_started.get_future().wait_for(std::chrono::seconds(5)) != std::future_status::ready) {
                throw std::runtime_error("CPU was never scheduled");
            }
            if (inject_failure) {
                gpu_stopped.set_value_at_thread_exit();
                // Exercise the real CUDA launch error path on the test device.
                // 65,536 block rows exceed its grid-y limit. The original job stays intact.
                return measure(cv::Mat::zeros(65536 * 16, 1, CV_8UC3), operation, backend);
            }
        }
    }
    return measure(input, operation, backend);
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 5 && argc != 6) return 1;
    inject_failure = std::string(argv[4]) == "fail";
    const int count = argc == 6 && !inject_failure ? 80 : 24;
    try {
        const std::filesystem::path input(argv[1]);
        std::filesystem::create_directory(input);
        for (int id = 1; id <= count; ++id) {
            const cv::Mat image(37, 51, CV_8UC3, cv::Scalar::all(id * 3));
            if (!cv::imwrite((input / std::to_string(100 + id)).string() + ".png", image)) {
                return 1;
            }
        }
        const int status = run_batch(input, argv[2], "blur", argc == 6 ? argv[5] : "auto", argv[3], controlled_measure);
        for (int id = 1; id <= count; ++id) {
            const auto path = std::filesystem::path(argv[2]) / (std::to_string(id) + ".png");
            const auto result = cv::imread(path.string(), cv::IMREAD_UNCHANGED);
            if (result.size() != cv::Size(51, 37) || result.type() != CV_8UC1 ||
                cv::countNonZero(result != id * 3)) {
                throw std::runtime_error("Wrong output for job " + std::to_string(id));
            }
        }
        return status;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
