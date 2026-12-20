#include "timing.hpp"
#include "workers.hpp"
#include "cpu.hpp"

#include <algorithm>
#include <cmath>
#include <chrono>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <vector>

Measurement measure(const cv::Mat& input, Operation operation, Backend backend) {
    Measurement result;
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    if (backend == Backend::Gpu || backend == Backend::GpuSharedBlur) {
#ifdef HETEROFLOW_CUDA
        const auto kernel = backend == Backend::GpuSharedBlur ? BlurKernel::Shared : BlurKernel::Basic;
        result.image = process_gpu(input, operation, &result.gpu, kernel);
#else
        throw std::runtime_error("GPU support requires a build with -DHETEROFLOW_CUDA=ON.");
#endif
    } else {
        const int workers = backend == Backend::Single ? 1 : ::workers::count();
        int gray_workers = 0;
        int filter_workers = workers;
        const cv::Mat gray = grayscale_cpu(input, workers, &gray_workers);
        if (operation == Operation::Sobel) {
            result.image = sobel_cpu(gray, workers, &filter_workers);
        } else if (operation == Operation::Blur) {
            result.image = blur_cpu(gray, workers, &filter_workers);
        } else {
            result.image = gray;
        }
        result.cpu_workers = std::min(gray_workers, filter_workers);
    }
    result.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    return result;
}

double median(Samples values) {
    std::sort(values.begin(), values.end());
    const auto middle = values.size() / 2;
    return (values[middle - 1] + values[middle]) / 2;
}

namespace {
constexpr int trials = Samples{}.size();

bool valid_time(double ms) {
    return std::isfinite(ms) && ms > 0;
}

struct Series {
    Backend backend;
    Samples total{}, upload{}, kernels{}, download{};
};

void calibrate_group(std::ostream& csv, const cv::Mat& input, const char* group, const std::string& name) {
    const auto operation = parse_operation(name);
    const cv::Mat reference = measure(input, operation, Backend::Single).image;
    std::vector<Series> paths{{Backend::Cpu}};
#ifdef HETEROFLOW_CUDA
    paths.push_back({Backend::Gpu});
#endif
    // Round -1 warms each backend. Alternate the first backend on successive rounds.
    for (int trial = -1; trial < trials; ++trial) {
        for (auto& path : paths) {
            const Measurement sample = measure(input, operation, path.backend);
            if (path.backend == Backend::Cpu && sample.cpu_workers != workers::count()) {
                throw std::runtime_error(workers::count() == 4 ? "Calibration requires four OpenMP workers" : "OpenMP did not supply the selected team");
            }
            if (cv::countNonZero(sample.image != reference)) {
                throw std::runtime_error("Calibration output differs from CPU reference");
            }
            if (trial < 0) {
                continue;
            }
            if (!valid_time(sample.total_ms) ||
                (path.backend == Backend::Gpu &&
                 (!valid_time(sample.gpu.upload_ms) || !valid_time(sample.gpu.kernels_ms) ||
                  !valid_time(sample.gpu.download_ms)))) {
                throw std::runtime_error("Invalid calibration timing");
            }
            path.total[trial] = sample.total_ms;
            path.upload[trial] = sample.gpu.upload_ms;
            path.kernels[trial] = sample.gpu.kernels_ms;
            path.download[trial] = sample.gpu.download_ms;
        }
        std::reverse(paths.begin(), paths.end());
    }
    for (const auto& path : paths) {
        const bool gpu = path.backend == Backend::Gpu;
        csv << group << ',' << input.cols << ',' << input.rows << ','
            << name << ',' << (gpu ? "gpu" : "cpu")
            << ',' << trials << ',' << median(path.total) << ',';
        if (gpu) {
            csv << median(path.upload) << ',' << median(path.kernels) << ','
                << median(path.download);
        } else {
            csv << ",,";
        }
        csv << '\n';
    }
}
} // namespace

std::string calibrate() {
    std::ostringstream csv;
    csv.exceptions(std::ios::badbit | std::ios::failbit);
    csv << "group,width,height,operation,backend,trials,median_total_ms,"
           "median_upload_ms,median_kernels_ms,median_download_ms\n"
        << std::fixed << std::setprecision(6);
    cv::RNG rng(42);
    struct Group {
        const char* name;
        int width;
        int height;
    };
    for (const Group group : {Group{"small", 320, 240}, Group{"medium", 1920, 1080},
                              Group{"large", 3840, 2160}}) {
        cv::Mat input(group.height, group.width, CV_8UC3);
        rng.fill(input, cv::RNG::UNIFORM, 0, 256);
        for (const auto* name : {"grayscale", "blur", "sobel"}) {
            calibrate_group(csv, input, group.name, name);
        }
    }
    return csv.str();
}
