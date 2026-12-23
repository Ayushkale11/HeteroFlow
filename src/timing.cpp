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
#include <filesystem>
#include <opencv2/imgcodecs.hpp>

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

void calibrate_group(std::ostream& csv, const std::vector<cv::Mat>& inputs, const char* group, const std::string& name) {
    const auto operation = parse_operation(name);
    std::vector<cv::Mat> references;
    for (const auto& input : inputs) references.push_back(measure(input, operation, Backend::Single).image);
    std::vector<Series> paths{{Backend::Cpu}};
#ifdef HETEROFLOW_CUDA
    paths.push_back({Backend::Gpu});
#endif
    // Round -1 warms each backend. Alternate the first backend on successive rounds.
    for (int trial = -1; trial < trials; ++trial) {
        const size_t index = trial < 0 ? 0 : size_t(trial) % inputs.size();
        const auto& input = inputs[index];
        const auto& reference = references[index];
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
        csv << group << ',' << inputs[0].cols << ',' << inputs[0].rows << ','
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

std::string calibrate(const std::string& image_directory) {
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
        std::vector<cv::Mat> images;
        if (image_directory.empty()) images.push_back(input);
        else {
            std::vector<std::filesystem::path> paths;
            for (const auto& entry : std::filesystem::directory_iterator(std::filesystem::path(image_directory)/group.name))
                if (entry.is_regular_file()) paths.push_back(entry.path());
            std::sort(paths.begin(), paths.end());
            if (paths.empty() || paths.size() > 10) throw std::runtime_error("Each calibration group needs 1 to 10 images");
            for (const auto& path : paths) {
                auto image = cv::imread(path.string(), cv::IMREAD_COLOR);
                if (image.empty() || image.cols != group.width || image.rows != group.height)
                    throw std::runtime_error("Invalid calibration image or dimensions");
                images.push_back(image);
            }
        }
        for (const auto* name : {"grayscale", "blur", "sobel"}) {
            calibrate_group(csv, images, group.name, name);
        }
    }
    return csv.str();
}
