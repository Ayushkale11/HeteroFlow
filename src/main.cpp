#include "timing.hpp"
#include "batch.hpp"
#include "workers.hpp"

#include <cerrno>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <string>
#include <stdexcept>
#include <system_error>
#include <unistd.h>

namespace {
std::string extension_of(const std::filesystem::path& path) {
    auto extension = path.extension().string();
    for (char& letter : extension) {
        letter = static_cast<char>(std::tolower(static_cast<unsigned char>(letter)));
    }
    return extension;
}

// Create the temporary file beside the destination so rename is atomic.
void save_calibration(const std::filesystem::path& output, const std::string& csv) {
    const auto status = std::filesystem::symlink_status(output);
    if (std::filesystem::exists(status) && !std::filesystem::is_regular_file(status)) {
        throw std::runtime_error("Calibration output must be a regular file");
    }
    std::string temporary = output.string() + ".tmp.XXXXXX";
    const int fd = mkstemp(temporary.data());
    if (fd < 0) {
        throw std::system_error(errno, std::generic_category(), "Create calibration file");
    }
    size_t offset = 0;
    int error = 0;
    while (offset < csv.size()) {
        const auto written = write(fd, csv.data() + offset, csv.size() - offset);
        if (written < 0 && errno == EINTR) {
            continue;
        }
        if (written <= 0) {
            error = written < 0 ? errno : EIO;
            break;
        }
        offset += written;
    }
    if (!error && fsync(fd) != 0) {
        error = errno;
    }
    if (close(fd) != 0 && !error) {
        error = errno;
    }
    if (!error && std::rename(temporary.c_str(), output.c_str()) != 0) {
        error = errno;
    }
    if (error) {
        unlink(temporary.c_str());
        throw std::system_error(error, std::generic_category(), "Save calibration file");
    }
}
} // namespace

int main(int argc, char* argv[]) {
    if (argc == 2 && std::string(argv[1]) == "--worker-count") {
        std::cout << workers::automatic() << '\n';
        return 0;
    }
    if (argc >= 2 && std::string(argv[1]) == "--threads") {
        if (argc < 4 || std::string(argv[2]) != "auto") {
            std::cerr << "Usage: heteroflow --threads auto <command or image arguments>\n";
            return 1;
        }
        workers::team = workers::automatic();
        argv += 2;
        argc -= 2;
    }
    const std::string operation = argc >= 4 ? argv[3] : "grayscale";
    const std::string backend = argc >= 5 ? argv[4] : "1";
    try {
        const std::string command = argc > 1 ? argv[1] : "";
        if (command == "--benchmark-threads") {
            if (argc != 6)
                throw std::runtime_error("Usage: heteroflow --benchmark-threads <four.csv> <auto.csv> <images> <output>");
            benchmark(argv[2], argv[5], Benchmark::sobel_validation, argv[4], argv[3]);
            return 0;
        }
        if (command == "--benchmark-photos" || command == "--benchmark-congestion" ||
            command == "--benchmark-pixels" || command == "--benchmark-pressure" ||
            command == "--benchmark-operation" || command == "--benchmark-gray-validation" || command == "--benchmark-sobel-validation") {
            if (argc != 5)
                throw std::runtime_error("Usage: heteroflow --benchmark-photos|--benchmark-congestion|--benchmark-pixels|--benchmark-pressure|--benchmark-operation|--benchmark-gray-validation|--benchmark-sobel-validation <calibration.csv> <input-dir> <new-dir>");
            auto variant = Benchmark::photos;
            if (command == "--benchmark-congestion") variant = Benchmark::congestion;
            if (command == "--benchmark-pixels") variant = Benchmark::pixels;
            if (command == "--benchmark-pressure") variant = Benchmark::pressure;
            if (command == "--benchmark-operation") variant = Benchmark::operation;
            if (command == "--benchmark-gray-validation") variant = Benchmark::gray_validation;
            if (command == "--benchmark-sobel-validation") variant = Benchmark::sobel_validation;
            benchmark(argv[2], argv[4], variant, argv[3]);
            return 0;
        }
        if (command == "--benchmark" || command == "--benchmark-adaptive" ||
            command == "--benchmark-compare" || command == "--benchmark-ready") {
            if (argc != 4) {
                throw std::runtime_error("Usage: heteroflow --benchmark|--benchmark-adaptive|--benchmark-compare|--benchmark-ready <calibration.csv> <new-dir>");
            }
            const auto variant = command == "--benchmark-ready" ? Benchmark::ready :
                                 command == "--benchmark-compare" ? Benchmark::comparison :
                                 command == "--benchmark-adaptive" ? Benchmark::adaptive :
                                                                     Benchmark::original;
            benchmark(argv[2], argv[3], variant);
            return 0;
        }
        if (argc >= 2 && std::string(argv[1]) == "--batch") {
            if (argc != 6 && argc != 7) {
                throw std::runtime_error("Usage: heteroflow --batch <input-dir> <output-dir> "
                                         "grayscale|blur|sobel auto|service|cpu|gpu|adaptive|wait-only|work-only|total-error|split|balanced|ready|guarded|dynamic|pixel|pixel-dynamic|pressure|pixel-pressure|operation [calibration.csv]");
            }
            return run_batch(argv[2], argv[3], argv[4], argv[5], argc == 7 ? argv[6] : "");
        }
        if (command == "--calibrate-images") {
            if (argc != 4) throw std::runtime_error("Usage: --calibrate-images <groups-directory> <output.csv>");
            save_calibration(argv[3], calibrate(argv[2]));
            return 0;
        }
        if (argc >= 2 && std::string(argv[1]) == "--calibrate") {
            if (argc > 3 || (argc == 3 && extension_of(argv[2]) != ".csv")) {
                throw std::runtime_error("Usage: heteroflow --calibrate [output.csv]");
            }
            const auto csv = calibrate();
            if (argc == 3) {
                save_calibration(argv[2], csv);
            } else if (!(std::cout << csv << std::flush)) {
                throw std::runtime_error("Failed to write calibration CSV to standard output");
            }
            return 0;
        }
        if (argc < 3 || argc > 5 ||
            (backend != "1" && backend != "4" && backend != "cpu" && backend != "gpu" &&
             !(backend == "gpu-shared" && operation == "blur"))) {
            std::cerr << "Usage: heteroflow <input-image> <output.png> [grayscale|blur|sobel] [1|4|cpu|gpu]\n"
                         "       heteroflow <input-image> <output.png> blur gpu-shared\n"
                         "       heteroflow --calibrate [output.csv]\n"
                         "       heteroflow --benchmark|--benchmark-adaptive|--benchmark-compare|--benchmark-ready <calibration.csv> <new-dir>\n"
                         "       heteroflow --benchmark-photos|--benchmark-congestion|--benchmark-pixels|--benchmark-pressure|--benchmark-operation|--benchmark-gray-validation|--benchmark-sobel-validation <calibration.csv> <input-dir> <new-dir>\n"
                         "       heteroflow --batch <input-dir> <output-dir> grayscale|blur|sobel auto|service|cpu|gpu|adaptive|wait-only|work-only|total-error|split|balanced|ready|guarded|dynamic|pixel|pixel-dynamic|pressure|pixel-pressure|operation [calibration.csv]\n";
            return 1;
        }
        const auto filter = parse_operation(operation);
        const std::filesystem::path output(argv[2]);
        if (extension_of(output) != ".png") {
            std::cerr << "Choose a PNG output filename.\n";
            return 1;
        }
        if (std::filesystem::exists(output) && std::filesystem::equivalent(argv[1], output)) {
            std::cerr << "Choose a different output file to preserve the input.\n";
            return 1;
        }

        const cv::Mat input = cv::imread(argv[1], cv::IMREAD_COLOR);
        if (input.empty()) {
            std::cerr << "Cannot read image: " << argv[1] << '\n';
            return 1;
        }
        std::cout << "Width: " << input.cols << ", height: " << input.rows
                  << ", channels: " << input.channels() << '\n';

        if (backend == "4") workers::team = 4;
        Backend mode = Backend::Cpu;
        if (backend == "1") {
            mode = Backend::Single;
        } else if (backend == "gpu") {
            mode = Backend::Gpu;
        } else if (backend == "gpu-shared") {
            mode = Backend::GpuSharedBlur;
        }
        const auto result = measure(input, filter, mode);
        std::cout << "Processing: " << result.total_ms << " ms\n";
        if (mode == Backend::Gpu || mode == Backend::GpuSharedBlur) {
            std::cout << "Upload: " << result.gpu.upload_ms << " ms, kernels: "
                      << result.gpu.kernels_ms << " ms, download: " << result.gpu.download_ms << " ms\n";
        } else {
            std::cout << "CPU workers: " << result.cpu_workers << '\n';
        }
        if (!cv::imwrite(argv[2], result.image)) {
            std::cerr << "Cannot write image: " << argv[2] << '\n';
            return 1;
        }
        std::cout << "Saved " << operation << " image to " << argv[2] << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
