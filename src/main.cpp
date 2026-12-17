#include "cpu.hpp"

#include <filesystem>
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <string>

int main(int argc, char* argv[]) {
    const std::string operation = argc >= 4 ? argv[3] : "grayscale";
    const std::string threads = argc >= 5 ? argv[4] : "1";
    if (argc < 3 || argc > 5 || (operation != "grayscale" && operation != "blur") ||
        (threads != "1" && threads != "4")) {
        std::cerr << "Usage: heteroflow <input-image> <output.png> [grayscale|blur] [1|4]\n";
        return 1;
    }

    try {
        const std::filesystem::path output(argv[2]);
        if (output.extension() != ".png" && output.extension() != ".PNG") {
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

        const int workers = std::stoi(threads);
        const cv::Mat gray = grayscale_cpu(input, workers);
        const cv::Mat result = operation == "blur" ? blur_cpu(gray, workers) : gray;
        if (!cv::imwrite(argv[2], result)) {
            std::cerr << "Cannot write image: " << argv[2] << '\n';
            return 1;
        }
        std::cout << "Saved " << operation << " image to " << argv[2] << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
