#pragma once

#include "timing.hpp"

#include <filesystem>
#include <string>

enum class Benchmark { original, adaptive, comparison, ready, photos, congestion, pixels, pressure, operation, gray_validation, sobel_validation };
void benchmark(const std::filesystem::path& profile, const std::filesystem::path& output, Benchmark variant = Benchmark::original,
               const std::filesystem::path& inputs = {},
               const std::filesystem::path& automatic_profile = {});

int run_batch(const std::filesystem::path& input, const std::filesystem::path& output,
              const std::string& operation, const std::string& mode,
              const std::filesystem::path& profile, Execute execute = measure);
