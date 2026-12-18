#pragma once

#include "timing.hpp"

#include <filesystem>
#include <string>

int run_batch(const std::filesystem::path& input, const std::filesystem::path& output,
              const std::string& operation, const std::string& mode,
              const std::filesystem::path& profile, decltype(&measure) execute = measure);
