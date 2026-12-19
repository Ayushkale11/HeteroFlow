#pragma once

#include "timing.hpp"

#include <filesystem>
#include <string>

void benchmark(const std::filesystem::path& profile, const std::filesystem::path& output, bool research = false);

int run_batch(const std::filesystem::path& input, const std::filesystem::path& output,
              const std::string& operation, const std::string& mode,
              const std::filesystem::path& profile, Execute execute = measure);
