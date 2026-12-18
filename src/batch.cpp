#include "batch.hpp"

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <mutex>
#include <opencv2/imgcodecs.hpp>
#include <sstream>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace {
using Clock = std::chrono::steady_clock;
using Milliseconds = std::chrono::duration<double, std::milli>;

struct Costs {
    double cpu = 0;
    double gpu = 0;
};
using Profile = std::map<std::string, Costs>;

std::string group_for(size_t pixels) {
    if (pixels <= 640 * 480) {
        return "small";
    }
    return pixels <= 1920 * 1080 ? "medium" : "large";
}

Profile load_profile(const fs::path& path, const std::string& operation) {
    Profile profile;
    if (path.empty()) {
        return profile;
    }
    std::ifstream file(path);
    std::string line;
    if (!std::getline(file, line) ||
        line.find("group,width,height,operation,backend,trials,median_total_ms,") != 0) {
        throw std::runtime_error("Cannot read Week 4 calibration header");
    }
    while (std::getline(file, line)) {
        std::istringstream row(line);
        std::string fields[7];
        for (auto& field : fields) {
            if (!std::getline(row, field, ',')) {
                throw std::runtime_error("Incomplete calibration row");
            }
        }
        if (fields[3] != operation) {
            continue;
        }
        const auto& group = fields[0];
        const auto& backend = fields[4];
        size_t consumed = 0;
        const double ms = std::stod(fields[6], &consumed);
        if (consumed != fields[6].size() || !std::isfinite(ms) || ms <= 0 || ms > 86400000 ||
            (group != "small" && group != "medium" && group != "large") ||
            (backend != "gpu" && backend != "cpu")) {
            throw std::runtime_error("Invalid calibration row");
        }
        auto& cost = backend == "gpu" ? profile[group].gpu : profile[group].cpu;
        if (cost != 0) {
            throw std::runtime_error("Duplicate calibration row");
        }
        cost = ms;
    }
    if (file.bad()) {
        throw std::runtime_error("Failed to read calibration data");
    }
    return profile;
}

struct Job {
    size_t id = 0;
    std::string name, group, reason;
    cv::Mat input;
    Clock::time_point enqueued;
    Costs wait, estimate;
    bool gpu = false;
    Measurement result;
    double latency = 0;
};

struct Lane {
    std::deque<Job> pending;
    Clock::time_point expected_finish{};

    double wait_ms(Clock::time_point now, const Profile& profile, bool gpu) const {
        double wait = std::max(0.0, Milliseconds(expected_finish - now).count());
        for (const auto& job : pending) {
            const auto& cost = profile.at(job.group);
            wait += gpu ? cost.gpu : cost.cpu;
        }
        return wait;
    }
};

class Scheduler {
    Profile profile;
    const bool blur;
    const std::string mode;
    const decltype(&measure) execute;
    Lane cpu, gpu;
    std::deque<Job> completed;
    std::mutex mutex;
    std::condition_variable changed;
    bool stopping = false;
    bool gpu_available = false;
    std::exception_ptr failure;
    std::thread cpu_thread, gpu_thread;

    void worker(bool on_gpu) {
        try {
            auto& lane = on_gpu ? gpu : cpu;
            std::unique_lock lock(mutex);
            while (true) {
                changed.wait(lock, [&] { return stopping || !lane.pending.empty(); });
                if (stopping) {
                    return;
                }
                Job job = std::move(lane.pending.front());
                lane.pending.pop_front();
                auto& costs = profile.at(job.group);
                double& service = on_gpu ? costs.gpu : costs.cpu;
                lane.expected_finish = Clock::now() +
                    std::chrono::duration_cast<Clock::duration>(Milliseconds(service));
                lock.unlock();
                try {
                    job.result = execute(job.input, blur, on_gpu ? Backend::Gpu : Backend::Cpu);
                } catch (const std::exception& error) {
                    if (!on_gpu) {
                        throw;
                    }
                    std::cerr << "CUDA failed, retrying on CPU: " << error.what() << '\n';
                    lock.lock();
                    gpu_available = false;
                    gpu.expected_finish = {};
                    gpu.pending.push_front(std::move(job));
                    while (!gpu.pending.empty()) {
                        auto& retry = gpu.pending.front();
                        retry.gpu = false;
                        retry.reason = "cuda_fallback";
                        cpu.pending.push_back(std::move(retry));
                        gpu.pending.pop_front();
                    }
                    changed.notify_all();
                    return;
                }
                job.latency = Milliseconds(Clock::now() - job.enqueued).count();
                lock.lock();
                lane.expected_finish = {};
                const double sample = job.result.total_ms;
                service = service > 0 ? 0.8 * service + 0.2 * sample : sample;
                completed.push_back(std::move(job));
                changed.notify_all();
            }
        } catch (...) {
            std::lock_guard lock(mutex);
            failure = std::current_exception();
            changed.notify_all();
        }
    }

public:
    Scheduler(Profile costs, bool apply_blur, const std::string& requested, decltype(&measure) run)
        : profile(std::move(costs)), blur(apply_blur), mode(requested), execute(run) {}

    void start() {
        cpu_thread = std::thread(&Scheduler::worker, this, false);
#ifdef HETEROFLOW_CUDA
        if (mode == "gpu" || (mode == "auto" && !profile.empty())) {
            try {
                measure(cv::Mat::zeros(16, 16, CV_8UC3), blur, Backend::Gpu);
                gpu_available = true;
            } catch (const std::exception& error) {
                std::cerr << "GPU unavailable: " << error.what() << '\n';
            }
        }
#endif
        if (gpu_available) {
            gpu_thread = std::thread(&Scheduler::worker, this, true);
        } else if (mode == "gpu") {
            throw std::runtime_error("Forced GPU mode requires a working CUDA device");
        }
    }

    ~Scheduler() {
        {
            std::lock_guard lock(mutex);
            stopping = true;
        }
        changed.notify_all();
        if (cpu_thread.joinable()) cpu_thread.join();
        if (gpu_thread.joinable()) gpu_thread.join();
    }

    void submit(Job job) {
        std::lock_guard lock(mutex);
        if (failure) std::rethrow_exception(failure);
        const auto& cost = profile[job.group];
        job.enqueued = Clock::now();
        job.wait.cpu = cpu.wait_ms(job.enqueued, profile, false);
        job.wait.gpu = gpu.wait_ms(job.enqueued, profile, true);
        if (cost.cpu > 0) job.estimate.cpu = job.wait.cpu + cost.cpu;
        if (gpu_available && cost.gpu > 0) job.estimate.gpu = job.wait.gpu + cost.gpu;

        if (mode == "cpu") {
            job.reason = "forced_cpu";
        } else if (mode == "auto" && !cost.gpu) {
            job.reason = "uncalibrated";
        } else if (!gpu_available) {
            job.reason = "gpu_unavailable";
        } else if (mode == "gpu") {
            job.gpu = true;
            job.reason = "forced_gpu";
        } else if (!cost.cpu) {
            job.reason = "uncalibrated";
        } else if (job.estimate.cpu <= job.estimate.gpu) {
            job.reason = "cpu_sooner";
        } else if (job.estimate.cpu <= job.estimate.gpu * 1.05) {
            job.reason = "within_5_percent";
        } else {
            job.gpu = true;
            job.reason = "gpu_sooner";
        }
        auto& lane = job.gpu ? gpu : cpu;
        lane.pending.push_back(std::move(job));
        changed.notify_all();
    }

    Job take() {
        std::unique_lock lock(mutex);
        changed.wait(lock, [&] { return failure || !completed.empty(); });
        if (failure) std::rethrow_exception(failure);
        Job job = std::move(completed.front());
        completed.pop_front();
        return job;
    }
};

std::string csv_name(const std::string& name) {
    std::ostringstream out;
    out << std::quoted(name, '"', '"');
    return out.str();
}
} // namespace

int run_batch(const fs::path& input, const fs::path& output, const std::string& operation,
              const std::string& mode, const fs::path& profile, decltype(&measure) execute) {
    if ((operation != "grayscale" && operation != "blur") ||
        (mode != "auto" && mode != "cpu" && mode != "gpu")) {
        throw std::runtime_error("Invalid batch operation or mode");
    }
    std::vector<fs::path> files;
    for (const auto& entry : fs::directory_iterator(input)) {
        auto ext = entry.path().extension().string();
        for (char& c : ext) c = std::tolower(static_cast<unsigned char>(c));
        if (entry.is_regular_file() && (ext == ".jpg" || ext == ".jpeg" || ext == ".png")) {
            files.push_back(entry.path());
        }
    }
    if (files.empty()) throw std::runtime_error("No PNG or JPEG images found");
    std::sort(files.begin(), files.end());
    Scheduler scheduler(load_profile(profile, operation), operation == "blur", mode, execute);
    scheduler.start();
    if (!fs::create_directories(output)) {
        throw std::runtime_error("Choose a new batch output directory");
    }
    std::ofstream log;
    log.exceptions(std::ios::failbit | std::ios::badbit);
    log.open(output / "decisions.csv");
    log << "id,input,width,height,operation,cpu_wait_ms,gpu_wait_ms,cpu_estimate_ms,"
           "gpu_estimate_ms,backend,reason,service_ms,latency_ms,output\n";
    size_t outstanding = 0;
    size_t skipped = 0;
    auto save_next = [&] {
        auto job = scheduler.take();
        const auto filename = std::to_string(job.id) + ".png";
        if (!cv::imwrite((output / filename).string(), job.result.image)) {
            throw std::runtime_error("Failed to save " + filename);
        }
        log << job.id << ',' << csv_name(job.name) << ',' << job.input.cols << ','
            << job.input.rows << ',' << operation << ',' << job.wait.cpu << ',' << job.wait.gpu << ',';
        if (job.estimate.cpu) log << job.estimate.cpu;
        log << ',';
        if (job.estimate.gpu) log << job.estimate.gpu;
        log << ',' << (job.gpu ? "gpu" : "cpu") << ',' << job.reason << ','
            << job.result.total_ms << ',' << job.latency << ',' << filename << '\n';
        --outstanding;
    };
    constexpr size_t max_in_flight = 8;
    for (size_t i = 0; i < files.size(); ++i) {
        if (outstanding == max_in_flight) save_next();
        Job job;
        job.id = i + 1;
        job.name = files[i].filename().string();
        try {
            job.input = cv::imread(files[i].string(), cv::IMREAD_COLOR);
        } catch (const cv::Exception& error) {
            std::cerr << error.what() << '\n';
        }
        if (job.input.empty()) {
            log << job.id << ',' << csv_name(job.name) << ",,," << operation << ",,,,,,decode_error,,,\n";
            ++skipped;
            continue;
        }
        job.group = group_for(job.input.total());
        scheduler.submit(std::move(job));
        ++outstanding;
    }
    while (outstanding) save_next();
    log.close();
    std::cout << "Saved " << files.size() - skipped << " images, skipped " << skipped
              << ". Log: " << output / "decisions.csv" << '\n';
    return skipped == files.size() ? 1 : 0;
}
