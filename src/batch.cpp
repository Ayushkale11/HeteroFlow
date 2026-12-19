#include "batch.hpp"
#include "uncertainty.hpp"

#include <algorithm>
#include <chrono>
#include <charconv>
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
#include <random>
#include <sstream>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace {
using Clock = std::chrono::steady_clock;
using Milliseconds = std::chrono::duration<double, std::milli>;
constexpr size_t max_in_flight = 8;

struct Costs {
    double cpu = 0;
    double gpu = 0;
};
struct Calibration : Costs {
    bool paired = false;
};
using Profile = std::map<std::string, Calibration>;

std::string group_for(size_t pixels) {
    if (pixels <= 640 * 480) {
        return "small";
    }
    return pixels <= 1920 * 1080 ? "medium" : "large";
}

Profile load_profile(const fs::path& path, const std::string& operation) {
    if (path.empty()) {
        return {};
    }
    std::ifstream file(path);
    std::string line;
    auto read_line = [&]() {
        if (!std::getline(file, line)) return false;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        return true;
    };
    if (!read_line() ||
        line != "group,width,height,operation,backend,trials,median_total_ms,"
                "median_upload_ms,median_kernels_ms,median_download_ms") {
        throw std::runtime_error("Cannot read Week 4 calibration header");
    }
    auto positive = [](const std::string& field) {
        int value = 0;
        const auto end = field.data() + field.size();
        const auto parsed = std::from_chars(field.data(), end, value);
        if (parsed.ec != std::errc{} || parsed.ptr != end || value <= 0)
            throw std::runtime_error("Invalid calibration dimension or trial count");
        return value;
    };
    auto timing = [](const std::string& field) {
        double value = 0;
        const auto end = field.data() + field.size();
        const auto parsed = std::from_chars(field.data(), end, value);
        if (parsed.ec != std::errc{} || parsed.ptr != end || !std::isfinite(value) ||
            value < 0 || value > 86400000)
            throw std::runtime_error("Invalid calibration timing");
        return value;
    };
    std::map<std::string, Profile> profiles;
    while (read_line()) {
        // Keep the final empty download field in CPU rows.
        if (std::count(line.begin(), line.end(), ',') != 9)
            throw std::runtime_error("Expected ten calibration fields");
        line += ',';
        std::istringstream row(line);
        std::string fields[10];
        for (auto& field : fields) {
            if (!std::getline(row, field, ',')) {
                throw std::runtime_error("Incomplete calibration row");
            }
        }
        parse_operation(fields[3]);
        const auto& group = fields[0];
        const auto& backend = fields[4];
        const double ms = timing(fields[6]);
        positive(fields[5]);
        if (ms == 0 || group != group_for(size_t(positive(fields[1])) * positive(fields[2])) ||
            (backend != "gpu" && backend != "cpu")) {
            throw std::runtime_error("Invalid calibration row");
        }
        for (int i = 7; i < 10; ++i) {
            if (backend == "gpu") timing(fields[i]);
            else if (!fields[i].empty()) throw std::runtime_error("Unexpected CPU stage timing");
        }
        auto& costs = profiles[fields[3]][group];
        auto& cost = backend == "gpu" ? costs.gpu : costs.cpu;
        if (cost != 0) {
            throw std::runtime_error("Duplicate calibration row");
        }
        cost = ms;
        // Learning a CPU time during this batch cannot complete a partial profile.
        costs.paired = costs.cpu > 0 && costs.gpu > 0;
    }
    if (file.bad()) {
        throw std::runtime_error("Failed to read calibration data");
    }
    if (profiles.empty()) throw std::runtime_error("Empty calibration data");
    return profiles[operation];
}

struct Job {
    size_t id = 0;
    std::string name, group, reason;
    cv::Mat input;
    Clock::time_point enqueued;
    Costs wait, estimate;
    uncertainty::Prediction cpu_prediction, gpu_prediction;
    double decision_us = 0;
    size_t tick = 0;
    bool predicted = false;
    bool gpu = false;
    Measurement result;
    double latency = 0;
    double queue_ms = 0;
};

struct Lane {
    std::deque<Job> pending;
    Clock::time_point expected_finish{};
    uncertainty::Model model;

    size_t state() const {
        return uncertainty::state(expected_finish != Clock::time_point{}, pending.size());
    }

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
    const Operation filter;
    const std::string mode;
    const Execute execute;
    const uncertainty::Policy policy;
    size_t completions = 0;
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
                const auto started = Clock::now();
                job.queue_ms = Milliseconds(started - job.enqueued).count();
                lane.expected_finish = started +
                    std::chrono::duration_cast<Clock::duration>(Milliseconds(service));
                lock.unlock();
                try {
                    job.result = execute(job.input, filter, on_gpu ? Backend::Gpu : Backend::Cpu);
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
                if (job.id != 0) {
                    ++completions;
                    // The chosen device alone supplies a label. CPU retries include time
                    // spent on a different lane, so never feed them to the error model.
                    if (job.predicted && job.reason != "cuda_fallback") {
                        lane.model.observe(policy, on_gpu ? job.gpu_prediction : job.cpu_prediction,
                                           on_gpu ? job.wait.gpu : job.wait.cpu,
                                           on_gpu ? job.estimate.gpu : job.estimate.cpu,
                                           job.queue_ms, job.latency, completions);
                    }
                    service = service > 0 ? 0.8 * service + 0.2 * sample : sample;
                }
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
    Scheduler(Profile costs, Operation operation, const std::string& requested, Execute run)
        : profile(std::move(costs)), filter(operation), mode(requested), execute(run),
          policy(uncertainty::policy(requested)) {}

    void start() {
        cpu_thread = std::thread(&Scheduler::worker, this, false);
#ifdef HETEROFLOW_CUDA
        if (mode == "gpu" || (mode != "cpu" && !profile.empty())) {
            try {
                measure(cv::Mat::zeros(16, 16, CV_8UC3), filter, Backend::Gpu);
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

    // Warm the actual worker threads and their thread-local buffers before timing.
    void warm_up(const cv::Mat& largest) {
        if (mode != "cpu" && !gpu_available) {
            throw std::runtime_error("Benchmark requires a working CUDA device");
        }
        for (bool on_gpu : {false, true}) {
            if ((on_gpu && mode == "cpu") || (!on_gpu && mode == "gpu")) continue;
            Job job;
            job.input = largest;
            job.group = group_for(largest.total());
            job.gpu = on_gpu;
            job.enqueued = Clock::now();
            {
                std::lock_guard lock(mutex);
                auto& lane = on_gpu ? gpu : cpu;
                lane.pending.push_back(std::move(job));
            }
            changed.notify_all();
            auto done = take();
            if (done.gpu != on_gpu || (!on_gpu && done.result.cpu_workers != 4)) {
                throw std::runtime_error("Benchmark warm-up failed");
            }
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
        const bool ignore_wait = mode == "service";
        if (cost.cpu > 0) job.estimate.cpu = cost.cpu + (ignore_wait ? 0 : job.wait.cpu);
        if (gpu_available && cost.gpu > 0) {
            job.estimate.gpu = cost.gpu + (ignore_wait ? 0 : job.wait.gpu);
        }

        job.tick = completions;
        Costs score = job.estimate;
        if (policy != uncertainty::Policy::none && gpu_available && cost.paired) {
            job.predicted = true;
            const auto size = uncertainty::resolution(job.input.total());
            job.cpu_prediction = cpu.model.predict(policy, cpu.state(), size, score.cpu, completions);
            job.gpu_prediction = gpu.model.predict(policy, gpu.state(), size, score.gpu, completions);
            score = {job.cpu_prediction.score, job.gpu_prediction.score};
        }
        if (mode == "cpu") {
            job.reason = "forced_cpu";
        } else if (mode != "gpu" && !cost.paired) {
            job.reason = "uncalibrated";
        } else if (!gpu_available) {
            job.reason = "gpu_unavailable";
        } else if (mode == "gpu") {
            job.gpu = true;
            job.reason = "forced_gpu";
        } else if (score.cpu <= score.gpu) {
            job.reason = "cpu_sooner";
        } else if (score.cpu <= score.gpu * 1.05) {
            job.reason = "within_5_percent";
        } else {
            job.gpu = true;
            job.reason = "gpu_sooner";
        }
        job.decision_us = std::chrono::duration<double, std::micro>(Clock::now() - job.enqueued).count();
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

void prediction_header(std::ostream& out) {
    out << ",decision_us,completed";
    for (const auto* device : {"cpu", "gpu"}) {
        for (const auto* field : {"state", "score_ms", "wait_margin_ms", "wait_source", "wait_age",
                                  "work_margin_ms", "work_source", "work_age", "total_margin_ms",
                                  "total_source", "total_age"}) {
            out << ',' << device << '_' << field;
        }
    }
}

void prediction_fields(std::ostream& out, const Job& job) {
    out << ',' << job.decision_us << ',' << job.tick;
    if (!job.predicted) {
        out << std::string(22, ',');
        return;
    }
    for (const auto* p : {&job.cpu_prediction, &job.gpu_prediction}) {
        out << ',' << p->queue << ',' << p->score;
        for (auto margin : {p->wait, p->work, p->total})
            out << ',' << margin.ms << ',' << margin.source << ',' << margin.age;
    }
}

std::string csv_name(const std::string& name) {
    std::ostringstream out;
    out << std::quoted(name, '"', '"');
    return out.str();
}
} // namespace

int run_batch(const fs::path& input, const fs::path& output, const std::string& operation,
              const std::string& mode, const fs::path& profile, Execute execute) {
    const auto filter = parse_operation(operation);
    const bool research = uncertainty::policy(mode) != uncertainty::Policy::none;
    if (!research && mode != "auto" && mode != "service" && mode != "cpu" && mode != "gpu") {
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
    Scheduler scheduler(load_profile(profile, operation), filter, mode, execute);
    scheduler.start();
    if (!fs::create_directories(output)) {
        throw std::runtime_error("Choose a new batch output directory");
    }
    std::ofstream log;
    log.exceptions(std::ios::failbit | std::ios::badbit);
    log.open(output / "decisions.csv");
    log << "id,input,width,height,operation,cpu_wait_ms,gpu_wait_ms,cpu_estimate_ms,"
           "gpu_estimate_ms,backend,reason,service_ms,latency_ms,output";
    if (research) {
        log << std::setprecision(12) << ",queue_ms";
        prediction_header(log);
    }
    log << '\n';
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
            << job.result.total_ms << ',' << job.latency << ',' << filename;
        if (research) {
            log << ',' << job.queue_ms;
            prediction_fields(log, job);
        }
        log << '\n';
        --outstanding;
    };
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
            log << job.id << ',' << csv_name(job.name) << ",,," << operation << ",,,,,,decode_error,,,";
            if (research) log << std::string(25, ',');
            log << '\n';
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

namespace {
void time_workload(const std::vector<cv::Mat>& images, const std::vector<cv::Mat>& references,
                   const Profile& profile, const std::string& operation, const std::string& mode,
                   size_t window, int repeat, std::ostream& jobs, std::ostream& runs, bool research) {
    Scheduler scheduler(profile, parse_operation(operation), mode, measure);
    scheduler.start();
    const auto largest = std::max_element(images.begin(), images.end(), [](const auto& a, const auto& b) {
        return a.total() < b.total();
    });
    scheduler.warm_up(*largest);

    std::vector<Job> finished;
    finished.reserve(images.size());
    const auto start = Clock::now();
    for (size_t i = 0; i < images.size(); ++i) {
        if (i - finished.size() == window) {
            finished.push_back(scheduler.take());
        }
        Job job;
        job.id = i + 1;
        job.input = images[i];
        job.group = group_for(images[i].total());
        scheduler.submit(std::move(job));
    }
    while (finished.size() < images.size()) {
        finished.push_back(scheduler.take());
    }
    const double elapsed = std::chrono::duration<double>(Clock::now() - start).count();

    // Validation, sorting, and CSV writes are outside the timed region.
    const char* workload = window == 1 ? "serial" : "burst";
    std::vector<double> latencies;
    size_t gpu_jobs = 0;
    for (const auto& job : finished) {
        if (job.reason == "cuda_fallback" || job.reason == "gpu_unavailable" ||
            (!job.gpu && job.result.cpu_workers != 4)) {
            throw std::runtime_error("Processor availability changed during benchmark");
        }
        if (cv::countNonZero(job.result.image != references.at(job.id - 1))) {
            throw std::runtime_error("Benchmark output differs from CPU reference");
        }
        latencies.push_back(job.latency);
        gpu_jobs += job.gpu;
        jobs << operation << ',' << workload << ',' << mode << ',' << repeat << ','
             << job.id << ',' << job.input.cols << ',' << job.input.rows << ','
             << job.wait.cpu << ',' << job.wait.gpu << ',' << job.estimate.cpu << ',';
        if (job.estimate.gpu > 0) jobs << job.estimate.gpu;
        jobs << ',' << (job.gpu ? "gpu" : "cpu") << ',' << job.reason << ','
             << job.queue_ms << ',' << job.result.total_ms << ',' << job.latency;
        if (research) prediction_fields(jobs, job);
        jobs << '\n';
    }
    std::sort(latencies.begin(), latencies.end());
    const auto n = latencies.size();
    const double p50 = (latencies[(n - 1) / 2] + latencies[n / 2]) / 2;
    const double p95 = latencies[(95 * n + 99) / 100 - 1];
    runs << operation << ',' << workload << ',' << mode << ',' << repeat << ',' << n << ','
         << gpu_jobs << ',' << elapsed << ',' << p50 << ',' << p95 << ',' << n / elapsed << '\n';
}
} // namespace

void benchmark(const fs::path& profile, const fs::path& output, bool research) {
    const std::vector<std::string> operations{"grayscale", "blur", "sobel"};
    std::map<std::string, Profile> profiles;
    for (const auto& operation : operations) {
        auto& costs = profiles[operation];
        costs = load_profile(profile, operation);
        for (const auto* group : {"small", "medium", "large"}) {
            if (!costs[group].cpu || !costs[group].gpu) {
                throw std::runtime_error("Benchmark requires a complete CPU and GPU calibration CSV");
            }
        }
    }
    if (fs::exists(output)) throw std::runtime_error("Choose a new benchmark output directory");

    // A distinct seed keeps calibration and benchmark inputs separate.
    cv::RNG pixels(701);
    std::vector<cv::Mat> images;
    for (int i = 0; i < 6; ++i) {
        for (auto size : {cv::Size(321, 239), cv::Size(1280, 720),
                          cv::Size(1920, 1080), cv::Size(3840, 2160)}) {
            images.emplace_back(size, CV_8UC3);
            pixels.fill(images.back(), cv::RNG::UNIFORM, 0, 256);
        }
    }
    std::shuffle(images.begin(), images.end(), std::mt19937(701));
    std::ostringstream jobs, runs;
    jobs << std::setprecision(12)
         << "operation,workload,mode,repeat,id,width,height,cpu_wait_ms,gpu_wait_ms,"
            "cpu_estimate_ms,gpu_estimate_ms,backend,reason,queue_ms,service_ms,latency_ms";
    if (research) prediction_header(jobs);
    jobs << '\n';
    runs << std::setprecision(12)
         << "operation,workload,mode,repeat,jobs,gpu_jobs,seconds,median_ms,p95_ms,images_per_second\n";
    for (const auto& operation : operations) {
        std::vector<cv::Mat> references;
        for (const auto& image : images) {
            references.push_back(measure(image, parse_operation(operation), Backend::Single).image);
        }
        if (research) {
            // Reuse read-only inputs and references to keep memory bounded.
            std::vector<std::string> policies{"auto", "total-error", "wait-only", "work-only", "adaptive"};
            for (int trial = 1; trial <= 5; ++trial) {
                std::vector<size_t> order;
                for (int copy = 0; copy < 10; ++copy)
                    for (size_t i = 0; i < images.size(); ++i) order.push_back(i);
                std::shuffle(order.begin(), order.end(), std::mt19937(1000 + trial));
                std::vector<cv::Mat> inputs, expected;
                for (size_t i : order) {
                    inputs.push_back(images[i]);
                    expected.push_back(references[i]);
                }
                for (const auto& policy : policies)
                    time_workload(inputs, expected, profiles.at(operation), operation, policy,
                                  max_in_flight, trial, jobs, runs, true);
                std::rotate(policies.begin(), policies.begin() + 1, policies.end());
            }
            std::cout << "Verified " << operation << " across five scheduling policies\n";
            continue;
        }
        for (size_t window : {size_t{1}, max_in_flight}) {
            std::vector<std::string> modes{"cpu", "gpu", "service", "auto"};
            for (int repeat = 1; repeat <= 5; ++repeat) {
                for (const auto& mode : modes) {
                    time_workload(images, references, profiles.at(operation), operation,
                                  mode, window, repeat, jobs, runs, false);
                }
                std::rotate(modes.begin(), modes.begin() + 1, modes.end());
            }
        }
        std::cout << "Verified " << operation << " across both workloads and all four modes\n";
    }
    if (!fs::create_directories(output)) throw std::runtime_error("Output directory already exists");
    const auto save = [&](const char* name, const std::ostringstream& csv) {
        std::ofstream file;
        file.exceptions(std::ios::failbit | std::ios::badbit);
        file.open(output / name);
        file << csv.str();
        file.close();
    };
    save("jobs.csv", jobs);
    save("runs.csv", runs);
    fs::copy_file(profile, output / "calibration.csv");
}
