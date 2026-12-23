#include "batch.hpp"
#include "workers.hpp"
#include "pixel_model.hpp"
#include "operation_policy.hpp"
#include "fallback.hpp"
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
    size_t cpu_pixels = 0, gpu_pixels = 0;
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
        const size_t area = size_t(positive(fields[1])) * positive(fields[2]);
        if (ms == 0 || group != group_for(area) ||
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
        (backend == "gpu" ? costs.gpu_pixels : costs.cpu_pixels) = area;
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
    Costs scale{1, 1};
    bool fallback_active = false;
    size_t cpu_depth = 0, gpu_depth = 0;

    Calibration forecast(const Profile& profile) const {
        auto result = profile.at(group);
        result.cpu *= scale.cpu;
        result.gpu *= scale.gpu;
        return result;
    }
    uncertainty::Prediction cpu_prediction, gpu_prediction;
    double decision_us = 0;
    size_t tick = 0;
    bool predicted = false;
    bool moved = false;
    size_t vetoes = 0;
    size_t checks = 0, relaxed = 0, tightened = 0;
    double last_factor = 0;
    size_t bypasses = 0;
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
            const auto& cost = job.forecast(profile);
            wait += gpu ? cost.gpu : cost.cpu;
        }
        return wait;
    }
};

bool uses_pressure(const std::string& mode) {
    return mode == "pressure" || mode == "pixel-pressure";
}

class Scheduler {
    Profile profile;
    Profile baseline, shadow;
    FallbackGate gate;
    const bool fallback_trial;
    PixelCurve cpu_curve, gpu_curve;
    const bool pixel_mode, dynamic_mode, pressure_mode;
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

    // Called with the scheduler lock after this worker completes a real job.
    // Move only a queued job. Active jobs and their buffers remain untouched.
    void rebalance(bool on_gpu) {
        auto& idle = on_gpu ? gpu : cpu;
        auto& busy = on_gpu ? cpu : gpu;
        if (!idle.pending.empty() || busy.pending.empty()) return;
        double finish = std::max(0.0, Milliseconds(busy.expected_finish - Clock::now()).count());
        for (auto it = busy.pending.begin(); it != busy.pending.end(); ++it) {
            const auto& cost = it->forecast(profile);
            finish += on_gpu ? cost.cpu : cost.gpu;
            const double here = on_gpu ? cost.gpu : cost.cpu;
            if (!cost.paired || it->moved || here * 1.05 >= finish) continue;
            it->moved = true;
            it->gpu = on_gpu;
            it->reason = on_gpu ? "moved_to_gpu" : "moved_to_cpu";
            idle.pending.push_back(std::move(*it));
            busy.pending.erase(it);
            return;
        }
    }

    // Both queues stay in submission order except for the selected job,
    // which this worker takes immediately under the same lock.
    void pick_ready(bool on_gpu) {
        auto& local = on_gpu ? gpu.pending : cpu.pending;
        auto& remote = on_gpu ? cpu.pending : gpu.pending;
        if (local.size() + remote.size() < 2) return;
        size_t i = 0, j = 0;
        std::deque<Job>* chosen = nullptr;
        size_t index = 0;
        Job* oldest = nullptr;
        double best = 0;
        while (i + j < 3 && (i < local.size() || j < remote.size())) {
            const bool own = j == remote.size() ||
                             (i < local.size() && local[i].id < remote[j].id);
            auto& queue = own ? local : remote;
            const size_t k = own ? i++ : j++;
            auto& job = queue[k];
            const auto& cost = job.forecast(profile);
            if (!cost.paired) return;  // Preserve CPU-only routing for missing profiles.
            if (!oldest) oldest = &job;
            const double advantage = on_gpu ? cost.cpu / cost.gpu : cost.gpu / cost.cpu;
            if (advantage > best) {
                chosen = &queue;
                index = k;
                best = advantage;
            }
            if (oldest->bypasses >= 2) break;
        }
        if (!chosen) return;
        if ((mode == "guarded" || dynamic_mode) && !on_gpu && chosen == &remote) {
            auto& candidate = remote[index];
            double finish = std::max(0.0, Milliseconds(gpu.expected_finish - Clock::now()).count());
            for (size_t k = 0; k <= index; ++k) finish += remote[k].forecast(profile).gpu;
            const auto& cost = candidate.forecast(profile);
            const bool fixed = uncertainty::keep_on_gpu(candidate.input.total(), cost.cpu, finish);
            bool keep = fixed;
            if (uncertainty::resolution(candidate.input.total()) == 3) {
                ++candidate.checks;
                candidate.last_factor = 1.05;
                if (dynamic_mode) {
                    double behind = 0, local_work = 0;
                    for (size_t k = index + 1; k < remote.size(); ++k)
                        behind += remote[k].forecast(profile).gpu;
                    for (const auto& queued : local)
                        local_work += queued.forecast(profile).cpu;
                    candidate.last_factor = uncertainty::transfer_factor(
                        local_work / cost.cpu, behind / cost.gpu);
                    keep = cost.cpu * candidate.last_factor >= finish;
                    if (fixed && !keep) ++candidate.relaxed;
                    if (!fixed && keep) ++candidate.tightened;
                }
            }
            if (keep) {
                ++candidate.vetoes;
                // Leave it on the GPU. Process our front job or wait for new work.
                return;
            }
        }
        if (&(*chosen)[index] != oldest) ++oldest->bypasses;
        if (chosen == &local && index == 0) return;
        Job job = std::move((*chosen)[index]);
        chosen->erase(chosen->begin() + index);
        if (chosen != &local) {
            job.moved = true;
            job.gpu = on_gpu;
            job.reason = on_gpu ? "moved_to_gpu" : "moved_to_cpu";
        }
        local.push_front(std::move(job));
    }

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
                const double scale = on_gpu ? job.scale.gpu : job.scale.cpu;
                const auto started = Clock::now();
                job.queue_ms = Milliseconds(started - job.enqueued).count();
                lane.expected_finish = started +
                    std::chrono::duration_cast<Clock::duration>(Milliseconds(service * scale));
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
                    if (job.predicted && !job.moved && job.reason != "cuda_fallback") {
                        lane.model.observe(policy, on_gpu ? job.gpu_prediction : job.cpu_prediction,
                                           on_gpu ? job.wait.gpu : job.wait.cpu,
                                           on_gpu ? job.estimate.gpu : job.estimate.cpu,
                                           job.queue_ms, job.latency, completions);
                    }
                    // Normalize the observation to the calibration area before the EMA.
                    // A large image must not inflate the next smaller job's estimate.
                    const double normalized = gate.active() ? sample : sample / scale;
                    if (mode!="no_update") service = service > 0 ? 0.8 * service + 0.2 * normalized : normalized;
                    if (fallback_trial && !gate.active()) {
                        auto& raw = shadow.at(job.group);
                        auto& ema = on_gpu ? raw.gpu : raw.cpu;
                        ema = 0.8 * ema + 0.2 * sample;
                        const auto& anchor = baseline.at(job.group);
                        gate.observe(sample, scale * (on_gpu ? anchor.gpu : anchor.cpu));
                        if (gate.active()) {
                            // Preserve references held by the other worker. Its
                            // active job retains its start-time finish forecast.
                            for (auto& entry : profile) entry.second = shadow.at(entry.first);
                            for (auto* queue : {&cpu.pending, &gpu.pending})
                                for (auto& waiting : *queue) waiting.scale = {1, 1};
                        }
                    }
                }
                if (job.id && policy == uncertainty::Policy::balanced && gpu_available) {
                    if (mode == "ready" || mode == "guarded" || dynamic_mode) pick_ready(on_gpu);
                    else rebalance(on_gpu);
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
        : profile(std::move(costs)), fallback_trial(requested == "fallback"),
          pixel_mode(fallback_trial || requested == "pixel" || requested == "pixel-dynamic" ||
              requested == "pixel-pressure" || ((requested=="operation" || (requested.rfind("no_",0)==0 && requested!="no_pixel")) && operation != Operation::Grayscale)),
          dynamic_mode(requested == "dynamic" || requested == "pixel-dynamic"),
          pressure_mode(uses_pressure(requested)),
          filter(operation), mode(requested), execute(run),
          policy(uncertainty::policy(requested)) {
        if (fallback_trial) baseline = shadow = profile;
        if (pixel_mode) {
            for (const auto& entry : profile) {
                const auto& point = entry.second;
                cpu_curve.add(point.cpu_pixels, point.cpu);
                gpu_curve.add(point.gpu_pixels, point.gpu);
            }
        } else if ((mode == "split" || policy == uncertainty::Policy::balanced) && profile.count("medium")) {
            // Interpolate 720p between the measured 240p and 1080p anchors.
            // With only the medium pair, start from it and learn independently.
            auto hd = profile.at("medium");
            if (hd.paired && profile.count("small") && profile.at("small").paired) {
                const auto& small = profile.at("small");
                constexpr double fraction = (1280.0*720 - 320*240) / (1920*1080 - 320*240);
                hd.cpu = small.cpu + fraction * (hd.cpu - small.cpu);
                hd.gpu = small.gpu + fraction * (hd.gpu - small.gpu);
            }
            profile.emplace("hd", hd);
        }
    }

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
            if (done.gpu != on_gpu || (!on_gpu && done.result.cpu_workers != workers::count())) {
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
        if (!pixel_mode && (mode == "split" || policy == uncertainty::Policy::balanced) &&
            uncertainty::resolution(job.input.total()) == 1) job.group = "hd";
        job.enqueued = Clock::now();
        job.cpu_depth = cpu.pending.size() + (cpu.expected_finish != Clock::time_point{});
        job.gpu_depth = gpu.pending.size() + (gpu.expected_finish != Clock::time_point{});
        job.fallback_active = gate.active();
        auto cost = profile[job.group];
        if (pixel_mode && !job.fallback_active) {
            job.scale = {cpu_curve.factor(job.input.total(), cost.cpu_pixels),
                         gpu_curve.factor(job.input.total(), cost.gpu_pixels)};
            cost.cpu *= job.scale.cpu;
            cost.gpu *= job.scale.gpu;
        }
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
        } else if (mode.rfind("no_",0)==0 || mode == "operation" || (fallback_trial && !job.fallback_active)) {
            const auto choice = operation_policy::choose(filter, cost.cpu, cost.gpu, mode=="no_queue" ? 0 : job.wait.cpu, mode=="no_queue" ? 0 : job.wait.gpu);
            job.gpu = choice.gpu;
            job.reason = choice.reason;
        } else if (score.cpu <= score.gpu) {
            job.reason = "cpu_sooner";
        } else if (score.cpu <= score.gpu * 1.05) {
            job.reason = "within_5_percent";
        } else if (pressure_mode &&
                   score.cpu <= 1.05 * score.gpu + uncertainty::pressure_ms(job.wait.gpu, cost.gpu)) {
            job.reason = "gpu_pressure";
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
    const bool research = mode == "operation" || uses_pressure(mode) || uncertainty::policy(mode) != uncertainty::Policy::none;
    if (!research && mode != "pixel" && mode != "split" && mode != "auto" && mode != "service" && mode != "cpu" && mode != "gpu") {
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
                   size_t window, int repeat, std::ostream& jobs, std::ostream& runs, bool research,
                   const std::vector<size_t>* sources = nullptr, bool congestion = false,
                   bool sobel_validation = false) {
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
    const auto end = Clock::now();
    const double elapsed = std::chrono::duration<double>(end - start).count();

    // Validation, sorting, and CSV writes are outside the timed region.
    const char* workload = window == 1 ? "serial" : "burst";
    std::vector<double> latencies;
    size_t gpu_jobs = 0;
    for (const auto& job : finished) {
        if (job.reason == "cuda_fallback" || job.reason == "gpu_unavailable" ||
            (!job.gpu && job.result.cpu_workers != workers::count())) {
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
        if (sources) jobs << ',' << sources->at(job.id - 1) + 1 << ',' << job.vetoes;
        if (congestion) jobs << ',' << job.checks << ',' << job.relaxed << ',' << job.tightened
                             << ',' << job.last_factor;
        if (sobel_validation) jobs << ',' << (job.fallback_active ? 1 : 0) << ','
                                   << job.cpu_depth << ',' << job.gpu_depth;
        jobs << '\n';
    }
    std::sort(latencies.begin(), latencies.end());
    const auto n = latencies.size();
    const double p50 = (latencies[(n - 1) / 2] + latencies[n / 2]) / 2;
    const double p95 = latencies[(95 * n + 99) / 100 - 1];
    runs << operation << ',' << workload << ',' << mode << ',' << repeat << ',' << n << ','
         << gpu_jobs << ',' << elapsed << ',' << p50 << ',' << p95 << ',' << n / elapsed;
    if (sobel_validation) {
        runs << ',' << std::chrono::duration_cast<std::chrono::nanoseconds>(start.time_since_epoch()).count()
             << ',' << std::chrono::duration_cast<std::chrono::nanoseconds>(end.time_since_epoch()).count() << ',' << workers::count();
    }
    runs << '\n';
}
} // namespace

void benchmark(const fs::path& profile, const fs::path& output, Benchmark variant,
               const fs::path& photo_dir, const fs::path& automatic_profile) {
    const auto synthetic=load_profile(std::getenv("HF_SYNTHETIC"),"sobel"); const bool paired_threads = !automatic_profile.empty();
    const char* ablation_env = std::getenv("HETEROFLOW_ABLATION");
    const int ablation = ablation_env ? std::stoi(ablation_env) : 0;
    if (ablation && (!paired_threads || (ablation != 1 && ablation != 2 && ablation != 4)))
        throw std::runtime_error("Ablation requires paired benchmark and variant 1, 2 or 4");
    const int selected = paired_threads ? workers::automatic() : workers::count();
    const int initial = workers::count();
    const bool gray_validation = variant == Benchmark::gray_validation;
    const bool sobel_validation = variant == Benchmark::sobel_validation;
    const bool by_operation = variant == Benchmark::operation || gray_validation;
    const bool pressure = variant == Benchmark::pressure || by_operation;
    const bool pixels = variant == Benchmark::pixels || pressure;
    const bool congestion = variant == Benchmark::congestion || pixels || sobel_validation;
    const bool photos = variant == Benchmark::photos || congestion;
    const bool research = variant != Benchmark::original;
    const bool ready = variant == Benchmark::ready;
    const bool compare = variant == Benchmark::comparison || ready;
    std::vector<std::string> operations{"grayscale", "blur", "sobel"};
    if (gray_validation) operations.resize(1);
    if (sobel_validation) operations = {"sobel"};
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
    Profile aware;
    if (paired_threads) {
        aware = load_profile(automatic_profile, "sobel");
        for (const auto& entry : profiles.at("sobel")) {
            const auto& alt = aware.at(entry.first);
            if (!alt.paired || alt.gpu != entry.second.gpu ||
                alt.gpu_pixels != entry.second.gpu_pixels || alt.cpu_pixels != entry.second.cpu_pixels)
                throw std::runtime_error("Thread comparison requires matched GPU and image anchors");
        }
    }
    if (fs::exists(output)) throw std::runtime_error("Choose a new benchmark output directory");

    std::vector<cv::Mat> images;
    if (photos) {
        for (int i = 1; i <= 24; ++i) {
            const auto name = std::to_string(100 + i).substr(1) + ".png";
            auto image = cv::imread((photo_dir / name).string(), cv::IMREAD_COLOR);
            if (image.empty()) throw std::runtime_error("Cannot read benchmark image " + name);
            images.push_back(std::move(image));
        }
    } else {
        cv::RNG pixels(701);
        for (int i = 0; i < 6; ++i) {
            for (auto size : {cv::Size(321, 239), cv::Size(1280, 720),
                              cv::Size(1920, 1080), cv::Size(3840, 2160)}) {
                images.emplace_back(size, CV_8UC3);
                pixels.fill(images.back(), cv::RNG::UNIFORM, 0, 256);
            }
        }
        std::shuffle(images.begin(), images.end(), std::mt19937(701));
    }
    std::ostringstream jobs, runs;
    jobs << std::setprecision(12)
         << "operation,workload,mode,repeat,id,width,height,cpu_wait_ms,gpu_wait_ms,"
            "cpu_estimate_ms,gpu_estimate_ms,backend,reason,queue_ms,service_ms,latency_ms";
    if (research) prediction_header(jobs);
    if (photos) jobs << ",photo_id,vetoes";
    if (congestion) jobs << ",transfer_checks,relaxed,tightened,last_factor";
    if (sobel_validation) jobs << ",fallback_active,cpu_depth,gpu_depth";
    jobs << '\n';
    runs << std::setprecision(12)
         << "operation,workload,mode,repeat,jobs,gpu_jobs,seconds,median_ms,p95_ms,images_per_second";
    if (sobel_validation) runs << ",start_ns,end_ns,cpu_workers";
    runs << '\n';
    std::ostringstream alt_jobs, alt_runs;
    if (paired_threads) {
        alt_jobs << std::setprecision(12) << jobs.str();
        alt_runs << std::setprecision(12) << runs.str();
    }
    for (const auto& operation : operations) {
        std::vector<cv::Mat> references;
        for (const auto& image : images) {
            references.push_back(measure(image, parse_operation(operation), Backend::Single).image);
        }
        if (research) {
            // Reuse read-only inputs and references to keep memory bounded.
            std::vector<std::string> policies{"auto", "total-error", "wait-only", "work-only", "adaptive"};
            if (compare) policies = {"auto", "adaptive", "total-error", "split", "balanced"};
            if (ready) policies = {"auto", "adaptive", "total-error", "balanced", "ready"};
            if (photos) policies = {"auto", "adaptive", "ready", "guarded"};
            if (congestion) policies = {"auto", "ready", "guarded", "dynamic"};
            if (pixels) policies = {"auto", "pixel", "dynamic", "pixel-dynamic"};
            if (pressure) policies = {"auto", "pressure", "pixel", "pixel-pressure",
                                      "ready", "guarded", "dynamic", "pixel-dynamic"};
            if (by_operation) policies.push_back("operation");
            if (gray_validation) policies = {"auto", "operation", "pixel", "pressure"};
            if (sobel_validation) policies = {"operation","no_queue","no_native","no_pixel","no_margin","no_update"};
            if (ablation) policies = {"operation"};
            const int trials = ablation ? 12 : sobel_validation ? 12 : gray_validation ? 16 : by_operation ? 9 : photos ? 8 : compare ? 10 : 5;
            for (int trial = 1; trial <= trials; ++trial) {
                std::vector<size_t> order;
                for (int copy = 0; copy < (congestion ? 4 : 10); ++copy)
                    for (size_t i = 0; i < images.size(); ++i) order.push_back(i);
                const int seed = sobel_validation ? 19000 : gray_validation ? 18000 : by_operation ? 17000 : pressure ? 16000 : pixels ? 15000 :
                                 congestion ? 14000 : photos ? 13000 : ready ? 12000 :
                                 compare ? 11000 : 1000;
                std::shuffle(order.begin(), order.end(), std::mt19937(seed + trial));
                std::vector<cv::Mat> inputs, expected;
                for (size_t i : order) {
                    inputs.push_back(images[i]);
                    expected.push_back(references[i]);
                }
                // Four Williams sequences balance both position and predecessor.
                auto sequence = policies;
                if (sobel_validation && trial>6) std::reverse(sequence.begin(),sequence.end());
                for (const auto& policy : sequence) {
                    // Alternate within matched pairs. Each workload owns and
                    // joins both worker threads before we change the team.
                    for (int pass = 0; pass < (paired_threads ? 2 : 1); ++pass) {
                        const bool adaptive = paired_threads && (trial + pass) % 2 == 0;
                        if (paired_threads) workers::team = ablation ? selected : adaptive ? selected : 4;
                        operation_policy::experiment = policy=="no_margin" ? 1 : 0;
                        time_workload(inputs, expected, policy=="no_native" ? synthetic : profiles.at(operation),
                                      operation, policy, max_in_flight, trial,
                                      adaptive ? alt_jobs : jobs, adaptive ? alt_runs : runs,
                                      true, photos ? &order : nullptr, congestion, sobel_validation);
                    }
                }
                operation_policy::experiment = 0;
                if (paired_threads) workers::team = initial;
                if (sobel_validation) std::rotate(policies.begin(), policies.begin()+1, policies.end());
                else std::rotate(policies.begin(), policies.begin() + 1, policies.end());
            }
            std::cout << "Verified " << operation << " across " << policies.size() << " scheduling policies\n";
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
    const auto save = [](const fs::path& dir, const fs::path& calibration,
                         const std::ostringstream& events, const std::ostringstream& summaries) {
        fs::create_directories(dir);
        const auto write = [&](const char* name, const std::ostringstream& csv) {
            std::ofstream file;
            file.exceptions(std::ios::failbit | std::ios::badbit);
            file.open(dir / name);
            file << csv.str();
            file.close();
        };
        write("jobs.csv", events);
        write("runs.csv", summaries);
        fs::copy_file(calibration, dir / "calibration.csv");
    };
    save(paired_threads ? output / "four" : output, profile, jobs, runs);
    if (paired_threads) save(output / "aware", automatic_profile, alt_jobs, alt_runs);
}
