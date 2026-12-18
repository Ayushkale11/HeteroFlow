#include "gpu.hpp"

#include <cuda_runtime.h>
#include <array>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
void check(cudaError_t status, const char* step) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(step) + ": " + cudaGetErrorString(status));
    }
}

void free_buffer(unsigned char* buffer) {
    const auto status = cudaFree(buffer);
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA cleanup failed: %s\n", cudaGetErrorString(status));
    }
}

struct Event {
    cudaEvent_t handle{};
    Event() { check(cudaEventCreate(&handle), "Create timing event"); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    ~Event() {
        const auto status = cudaEventDestroy(handle);
        if (status != cudaSuccess) {
            std::fprintf(stderr, "Event cleanup failed: %s\n", cudaGetErrorString(status));
        }
    }
    void record() const {
        check(cudaEventRecord(handle), "Record timing event");
    }
    float elapsed_since(const Event& start) const {
        float ms = 0;
        check(cudaEventElapsedTime(&ms, start.handle, handle), "Measure GPU stage");
        return ms;
    }
};

__global__ void grayscale_kernel(const unsigned char* bgr, unsigned char* gray,
                                 int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) {
        return;
    }
    const size_t index = static_cast<size_t>(y) * width + x;
    const auto* pixel = bgr + 3 * index;
    const int weighted = 114 * pixel[0] + 587 * pixel[1] + 299 * pixel[2];
    gray[index] = (weighted + 500) / 1000;
}

__global__ void blur_kernel(const unsigned char* gray, unsigned char* output,
                            int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) {
        return;
    }

    int sum = 0;
    for (int dy = -1; dy <= 1; ++dy) {
        const size_t row = min(max(y + dy, 0), height - 1);
        for (int dx = -1; dx <= 1; ++dx) {
            const int col = min(max(x + dx, 0), width - 1);
            const int weight = (dy == 0 ? 2 : 1) * (dx == 0 ? 2 : 1);
            sum += weight * gray[row * width + col];
        }
    }
    output[static_cast<size_t>(y) * width + x] = (sum + 8) / 16;
}
} // namespace

cv::Mat process_gpu(const cv::Mat& bgr, bool apply_blur, GpuTimes* times) {
    CV_Assert(!bgr.empty() && bgr.dims == 2 && bgr.type() == CV_8UC3);
    cv::Mat result(bgr.size(), CV_8UC1);
    const size_t pixels = bgr.total();
    const size_t row_bytes = bgr.cols * bgr.elemSize();
    // Each GPU worker retains its events and largest allocation across jobs.
    thread_local std::array<Event, 4> events;
    thread_local std::unique_ptr<unsigned char, decltype(&free_buffer)> storage(nullptr, free_buffer);
    thread_local size_t capacity = 0;
    if (pixels > capacity) {
        unsigned char* buffer = nullptr;
        check(cudaMalloc(&buffer, 4 * pixels), "Allocate color and grayscale buffers");
        storage.reset(buffer);
        capacity = pixels;
    }
    auto* color = storage.get();
    auto* gray = color + 3 * pixels;
    events[0].record();
    check(cudaMemcpy2D(color, row_bytes, bgr.data, bgr.step[0], row_bytes, bgr.rows,
                       cudaMemcpyHostToDevice), "Upload BGR image");
    events[1].record();

    const dim3 block(16, 16);
    const dim3 grid((bgr.cols + 15u) / 16, (bgr.rows + 15u) / 16);
    grayscale_kernel<<<grid, block>>>(color, gray, bgr.cols, bgr.rows);
    check(cudaGetLastError(), "Launch grayscale kernel");
    if (apply_blur) {
        // The same stream finishes grayscale before blur reuses the color buffer.
        blur_kernel<<<grid, block>>>(gray, color, bgr.cols, bgr.rows);
        check(cudaGetLastError(), "Launch blur kernel");
    }
    events[2].record();
    check(cudaMemcpy(result.data, apply_blur ? color : gray, pixels, cudaMemcpyDeviceToHost),
          "Download result");
    events[3].record();
    check(cudaEventSynchronize(events[3].handle), "Complete GPU processing and download");
    if (times) {
        times->upload_ms = events[1].elapsed_since(events[0]);
        times->kernels_ms = events[2].elapsed_since(events[1]);
        times->download_ms = events[3].elapsed_since(events[2]);
    }
    return result;
}
