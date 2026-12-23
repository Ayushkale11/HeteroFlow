#include "operation_policy.hpp"

#include <stdexcept>
#include <string_view>

void check(operation_policy::Decision result, bool gpu, std::string_view reason) {
    if (result.gpu != gpu || reason != result.reason)
        throw std::runtime_error("Unexpected operation-specific routing");
}

int main() {
    using operation_policy::choose;
    using Op = Operation;
    // Same total forecast, different service advantage and congestion.
    check(choose(Op::Grayscale, 8, 10, 24, 20), false, "gray_pressure");
    check(choose(Op::Grayscale, 12, 10, 20, 20), true, "gray_gpu");
    check(choose(Op::Grayscale, 8, 10, 26, 20), true, "gray_gpu");
    check(choose(Op::Grayscale, 8, 10, 2.5, 0), false, "gray_cpu");
    check(choose(Op::Blur, 8, 10, 24, 20), true, "gpu_sooner");
    check(choose(Op::Blur, 10, 10, 4, 4), false, "cpu_sooner");
    check(choose(Op::Blur, 10.2, 10, 0, 0), true, "gpu_sooner");
    check(choose(Op::Sobel, 20, 8, 0, 13), true, "sobel_gpu_margin");
    check(choose(Op::Sobel, 20, 8, 0, 14), false, "cpu_sooner");
    check(choose(Op::Sobel, 9, 8, 0, 1.5), false, "cpu_sooner");
    check(choose(Op::Sobel, 8, 9, 0, 0), false, "cpu_sooner");
    check(choose(Op::Sobel, 20, 8, 4, 0), true, "gpu_sooner");
    operation_policy::experiment = 1;
    check(choose(Op::Sobel, 20, 8, 0, 13), false, "cpu_sooner");
    operation_policy::experiment = 2;
    check(choose(Op::Sobel, 9, 8, 0, 1.5), true, "sobel_gpu_margin");
    check(choose(Op::Sobel, 9, 8, 0, 3), false, "cpu_sooner");
    operation_policy::experiment = 0;
}
