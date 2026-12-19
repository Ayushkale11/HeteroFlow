#include "uncertainty.hpp"

#include <stdexcept>

using namespace uncertainty;

static void check(bool value) {
    if (!value) throw std::runtime_error("Uncertainty check failed");
}

int main() {
    check(pressure_ms(0, 10) == 0);
    check(pressure_ms(15, 10) == 0);
    check(pressure_ms(25, 10) == 4);
    check(pressure_ms(100, 10) == 8);
    check(pressure_ms(10, 0) == 0);
    check(transfer_factor(0, 0) == 1.05);
    check(transfer_factor(0, 5) == 0.65);
    check(transfer_factor(5, 0) == 1.35);
    check(transfer_factor(1, 2) < 1.05 && transfer_factor(2, 1) > 1.05);
    check(keep_on_gpu(3840*2160, 13, 8));
    check(!keep_on_gpu(3840*2160, 13, 15));
    check(!keep_on_gpu(1920*1080, 13, 8));
    check(keep_on_gpu(3840*2160, 10, 10.5));
    check(state(false, 0) == 0 && state(true, 0) == 1);
    check(state(false, 1) == 2 && state(true, 2) == 2 && state(true, 3) == 3);
    check(resolution(1280 * 720) != resolution(1920 * 1080));
    History history;
    for (size_t i = 1; i <= 31; ++i) history.add(i, i);
    check(history.read(31, "group").source == "cold");
    history.add(32, 32);
    check(history.read(32, "group").ms == 29);
    for (size_t i = 33; i <= 160; ++i) history.add(-1, i);
    check(history.read(160, "group").ms == 0);
    check(history.read(417, "group").source == "stale");
    history.add(5, 417);
    check(history.read(417, "group").source == "cold");

    // Predicted wait 2, predicted work 3. Actual wait 8, actual work 4.
    for (auto mode : {Policy::separate, Policy::wait, Policy::work, Policy::total}) {
        Model m;
        auto cold = m.predict(mode, 1, 1, 5, 0);
        check(cold.score == 5);
        for (size_t i = 1; i <= 32; ++i)
            m.observe(mode, cold, 2, 5, 8, 12, i);
        const auto learned = m.predict(mode, 1, 1, 5, 32);
        if (mode == Policy::separate) {
            check(learned.wait.ms == 6 && learned.work.ms == 1 && learned.score == 8.5);
            check(m.predict(mode, 1, 1, 5, 32, 0, 0).score == 5);
            check(m.predict(mode, 0, 1, 3, 32).score == 3.5);
            check(m.predict(mode, 3, 2, 5, 32).work.source == "pooled");
            check(m.predict(mode, 1, 1, 5, 290).score == 5);
        }
        if (mode == Policy::total) check(learned.total.ms == 7 && learned.score == 8.5);
        if (mode == Policy::wait) check(learned.score == 8);
        if (mode == Policy::work) check(learned.score == 5.5);
    }
    // Opposite errors cancel in total time but not in the separate histories.
    Model split, combined;
    Prediction p;
    p.queue = 2;
    for (size_t i = 1; i <= 32; ++i) {
        split.observe(Policy::separate, p, 1, 9, 5, 9, i);
        combined.observe(Policy::total, p, 1, 9, 5, 9, i);
    }
    check(split.predict(Policy::separate, 2, 0, 9, 32).score == 11);
    check(split.predict(Policy::balanced, 2, 0, 9, 32).score == 9.5);
    check(split.predict(Policy::balanced, 2, 0, 1, 32).score == 1.1);
    check(split.predict(Policy::balanced, 0, 0, 1, 32).score == 1);
    check(combined.predict(Policy::total, 2, 0, 9, 32).score == 9);
}
