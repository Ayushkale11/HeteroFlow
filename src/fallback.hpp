#pragma once

class FallbackGate {
public:
    bool active() const { return latched_; }

    void observe(double actual, double calibrated) {
        if (latched_) return;
        actual_sum_ += actual;
        calibrated_sum_ += calibrated;
        if (++count_ != 8) return;
        const bool slow = actual_sum_ > 1.15 * calibrated_sum_;
        if (slow) {
            if (++slow_blocks_ >= 2) latched_ = true;
        } else {
            slow_blocks_ = 0;
        }
        count_ = 0;
        actual_sum_ = calibrated_sum_ = 0.0;
    }

private:
    double actual_sum_ = 0.0, calibrated_sum_ = 0.0;
    unsigned count_ = 0, slow_blocks_ = 0;
    bool latched_ = false;
};
