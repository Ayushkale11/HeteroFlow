#pragma once

#include <algorithm>
#include <cstddef>
#include <map>
#include <iterator>

// Immutable after calibration. Per-device anchors include transfer and launch costs.
class PixelCurve {
    std::map<std::size_t, double> anchors;
public:
    void add(std::size_t pixels, double ms) {
        if (pixels && ms > 0) anchors.emplace(pixels, ms);
    }

    double factor(std::size_t pixels, std::size_t reference) const {
        const auto base = anchors.find(reference);
        if (base == anchors.end() || anchors.size() < 2) return 1;
        const auto ratio = [&](double ms) {
            return std::clamp(ms / base->second, 0.05, 16.0);
        };
        auto hi = anchors.lower_bound(pixels);
        if (hi != anchors.end() && hi->first == pixels) return ratio(hi->second);
        if (hi == anchors.begin()) return ratio(hi->second);
        if (hi == anchors.end()) --hi;
        auto lo = std::prev(hi);
        const double fraction = double(pixels - lo->first) / (hi->first - lo->first);
        // Do not extrapolate a negative slope beyond the largest anchor.
        const double delta = hi->second - lo->second;
        const double ms = fraction > 1 && delta < 0 ? hi->second : lo->second + fraction * delta;
        return ratio(ms);
    }
};
