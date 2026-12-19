#include "pixel_model.hpp"
#include <cmath>
#include <stdexcept>

void check(double value, double expected) {
    if (!(std::abs(value - expected) < 1e-10))
        throw std::runtime_error("unexpected pixel scaling factor");
}

int main() {
    PixelCurve curve;
    check(curve.factor(250, 400), 1);
    curve.add(400, 5);
    check(curve.factor(250, 400), 1);
    curve.add(100, 2);
    curve.add(1000, 11);
    check(curve.factor(250, 401), 1);
    check(curve.factor(400, 400), 1);
    check(curve.factor(25, 400), 0.4);
    check(curve.factor(250, 400), 0.7);
    check(curve.factor(1300, 1000), 14.0 / 11);
    check(curve.factor(100000, 1000), 16);
    curve.add(1, 0.01);
    check(curve.factor(1, 400), 0.05);
    check(curve.factor(400, 1), 16);
    curve.add(2000, 8);
    check(curve.factor(3000, 2000), 1);
}
