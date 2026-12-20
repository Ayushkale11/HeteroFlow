#include "fallback.hpp"
#include <stdexcept>

static void block(FallbackGate& g, double a, double c) {
    for (int i = 0; i < 8; ++i) g.observe(a, c);
}

int main() {
    FallbackGate g;
    block(g, 1.2, 1.0);
    if (g.active()) throw std::runtime_error("latched after one slow block");
    block(g, 1.0, 1.0);
    if (g.active()) throw std::runtime_error("failed reset");
    block(g, 1.15, 1.0);
    if (g.active()) throw std::runtime_error("exact threshold is slow");
    block(g, 1.2, 1.0);
    block(g, 1.2, 1.0);
    if (!g.active()) throw std::runtime_error("failed to latch");
    block(g, 100.0, 1.0);
    if (!g.active()) throw std::runtime_error("latch was not permanent");
}
