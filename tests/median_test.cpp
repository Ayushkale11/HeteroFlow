#include "timing.hpp"

#include <iostream>

int main() {
    const Samples values{10, 4, 8, 9, 1, 4, 3, 25, 7, 2};
    // The middle values after sorting are 4 and 7.
    if (median(values) != 5.5) {
        std::cerr << "Expected a median of 5.5\n";
        return 1;
    }
}
