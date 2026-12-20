#include "workers.hpp"
int main() {
    using workers::choose;
    return choose(20, 64, -1, 0) != 8 || choose(2, 64, -1, 0) != 2 ||
           choose(16, 16, 250000, 100000) != 2 || choose(16, 16, 50000, 100000) != 1 ||
           choose(0, 0, 0, 0) != 1 || choose(16, 3, -1, 0) != 3 || workers::count() != 4;
}
