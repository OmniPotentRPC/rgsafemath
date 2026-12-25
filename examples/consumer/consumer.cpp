// The exact dot product of these two vectors is 2. Plain arithmetic returns 0.
#include <iostream>
#include <vector>

#include <rgsafemath.hpp>

int main() {
    const std::vector<double> x = {1e10, 1.0, 1.0, -1e10};
    const std::vector<double> y = {1e10, 1.0, 1.0, 1e10};
    const double dot = rgsafemath::dot2(x, y);
    std::cout << "C++: dot product " << dot << '\n';
    return dot == 2.0 ? 0 : 1;
}
