/* The exact sum of these four numbers is 2. Plain addition returns 0. */
#include <stdio.h>

#include <rgsafemath.h>

int main(void) {
    const double xs[] = {1.0, 1e100, 1.0, -1e100};
    const double sum = rgsafemath_sum2(xs, 4);
    const rgsafemath_version_t version = rgsafemath_abi_version();
    printf("C, library %u.%u.%u: sum %g\n", (unsigned)version.major, (unsigned)version.minor,
           (unsigned)version.patch, sum);
    return sum == 2.0 && version.minor == RGSAFEMATH_VERSION_MINOR ? 0 : 1;
}
