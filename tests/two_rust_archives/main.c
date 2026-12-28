/* MIT License -- Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org> */
#include <stddef.h>
#include <stdio.h>

double norm_of_both(const double *x, size_t n);

int main(void) {
    const double x[] = {3.0, 4.0};
    printf("norm of (3, 4): %g\n", norm_of_both(x, 2));
    return 0;
}
