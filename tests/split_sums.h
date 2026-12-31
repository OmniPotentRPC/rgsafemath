/* Numbers for the tests of sums over several processes. All processes get the same ones. */
#ifndef SPLIT_SUMS_H
#define SPLIT_SUMS_H

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

/* See `number`. */
enum { KINDS = 12, CANCEL = 11 };

/* Splitmix64. */
static inline uint64_t random_bits(uint64_t place) {
    uint64_t z = (place + 1) * 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline double number(int kind, uint64_t place) {
    const uint64_t bits = random_bits(place), more = random_bits(bits);
    const double sign = bits & 1 ? -1.0 : 1.0;
    const double x = sign * ldexp((double)((bits >> 11) | (1ULL << 52)), (int)(more % 7) - 55);
    const int rare = (more >> 32) % 9 == 0;
    switch (kind) {
        case 1: return ldexp(x, (int)((more >> 8) % 1801) - 900);
        /* Integers with up to 53 bits, whose sums often are the middle of two numbers. */
        case 2: return sign * (double)(bits >> 11);
        case 3: return sign * ldexp((double)(bits >> 12), -1074);
        case 4: return sign * DBL_MAX;
        case 5: return rare ? x : sign * 0.0;
        case 6: return -0.0;
        case 7: return rare ? NAN : x;
        case 8: return rare ? INFINITY : x;
        case 9: return rare ? -INFINITY : x;
        case 10: return rare ? sign * INFINITY : x;
        default: return x;
    }
}

/* Fills an array. For CANCEL, the numbers from place n / 2 on cancel those before, but for two. */
static inline void fill(double *x, size_t n, int kind, uint64_t seed) {
    for (size_t i = 0; i < n; ++i) x[i] = number(kind == CANCEL ? 1 : kind, seed + i);
    for (size_t i = 1; kind == CANCEL && i < n / 2; ++i) x[n / 2 + i] = -x[i];
}

/* Element k of the vector that process `rank` has. For CANCEL, two of three processes cancel. */
static inline double element(int kind, uint64_t seed, int rank, size_t k) {
    if (kind != CANCEL) return number(kind, seed + 1000003 * (uint64_t)rank + k);
    if (rank % 3 == 2) return ldexp(number(0, seed + k), -300);
    return rank % 3 == 0 ? number(1, seed + k) : -number(1, seed + k);
}

/* Where the terms of process `rank` start. They end where those of the next process start. */
enum { LAYOUTS = 4 };
static inline size_t first_term(int layout, size_t n, int rank, int size) {
    const size_t r = (size_t)rank, p = (size_t)size;
    switch (layout) {
        case 0: return n * r / p;
        case 1: return n * r * r / (p * p);
        case 2: return rank == size ? n : 0;
        default: return rank == 0 ? 0 : n;
    }
}

#endif /* SPLIT_SUMS_H */
