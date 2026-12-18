/* Rank-invariant modular-add of packed uint8 output-lattice residues.
 *
 * mpicc -std=c11 -Wall -Wextra -Werror -Iinclude -o mpi_output_lattice_test \
 *     tests/mpi_output_lattice_test.c -Ltarget/release -lrgsafemath \
 *     -lm -ldl -lpthread
 * mpirun --bind-to none -n 4 ./mpi_output_lattice_test
 */
#include "rgsafemath_mpi.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t fnv1a(uint64_t hash, uint64_t word) {
    hash ^= word;
    return hash * 1099511628211ULL;
}

static int check_lattice_abi(void) {
    const double a[2] = {1.5, 2.5};
    const double b[2] = {4.0, 0.5};
    double rounded = 0.0;
    double exact = 0.0;
    size_t nmod = 0;
    int32_t lattice_exp = 0;
    int32_t covered = 0;
    uint8_t *packed;
    uint16_t *moduli;
    uint8_t acc[2] = {250, 1};
    const uint8_t rhs[2] = {2, 255};
    uint8_t wrap = 200;
    const uint8_t add = 100;

    rgsafemath_output_lattice_mod_add_inplace(acc, rhs, 2, 251);
    if (acc[0] != 1 || acc[1] != 5) {
        return 3;
    }
    rgsafemath_output_lattice_mod_add_inplace(&wrap, &add, 1, 256);
    if (wrap != 44) {
        return 3;
    }
    if (rgsafemath_output_lattice_pack_residues(
            a, b, 1, 2, 1, 0, NULL, 0, NULL, 0, &nmod, &lattice_exp, &covered)
        != RGSAFEMATH_OK) {
        return 4;
    }
    if (covered != 1 || nmod == 0) {
        return 4;
    }
    packed = (uint8_t *)calloc(nmod, 1);
    moduli = (uint16_t *)calloc(nmod, sizeof(uint16_t));
    if (!packed || !moduli) {
        free(packed);
        free(moduli);
        return 1;
    }
    if (rgsafemath_output_lattice_pack_residues(
            a, b, 1, 2, 1, 0, packed, nmod, moduli, nmod, &nmod, &lattice_exp, &covered)
        != RGSAFEMATH_OK) {
        free(packed);
        free(moduli);
        return 4;
    }
    if (rgsafemath_output_lattice_finalize_from_residues(
            moduli, nmod, packed, 1, 1, lattice_exp, &rounded)
        != RGSAFEMATH_OK) {
        free(packed);
        free(moduli);
        return 4;
    }
    if (rgsafemath_exact_gemm(a, b, 1, 2, 1, RGSAFEMATH_EXACT_GEMM_AUTO, &exact) != RGSAFEMATH_OK
        || memcmp(&rounded, &exact, sizeof(double)) != 0) {
        free(packed);
        free(moduli);
        return 4;
    }
    free(packed);
    free(moduli);
    return 0;
}

int main(int argc, char **argv) {
    const uint16_t moduli[] = {251, 241, 239, 233, 256};
    const int nmod = 5;
    const int m = 8;
    const int n = 6;
    const int ks[] = {32, 64, 96};
    int rank, ranks, ki, i, j, t, h;
    uint64_t hash = 14695981039346656037ULL;
    unsigned total = 0;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    if (rank == 0) {
        int abi = check_lattice_abi();
        if (abi != 0) {
            fprintf(stderr, "output-lattice ABI check failed: %d\n", abi);
            MPI_Abort(MPI_COMM_WORLD, abi);
        }
    }

    for (ki = 0; ki < 3; ++ki) {
        int k = ks[ki];
        int16_t *A = calloc((size_t)m * (size_t)k, sizeof(int16_t));
        int16_t *B = calloc((size_t)k * (size_t)n, sizeof(int16_t));
        uint64_t local_hash_input = 73812u * (unsigned)k;
        int k0, k1;
        if (!A || !B) {
            return 1;
        }
        for (i = 0; i < m * k; ++i) {
            local_hash_input = local_hash_input * 6364136223846793005ULL + 1ULL;
            A[i] = (int16_t)((local_hash_input >> 48) % 2001u) - 1000;
        }
        for (i = 0; i < k * n; ++i) {
            local_hash_input = local_hash_input * 6364136223846793005ULL + 1ULL;
            B[i] = (int16_t)((local_hash_input >> 48) % 2001u) - 1000;
        }
        k0 = rank * k / ranks;
        k1 = (rank + 1) * k / ranks;
        for (h = 0; h < nmod; ++h) {
            uint16_t p = moduli[h];
            size_t mn = (size_t)m * (size_t)n;
            uint8_t *local = calloc(mn, 1);
            uint8_t *reduced = calloc(mn, 1);
            uint8_t *serial = calloc(mn, 1);
            uint8_t *send;
            uint8_t *recv;
            if (!local || !reduced || !serial) {
                return 1;
            }
            for (i = 0; i < m; ++i) {
                for (j = 0; j < n; ++j) {
                    int64_t acc = 0;
                    for (t = k0; t < k1; ++t) {
                        int64_t av = A[i * k + t];
                        int64_t bv = B[t * n + j];
                        acc += (av % p) * (bv % p);
                    }
                    acc %= p;
                    if (acc < 0) {
                        acc += p;
                    }
                    local[(size_t)i * (size_t)n + (size_t)j] = (uint8_t)acc;
                }
            }
            send = local;
            recv = reduced;
            if (rgsafemath_mpi_reduce_output_lattice_residues(
                    send, recv, &p, 1, mn, 0, MPI_COMM_WORLD)
                != MPI_SUCCESS) {
                MPI_Abort(MPI_COMM_WORLD, 5);
            }
            if (rank == 0) {
                for (i = 0; i < m; ++i) {
                    for (j = 0; j < n; ++j) {
                        int64_t acc = 0;
                        int r;
                        for (r = 0; r < ranks; ++r) {
                            int a0 = r * k / ranks;
                            int a1 = (r + 1) * k / ranks;
                            int tt;
                            int64_t part = 0;
                            for (tt = a0; tt < a1; ++tt) {
                                part += ((int64_t)A[i * k + tt] % p) * ((int64_t)B[tt * n + j] % p);
                            }
                            part %= p;
                            if (part < 0) {
                                part += p;
                            }
                            acc += part;
                        }
                        acc %= p;
                        serial[(size_t)i * n + (size_t)j] = (uint8_t)acc;
                        if (reduced[(size_t)i * n + (size_t)j] != serial[(size_t)i * n + (size_t)j]) {
                            fprintf(stderr, "mismatch ranks=%d k=%d p=%u i=%d j=%d\n", ranks, k, p, i, j);
                            MPI_Abort(MPI_COMM_WORLD, 2);
                        }
                        hash = fnv1a(hash, reduced[(size_t)i * n + (size_t)j]);
                        total += 1;
                    }
                }
            }
            free(local);
            free(reduced);
            free(serial);
        }
        free(A);
        free(B);
    }
    if (rank == 0) {
        printf("ranks=%d total_residues=%u hash=%016llx\n", ranks, total, (unsigned long long)hash);
    }
    MPI_Finalize();
    return 0;
}
