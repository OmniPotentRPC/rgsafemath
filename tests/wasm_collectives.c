/* MIT License -- Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
 *
 * One rank and several ranks, over the wasm MPI and UCX transports.
 * The expected bits come from the rgsafemath kernels linked into this binary.
 */
#define _XOPEN_SOURCE 600
#include "rgsafemath_mpi.h"
#include "rgsafemath_ucx.h"

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { N = 16, MAX_RANKS = 8 };

static double g_x[N];
static double g_y[N];
static int g_size;
static ucp_worker_h g_workers[MAX_RANKS];
static ucp_ep_h g_eps[MAX_RANKS][MAX_RANKS];

#if defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__)
static int ranks_barrier_init(void) {
    return 0;
}
static void ranks_barrier_wait(void) {}
static void ranks_barrier_destroy(void) {}
#else
static pthread_barrier_t g_bar;
static int ranks_barrier_init(void) {
    if (g_size <= 1) {
        return 0;
    }
    return pthread_barrier_init(&g_bar, NULL, (unsigned)g_size);
}
static void ranks_barrier_wait(void) {
    if (g_size > 1) {
        pthread_barrier_wait(&g_bar);
    }
}
static void ranks_barrier_destroy(void) {
    if (g_size > 1) {
        pthread_barrier_destroy(&g_bar);
    }
}
#endif

typedef struct rank_job {
    int rank;
    int rc;
    uint64_t repro_bits;
    uint64_t sum2_bits;
    uint64_t dot_bits;
    uint64_t tag_bits;
    uint64_t am_bits;
} rank_job;

static uint64_t bits_of(double value) {
    uint64_t out = 0;
    memcpy(&out, &value, sizeof(out));
    return out;
}

static void init_inputs(void) {
    int i;
    for (i = 0; i < N; ++i) {
        switch (i % 4) {
        case 0:
            g_x[i] = 1.0e16;
            g_y[i] = 1.0;
            break;
        case 1:
            g_x[i] = 1.0;
            g_y[i] = 1.0;
            break;
        case 2:
            g_x[i] = -1.0e16;
            g_y[i] = 1.0;
            break;
        default:
            g_x[i] = 2.0;
            g_y[i] = 1.0;
            break;
        }
    }
}

static int gather_rank(int rank, double *x, double *y, size_t *n);

static uint64_t expect_sum2_bits(void) {
    rgsafemath_sum2_t acc = rgsafemath_sum2_init();
    int rank;
    for (rank = 0; rank < g_size; ++rank) {
        double local_x[N];
        double local_y[N];
        size_t local_n = 0;
        rgsafemath_sum2_t local = rgsafemath_sum2_init();
        gather_rank(rank, local_x, local_y, &local_n);
        if (local_n > 0) {
            rgsafemath_sum2_add(&local, rgsafemath_sum2(local_x, local_n));
        }
        rgsafemath_sum2_merge(&acc, local);
    }
    return bits_of(rgsafemath_sum2_value(acc));
}

static int gather_rank(int rank, double *x, double *y, size_t *n) {
    int i;
    size_t count = 0;
    for (i = 0; i < N; ++i) {
        if ((i % g_size) == rank) {
            x[count] = g_x[i];
            y[count] = g_y[i];
            count += 1;
        }
    }
    *n = count;
    return 0;
}

static void *rank_main(void *arg) {
    rank_job *job = (rank_job *)arg;
    double local_x[N];
    double local_y[N];
    size_t local_n = 0;
    double repro = 0.0;
    double dot = 0.0;
    double sum2 = 0.0;
    double tag = 0.0;
    double am = 0.0;
    rgsafemath_mpi_context_t ctx;
    ucp_worker_h worker = NULL;
    ucp_ep_h eps[MAX_RANKS];
    rgsafemath_ucx_am_ctx_t am_ctx;
    int i;
    int rc;

    memset(eps, 0, sizeof(eps));
    memset(&am_ctx, 0, sizeof(am_ctx));
    rgsafemath_wasm_mpi_bind(job->rank);
    gather_rank(job->rank, local_x, local_y, &local_n);

    rc = rgsafemath_mpi_init(&ctx);
    if (rc != MPI_SUCCESS) {
        job->rc = 1;
        return NULL;
    }
    rc = rgsafemath_mpi_allreduce_repro(local_x, local_n, &repro, MPI_COMM_WORLD, &ctx);
    if (rc != MPI_SUCCESS) {
        job->rc = 2;
        return NULL;
    }
    rc = rgsafemath_mpi_allreduce_repro_dot(local_x, local_y, local_n, &dot, MPI_COMM_WORLD, &ctx);
    if (rc != MPI_SUCCESS) {
        job->rc = 3;
        return NULL;
    }
    rc = rgsafemath_mpi_allreduce_sum2(local_x, local_n, &sum2, MPI_COMM_WORLD, &ctx);
    if (rc != MPI_SUCCESS) {
        job->rc = 4;
        return NULL;
    }
    if (job->rank == 0 && g_size == 1) {
        uint8_t send_bytes[4] = {1, 2, 3, 4};
        uint8_t recv_bytes[4] = {0, 0, 0, 0};
        uint16_t modulus = 5;
        rc = rgsafemath_mpi_reduce_output_lattice_residues(
            send_bytes, recv_bytes, &modulus, 1, 4, 0, MPI_COMM_WORLD);
        if (rc != MPI_SUCCESS || memcmp(send_bytes, recv_bytes, 4) != 0) {
            job->rc = 5;
            return NULL;
        }
    }
    rgsafemath_mpi_finalize(&ctx);

    worker = g_workers[job->rank];
    for (i = 0; i < g_size; ++i) {
        eps[i] = g_eps[job->rank][i];
    }
    rc = (int)rgsafemath_ucx_allreduce_repro_tag(
        worker, eps, job->rank, g_size, 1u, local_x, local_n, &tag);
    if (rc != UCS_OK) {
        job->rc = 7;
        return NULL;
    }
    if (job->rank == 0) {
        if (rgsafemath_ucx_am_register(worker, &am_ctx) != UCS_OK) {
            job->rc = 8;
            return NULL;
        }
    }
    ranks_barrier_wait();
    rc = (int)rgsafemath_ucx_reduce_repro_am(
        worker, eps, job->rank, g_size, &am_ctx, local_x, local_n, job->rank == 0 ? &am : NULL);
    if (rc != UCS_OK) {
        job->rc = 9;
        return NULL;
    }
    ranks_barrier_wait();

    job->repro_bits = bits_of(repro);
    job->dot_bits = bits_of(dot);
    job->sum2_bits = bits_of(sum2);
    job->tag_bits = bits_of(tag);
    job->am_bits = bits_of(am);
    job->rc = 0;
    return NULL;
}

int main(int argc, char **argv) {
    /* Proxied emscripten pthreads do not see the host environment. */
    const char *env = argc > 1 ? argv[1] : getenv("RGSAFEMATH_WASM_RANKS");
    rank_job jobs[MAX_RANKS];
    pthread_t threads[MAX_RANKS];
    double expect_repro;
    double expect_dot;
    uint64_t expect_sum2;
    int i;
    int j;
    int rc = 0;

    g_size = env ? atoi(env) : 1;
    if (g_size < 1 || g_size > MAX_RANKS) {
        fprintf(stderr, "RGSAFEMATH_WASM_RANKS must be from 1 to %d\n", MAX_RANKS);
        return EXIT_FAILURE;
    }
    init_inputs();
    expect_repro = rgsafemath_repro_sum(g_x, N);
    expect_dot = rgsafemath_repro_dot(g_x, g_y, N);
    expect_sum2 = expect_sum2_bits();
    rgsafemath_wasm_mpi_boot(g_size);
#if defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__)
    if (g_size > 1) {
        fprintf(stderr, "this module has no pthreads\n");
        return EXIT_FAILURE;
    }
#endif
    if (ranks_barrier_init() != 0) {
        fprintf(stderr, "pthread_barrier_init failed\n");
        return EXIT_FAILURE;
    }
    for (i = 0; i < g_size; ++i) {
        g_workers[i] = rgsafemath_wasm_ucp_worker_new();
        if (!g_workers[i]) {
            fprintf(stderr, "worker alloc failed\n");
            return EXIT_FAILURE;
        }
    }
    for (i = 0; i < g_size; ++i) {
        for (j = 0; j < g_size; ++j) {
            g_eps[i][j] = (i == j) ? NULL : rgsafemath_wasm_ucp_ep_new(g_workers[j]);
            if (i != j && !g_eps[i][j]) {
                fprintf(stderr, "endpoint alloc failed\n");
                return EXIT_FAILURE;
            }
        }
    }
    for (i = 0; i < g_size; ++i) {
        memset(&jobs[i], 0, sizeof(jobs[i]));
        jobs[i].rank = i;
    }
    if (g_size == 1) {
        rank_main(&jobs[0]);
    } else {
        for (i = 0; i < g_size; ++i) {
            if (pthread_create(&threads[i], NULL, rank_main, &jobs[i]) != 0) {
                fprintf(stderr, "pthread_create failed\n");
                return EXIT_FAILURE;
            }
        }
        for (i = 0; i < g_size; ++i) {
            pthread_join(threads[i], NULL);
        }
    }
    for (i = 0; i < g_size; ++i) {
        if (jobs[i].rc != 0) {
            fprintf(stderr, "rank %d failed with code %d\n", i, jobs[i].rc);
            rc = 1;
            continue;
        }
        if (jobs[i].repro_bits != bits_of(expect_repro) || jobs[i].dot_bits != bits_of(expect_dot) ||
            jobs[i].sum2_bits != expect_sum2 || jobs[i].tag_bits != bits_of(expect_repro)) {
            fprintf(
                stderr,
                "rank %d bits repro=%llx dot=%llx tag=%llx expect repro=%llx dot=%llx\n",
                i,
                (unsigned long long)jobs[i].repro_bits,
                (unsigned long long)jobs[i].dot_bits,
                (unsigned long long)jobs[i].tag_bits,
                (unsigned long long)bits_of(expect_repro),
                (unsigned long long)bits_of(expect_dot));
            rc = 1;
        }
        if (i > 0 &&
            (jobs[i].repro_bits != jobs[0].repro_bits || jobs[i].sum2_bits != jobs[0].sum2_bits ||
             jobs[i].dot_bits != jobs[0].dot_bits || jobs[i].tag_bits != jobs[0].tag_bits)) {
            fprintf(stderr, "rank %d disagrees with rank 0\n", i);
            rc = 1;
        }
    }
    if (jobs[0].rc == 0 && jobs[0].am_bits != bits_of(expect_repro)) {
        fprintf(
            stderr,
            "ucx am bits %llx expect %llx\n",
            (unsigned long long)jobs[0].am_bits,
            (unsigned long long)bits_of(expect_repro));
        rc = 1;
    }
    if (rc == 0) {
        printf(
            "collectives ranks=%d repro=0x%016llx sum2=0x%016llx dot=0x%016llx tag=0x%016llx am=0x%016llx\n",
            g_size,
            (unsigned long long)jobs[0].repro_bits,
            (unsigned long long)jobs[0].sum2_bits,
            (unsigned long long)jobs[0].dot_bits,
            (unsigned long long)jobs[0].tag_bits,
            (unsigned long long)jobs[0].am_bits);
    }
    for (i = 0; i < g_size; ++i) {
        for (j = 0; j < g_size; ++j) {
            rgsafemath_wasm_ucp_ep_free(g_eps[i][j]);
        }
        rgsafemath_wasm_ucp_worker_free(g_workers[i]);
    }
    ranks_barrier_destroy();
    return rc == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
