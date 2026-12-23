/* One-rank, two-rank, and four-rank MPI and UCP collectives.
 * The transport is an in-process pthread mailbox, not host OpenMPI or UCX.
 * The one-rank Allreduce copies and does not call the user operation.
 */
#include "rgsafemath.h"
#include "rgsafemath_mpi.h"
#include "rgsafemath_ucx.h"

#include <pthread.h>
#include <stdio.h>
#include <string.h>

static int g_failures;
static int g_op_calls;

static void check(int cond, const char *what) {
    if (!cond) {
        fprintf(stderr, "fail: %s\n", what);
        g_failures += 1;
    } else {
        printf("ok %s\n", what);
    }
}

static void counting_op(void *invec, void *inoutvec, int *len, MPI_Datatype *datatype) {
    (void)invec;
    (void)inoutvec;
    (void)len;
    (void)datatype;
    g_op_calls += 1;
}

static void test_one_rank_does_not_call_the_op(void) {
    rgsafemath_wasm_mpi_set_world(1);
    rgsafemath_wasm_mpi_bind(0);
    g_op_calls = 0;
    MPI_Op op = 0;
    int rc = MPI_Op_create(counting_op, 1, &op);
    int send = 7;
    int recv = 0;
    rc |= MPI_Allreduce(&send, &recv, 1, MPI_INT, op, MPI_COMM_WORLD);
    check(rc == MPI_SUCCESS && recv == 7 && g_op_calls == 0, "one-rank Allreduce copies");
    MPI_Op_free(&op);
}

static void test_one_rank_repro(void) {
    rgsafemath_wasm_mpi_set_world(1);
    rgsafemath_wasm_mpi_bind(0);
    rgsafemath_mpi_context_t ctx;
    int rc = rgsafemath_mpi_init(&ctx);
    double local[3] = {1.0e16, 1.0, -1.0e16};
    double out = 0.0;
    rc |= rgsafemath_mpi_allreduce_repro(local, 3, &out, MPI_COMM_WORLD, &ctx);
    check(rc == MPI_SUCCESS && out == 1.0, "one-rank repro allreduce");
    double sum2 = 0.0;
    rc = rgsafemath_mpi_allreduce_sum2(local, 3, &sum2, MPI_COMM_WORLD, &ctx);
    check(rc == MPI_SUCCESS && sum2 == 1.0, "one-rank sum2 allreduce");
    rgsafemath_mpi_finalize(&ctx);
}

typedef struct rank_arg {
    int rank;
    double in[4];
    size_t n;
    double out;
    double reduced;
    int rc;
} rank_arg_t;

static void *mpi_rank(void *raw) {
    rank_arg_t *arg = (rank_arg_t *)raw;
    rgsafemath_wasm_mpi_bind(arg->rank);
    rgsafemath_mpi_context_t ctx;
    arg->rc = rgsafemath_mpi_init(&ctx);
    arg->rc |= rgsafemath_mpi_allreduce_repro(arg->in, arg->n, &arg->out, MPI_COMM_WORLD, &ctx);
    arg->rc |= rgsafemath_mpi_reduce_repro(
        arg->in, arg->n, &arg->reduced, 0, MPI_COMM_WORLD, &ctx);
    rgsafemath_mpi_finalize(&ctx);
    return NULL;
}

static void test_two_rank_mpi(void) {
    rgsafemath_wasm_mpi_set_world(2);
    rank_arg_t a = {.rank = 0, .in = {1.0e16, 1.0, -1.0e16}, .n = 3};
    rank_arg_t b = {.rank = 1, .in = {2.0, 3.0}, .n = 2};
    pthread_t left;
    pthread_t right;
    pthread_create(&left, NULL, mpi_rank, &a);
    pthread_create(&right, NULL, mpi_rank, &b);
    pthread_join(left, NULL);
    pthread_join(right, NULL);
    check(a.rc == 0 && b.rc == 0 && a.out == 6.0 && b.out == 6.0, "two-rank repro allreduce");
    check(a.reduced == 6.0, "two-rank repro reduce at root");
    rgsafemath_wasm_mpi_set_world(1);
    rgsafemath_wasm_mpi_bind(0);
}

static void test_one_rank_ucx(void) {
    double local[3] = {1.0e16, 1.0, -1.0e16};
    double out = 0.0;
    ucs_status_t st = rgsafemath_ucx_allreduce_repro_tag(
        NULL, NULL, 0, 1, 0, local, 3, &out);
    check(st == UCS_OK && out == 1.0, "one-rank ucp tag allreduce");
}

typedef struct ucx_arg {
    int rank;
    ucp_worker_h worker;
    ucp_ep_h eps[2];
    rgsafemath_ucx_am_ctx_t am;
    double in[4];
    size_t n;
    double tag_out;
    double am_out;
    ucs_status_t tag_st;
    ucs_status_t am_st;
} ucx_arg_t;

static void *ucx_rank(void *raw) {
    ucx_arg_t *arg = (ucx_arg_t *)raw;
    arg->tag_st = rgsafemath_ucx_allreduce_repro_tag(
        arg->worker, arg->eps, arg->rank, 2, 1, arg->in, arg->n, &arg->tag_out);
    arg->am_st = rgsafemath_ucx_reduce_repro_am(
        arg->worker, arg->eps, arg->rank, 2, &arg->am, arg->in, arg->n, &arg->am_out);
    return NULL;
}

static void test_two_rank_ucx(void) {
    ucp_worker_h w0 = rgsafemath_wasm_ucp_worker();
    ucp_worker_h w1 = rgsafemath_wasm_ucp_worker();
    ucx_arg_t a;
    ucx_arg_t b;
    memset(&a, 0, sizeof(a));
    memset(&b, 0, sizeof(b));
    a.rank = 0;
    b.rank = 1;
    a.worker = w0;
    b.worker = w1;
    a.eps[1] = rgsafemath_wasm_ucp_ep(w1);
    b.eps[0] = rgsafemath_wasm_ucp_ep(w0);
    a.in[0] = 1.0e16;
    a.in[1] = 1.0;
    a.in[2] = -1.0e16;
    a.n = 3;
    b.in[0] = 2.0;
    b.in[1] = 3.0;
    b.n = 2;
    ucs_status_t reg = rgsafemath_ucx_am_register(w0, &a.am);
    check(reg == UCS_OK, "ucp active-message register");
    pthread_t left;
    pthread_t right;
    pthread_create(&left, NULL, ucx_rank, &a);
    pthread_create(&right, NULL, ucx_rank, &b);
    pthread_join(left, NULL);
    pthread_join(right, NULL);
    check(a.tag_st == UCS_OK && b.tag_st == UCS_OK && a.tag_out == 6.0 && b.tag_out == 6.0,
        "two-rank ucp tag allreduce");
    check(a.am_st == UCS_OK && b.am_st == UCS_OK && a.am_out == 6.0, "two-rank ucp active-message reduce");
}

static void test_four_rank_mpi(void) {
    rgsafemath_wasm_mpi_set_world(4);
    rank_arg_t args[4];
    memset(args, 0, sizeof(args));
    args[0].rank = 0;
    args[0].in[0] = 1.0e16;
    args[0].n = 1;
    args[1].rank = 1;
    args[1].in[0] = 1.0;
    args[1].n = 1;
    args[2].rank = 2;
    args[2].in[0] = -1.0e16;
    args[2].n = 1;
    args[3].rank = 3;
    args[3].in[0] = 5.0;
    args[3].n = 1;
    pthread_t threads[4];
    for (int i = 0; i < 4; ++i) {
        pthread_create(&threads[i], NULL, mpi_rank, &args[i]);
    }
    for (int i = 0; i < 4; ++i) {
        pthread_join(threads[i], NULL);
    }
    check(args[0].rc == 0 && args[1].rc == 0 && args[2].rc == 0 && args[3].rc == 0 &&
              args[0].out == 6.0 && args[1].out == 6.0 && args[2].out == 6.0 && args[3].out == 6.0,
        "four-rank repro allreduce");
    check(args[0].reduced == 6.0, "four-rank repro reduce at root");
    rgsafemath_wasm_mpi_set_world(1);
    rgsafemath_wasm_mpi_bind(0);
}

typedef struct ucx_arg4 {
    int rank;
    ucp_worker_h worker;
    ucp_ep_h eps[4];
    double in[2];
    size_t n;
    double tag_out;
    ucs_status_t tag_st;
} ucx_arg4_t;

static void *ucx_rank4(void *raw) {
    ucx_arg4_t *arg = (ucx_arg4_t *)raw;
    arg->tag_st = rgsafemath_ucx_allreduce_repro_tag(
        arg->worker, arg->eps, arg->rank, 4, 7, arg->in, arg->n, &arg->tag_out);
    return NULL;
}

static void test_four_rank_ucx(void) {
    ucp_worker_h workers[4];
    ucx_arg4_t args[4];
    memset(args, 0, sizeof(args));
    for (int i = 0; i < 4; ++i) {
        workers[i] = rgsafemath_wasm_ucp_worker();
        args[i].rank = i;
        args[i].worker = workers[i];
        args[i].n = 1;
    }
    args[0].in[0] = 1.0e16;
    args[1].in[0] = 1.0;
    args[2].in[0] = -1.0e16;
    args[3].in[0] = 5.0;
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            if (i != j) {
                args[i].eps[j] = rgsafemath_wasm_ucp_ep(workers[j]);
            }
        }
    }
    pthread_t threads[4];
    for (int i = 0; i < 4; ++i) {
        pthread_create(&threads[i], NULL, ucx_rank4, &args[i]);
    }
    for (int i = 0; i < 4; ++i) {
        pthread_join(threads[i], NULL);
    }
    check(args[0].tag_st == UCS_OK && args[1].tag_st == UCS_OK && args[2].tag_st == UCS_OK &&
              args[3].tag_st == UCS_OK && args[0].tag_out == 6.0 && args[1].tag_out == 6.0 &&
              args[2].tag_out == 6.0 && args[3].tag_out == 6.0,
        "four-rank ucp tag allreduce");
}

int main(void) {
    test_one_rank_does_not_call_the_op();
    test_one_rank_repro();
    test_two_rank_mpi();
    test_four_rank_mpi();
    test_one_rank_ucx();
    test_two_rank_ucx();
    test_four_rank_ucx();
    if (g_failures != 0) {
        fprintf(stderr, "%d collective checks failed\n", g_failures);
        return 1;
    }
    printf("wasm collectives passed\n");
    return 0;
}
