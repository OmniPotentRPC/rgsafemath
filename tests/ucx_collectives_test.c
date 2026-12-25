/* Compares the sums of processes that UCX connects with those of one process, bit for bit.
 *
 * cc -std=gnu11 -Wall -Wextra -Werror -Iinclude -o ucx_collectives_test \
 *     tests/ucx_collectives_test.c -Ltarget/release -lrgsafemath -lucp -lucs -lm -ldl -lpthread
 */
#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE /* for MAP_ANONYMOUS and usleep */
#endif
#include <ucp/api/ucp.h>

/* Lets the sends of the header fail. */
static int sends_fail = 0;
static ucs_status_ptr_t send_or_fail(
    ucp_ep_h ep, const void *data, size_t bytes, ucp_tag_t tag, const ucp_request_param_t *param) {
    if (sends_fail) return UCS_STATUS_PTR(UCS_ERR_NO_MEMORY);
    return ucp_tag_send_nbx(ep, data, bytes, tag, param);
}
#define ucp_tag_send_nbx send_or_fail
#include "rgsafemath_ucx.h"
#undef ucp_tag_send_nbx

#include "split_sums.h"

#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

enum { MOST = 8, ADDRESS = 8192, LONGEST = 5000 };

/* What the processes share. */
typedef struct shared {
    atomic_int arrived;
    char addresses[MOST][ADDRESS];
} shared_t;

static void need(int ok, const char *what, int rank) {
    if (!ok) {
        fprintf(stderr, "process %d: %s\n", rank, what);
        _exit(1);
    }
}

static void expect(double got, double want, const char *what, int kind, size_t n) {
    if (memcmp(&got, &want, sizeof(got)) != 0) {
        fprintf(stderr, "%s, kind %d, %zu numbers: %a instead of %a\n", what, kind, n, got, want);
        _exit(1);
    }
}

/* Waits until all processes have come here. This is the `turn`-th time. */
static void meet(shared_t *shared, int size, int turn, ucp_worker_h worker) {
    atomic_fetch_add(&shared->arrived, 1);
    while (atomic_load(&shared->arrived) < size * turn) {
        ucp_worker_progress(worker);
        usleep(100);
    }
}

static void check(ucp_worker_h worker, const ucp_ep_h *eps, int rank, int size) {
    static const size_t lengths[] = {0, 1, 2, 5, 40, 300, LONGEST};
    static double x[LONGEST];
    static rgsafemath_ucx_am_ctx_t state;
    uint32_t epoch = 65500; /* Its lower 16 bits overflow. */
    need(rank || rgsafemath_ucx_am_register(worker, &state) == UCS_OK, "no register", rank);
    for (int test = 0; test < KINDS * 7 * LAYOUTS; ++test) {
        const int kind = test / (7 * LAYOUTS);
        const size_t n = lengths[test / LAYOUTS % 7];
        const size_t from = first_term(test % LAYOUTS, n, rank, size);
        const size_t m = first_term(test % LAYOUTS, n, rank + 1, size) - from;
        const double *part = m ? x + from : NULL;
        double got = 1.0;
        fill(x, n, kind, 10000 * (uint64_t)test);
        const double want = rgsafemath_repro_sum(x, n);
        ucs_status_t status = rgsafemath_ucx_allreduce_repro_tag(
            worker, eps, rank, size, epoch++, part, m, &got);
        need(status == UCS_OK, "the reduction with tags fails", rank);
        expect(got, want, "tags", kind, n);
        got = 1.0;
        /* Here the messages of later reductions wait for process 0. */
        if (rank == 0 && test % 50 == 0) usleep(20000);
        status = rgsafemath_ucx_reduce_repro_am(worker, eps, rank, size, &state, part, m, &got);
        need(status == UCS_OK, "the reduction with active messages fails", rank);
        expect(got, rank ? 1.0 : want, "active messages", kind, n);
    }
    /* Active messages alone, so that process 0 falls behind. */
    for (int k = 0; k < 200; ++k) {
        double mine = element(k % KINDS, 7, rank, (size_t)k), got = 1.0, terms[MOST];
        for (int r = 0; r < size; ++r) terms[r] = element(k % KINDS, 7, r, (size_t)k);
        if (rank == 0 && k % 20 == 0) usleep(5000);
        need(rgsafemath_ucx_reduce_repro_am(worker, eps, rank, size, &state, &mine, 1, &got) ==
                 UCS_OK, "an active message is lost", rank);
        expect(got, rank ? 1.0 : rgsafemath_repro_sum(terms, (size_t)size), "in a row", k, 1);
    }
    /* After a failure nothing is left that could write to the memory of the next reduction. */
    if (size > 1) {
        double one = 1.0, got = 5.0;
        sends_fail = 1;
        if (size == 2 || size == 4 || size == 8) {
            need(rgsafemath_ucx_allreduce_repro_tag(
                     worker, eps, rank, size, epoch, &one, 1, &got) == UCS_ERR_NO_MEMORY,
                 "a failure is not reported", rank);
            expect(got, 5.0, "after a failure", 0, 1);
        }
        sends_fail = 0;
        need(rgsafemath_ucx_allreduce_repro_tag(
                 worker, eps, rank, size, epoch + 1, &one, 1, &got) == UCS_OK,
             "the reduction after a failure fails", rank);
        expect(got, size, "after a failure", 0, 1);
    }
    double got = 0.0;
    need(rgsafemath_ucx_allreduce_repro_tag(worker, eps, size, size, 0, x, 1, &got) ==
                 UCS_ERR_INVALID_PARAM &&
             rgsafemath_ucx_allreduce_repro_tag(worker, eps, rank, size, 0, x, 1, NULL) ==
                 UCS_ERR_INVALID_PARAM &&
             rgsafemath_ucx_reduce_repro_am(worker, eps, 0, 0, &state, x, 1, &got) ==
                 UCS_ERR_INVALID_PARAM,
         "a wrong argument is not reported", rank);
}

static void run(shared_t *shared, int rank, int size) {
    ucp_config_t *config;
    ucp_context_h context;
    ucp_worker_h worker;
    ucp_address_t *address;
    ucp_params_t params;
    ucp_worker_params_t worker_params;
    ucp_ep_h eps[MOST] = {NULL};
    memset(&params, 0, sizeof(params));
    params.field_mask = UCP_PARAM_FIELD_FEATURES;
    params.features = UCP_FEATURE_TAG | UCP_FEATURE_AM;
    need(ucp_config_read(NULL, NULL, &config) == UCS_OK, "no configuration", rank);
    need(ucp_init(&params, config, &context) == UCS_OK, "no context", rank);
    ucp_config_release(config);
    memset(&worker_params, 0, sizeof(worker_params));
    worker_params.field_mask = UCP_WORKER_PARAM_FIELD_THREAD_MODE;
    worker_params.thread_mode = UCS_THREAD_MODE_SINGLE;
    need(ucp_worker_create(context, &worker_params, &worker) == UCS_OK, "no worker", rank);

    size_t length = 0;
    need(ucp_worker_get_address(worker, &address, &length) == UCS_OK, "no address", rank);
    need(length <= ADDRESS, "a long address", rank);
    memcpy(shared->addresses[rank], address, length);
    ucp_worker_release_address(worker, address);
    meet(shared, size, 1, worker);
    for (int r = 0; r < size; ++r) {
        ucp_ep_params_t ep_params;
        memset(&ep_params, 0, sizeof(ep_params));
        ep_params.field_mask = UCP_EP_PARAM_FIELD_REMOTE_ADDRESS;
        ep_params.address = (const ucp_address_t *)shared->addresses[r];
        if (r != rank) {
            need(ucp_ep_create(worker, &ep_params, &eps[r]) == UCS_OK, "no endpoint", rank);
        }
    }

    check(worker, eps, rank, size);

    meet(shared, size, 2, worker);
    for (int r = 0; r < size; ++r) {
        ucp_request_param_t param;
        memset(&param, 0, sizeof(param));
        if (r != rank) {
            void *request = ucp_ep_close_nbx(eps[r], &param);
            need(rgsafemath_ucx_internal_wait(worker, request) == UCS_OK, "no end", rank);
        }
    }
    meet(shared, size, 3, worker);
    ucp_worker_destroy(worker);
    ucp_cleanup(context);
}

int main(void) {
    for (int size = 1; size <= MOST; ++size) {
        pid_t children[MOST];
        int failures = 0;
        shared_t *shared = (shared_t *)mmap(
            NULL, sizeof(shared_t), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
        need(shared != MAP_FAILED, "no memory", 0);
        for (int rank = 0; rank < size; ++rank) {
            children[rank] = fork();
            need(children[rank] >= 0, "no process", rank);
            if (children[rank] == 0) {
                run(shared, rank, size);
                _exit(0);
            }
        }
        for (int rank = 0; rank < size; ++rank) {
            int status = 1;
            need(waitpid(-1, &status, 0) > 0, "no child", rank);
            if (status != 0 && failures++ == 0) {
                /* The others can wait for this one for ever. */
                for (int r = 0; r < size; ++r) kill(children[r], SIGKILL);
            }
        }
        munmap(shared, sizeof(shared_t));
        if (failures) return 1;
        printf("%d processes: all bits agree\n", size);
        fflush(stdout);
    }
    return 0;
}
