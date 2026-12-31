/* MIT License -- Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
 *
 * Exact sums over processes that UCX connects, without MPI. Each result is the exact sum, rounded
 * once. It has the bits that rgsafemath_repro_sum returns for all numbers in one process.
 *
 * rgsafemath_ucx_allreduce_repro_tag gives the sum to all processes, with tagged messages.
 * rgsafemath_ucx_reduce_repro_am gives it to process 0, which adds the active messages of the
 * others as they arrive.
 *
 * As in the functions for one process, a null pointer stands for no numbers. The functions return
 * after all processes have called them. They use the worker in the calling thread only.
 */
#ifndef RGSAFEMATH_UCX_H
#define RGSAFEMATH_UCX_H

#include "rgsafemath.h"

#include <ucp/api/ucp.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#if !defined(__wasm__) && !defined(RGSAFEMATH_WASM_UCP_H) && \
    (defined(__linux__) || defined(__APPLE__) || defined(__unix__))
#include <sched.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* The fields of a tag are 16 bits for this header, 16 for the epoch, 4 for the phase, 8 for the
 * step, and 20 for the sender. */
#define RGSAFEMATH_UCX_TAG_RANK_MAX 1048576
/* The id of the active messages. */
#define RGSAFEMATH_UCX_AM_ID    ((unsigned)17)
/* Consecutive idle worker polls before yielding the core on POSIX hosts. */
#define RGSAFEMATH_UCX_IDLE_YIELD 64u

static inline void rgsafemath_ucx_internal_progress(ucp_worker_h worker, unsigned *idle) {
#if defined(__wasm__) || defined(RGSAFEMATH_WASM_UCP_H)
    ucp_worker_progress(worker);
    (void)idle;
#elif defined(__linux__) || defined(__APPLE__) || defined(__unix__)
    if (ucp_worker_progress(worker) == 0u) {
        if (++(*idle) >= RGSAFEMATH_UCX_IDLE_YIELD) {
            (void)sched_yield();
            *idle = 0u;
        }
    } else {
        *idle = 0u;
    }
#else
    (void)ucp_worker_progress(worker);
    (void)idle;
#endif
}

static inline ucp_tag_t rgsafemath_ucx_make_tag(
    uint32_t epoch, unsigned phase, unsigned step, int rank_id) {
    return ((ucp_tag_t)0x5247ULL << 48)
        | (((ucp_tag_t)epoch & 0xFFFFULL) << 32)
        | (((ucp_tag_t)phase & 0xFULL) << 28)
        | (((ucp_tag_t)step & 0xFFULL) << 20)
        | ((ucp_tag_t)(unsigned)rank_id & 0xFFFFFULL);
}

/* Waits for what ucp_tag_send_nbx or ucp_am_send_nbx returned. */
static inline ucs_status_t rgsafemath_ucx_internal_wait(ucp_worker_h worker, void *request) {
    if (!UCS_PTR_IS_PTR(request)) return UCS_PTR_STATUS(request);
    ucs_status_t status;
    unsigned idle = 0u;
    while ((status = ucp_request_check_status(request)) == UCS_INPROGRESS) {
        rgsafemath_ucx_internal_progress(worker, &idle);
    }
    ucp_request_free(request);
    return status;
}

/* One step of a reduction in which each message has `bytes` bytes. */
typedef struct rgsafemath_ucx_internal_step {
    ucp_worker_h worker;
    const ucp_ep_h *eps;
    int rank;
    uint32_t epoch;
    unsigned phase;
    unsigned step;
    size_t bytes;
} rgsafemath_ucx_internal_step_t;

/* Sends `mine` to process `peer` and receives `other` from it. One of them can be NULL. */
static inline ucs_status_t rgsafemath_ucx_internal_exchange(
    const rgsafemath_ucx_internal_step_t *s, int peer, const void *mine, void *other) {
    ucs_status_t sent = UCS_OK, received = UCS_OK;
    ucp_request_param_t param;
    ucp_tag_recv_info_t info;
    void *receive = NULL;
    memset(&param, 0, sizeof(param));
    info.length = s->bytes;
    if (other) {
        param.op_attr_mask = UCP_OP_ATTR_FIELD_RECV_INFO;
        param.recv_info.tag_info = &info;
        receive = ucp_tag_recv_nbx(
            s->worker, other, s->bytes, rgsafemath_ucx_make_tag(s->epoch, s->phase, s->step, peer),
            ~(ucp_tag_t)0, &param);
    }
    if (mine) {
        const ucp_tag_t tag = rgsafemath_ucx_make_tag(s->epoch, s->phase, s->step, s->rank);
        param.op_attr_mask = 0;
        sent = rgsafemath_ucx_internal_wait(
            s->worker, ucp_tag_send_nbx(s->eps[peer], mine, s->bytes, tag, &param));
        /* Without this, a message could arrive in `other` after the return. */
        if (sent != UCS_OK && UCS_PTR_IS_PTR(receive)) ucp_request_cancel(s->worker, receive);
    }
    if (UCS_PTR_IS_PTR(receive)) {
        unsigned idle = 0u;
        while ((received = ucp_tag_recv_request_test(receive, &info)) == UCS_INPROGRESS) {
            rgsafemath_ucx_internal_progress(s->worker, &idle);
        }
        ucp_request_free(receive);
    } else {
        received = UCS_PTR_STATUS(receive);
    }
    if (sent != UCS_OK) return sent;
    return received == UCS_OK && info.length != s->bytes ? UCS_ERR_MESSAGE_TRUNCATED : received;
}

typedef void (*rgsafemath_ucx_internal_merge_fn)(void *sum, const void *other);

static inline void rgsafemath_ucx_internal_merge_partial(void *sum, const void *other) {
    rgsafemath_partial_merge((rgsafemath_partial_t *)sum, (const rgsafemath_partial_t *)other, 1);
}

static inline void rgsafemath_ucx_internal_merge_digits(void *sum, const void *other) {
    int64_t *digits = (int64_t *)sum;
    const int64_t *others = (const int64_t *)other;
    for (int d = 0; d < RGSAFEMATH_SUM_DIGITS; ++d) digits[d] += others[d];
}

/* Merges the sums of all processes. `other` has the size of `sum`. In step k, two processes whose
 * numbers differ in bit k exchange their sums, so that all processes get the same bits. */
static inline ucs_status_t rgsafemath_ucx_internal_allreduce(
    rgsafemath_ucx_internal_step_t s, int n_ranks, void *sum, void *other,
    rgsafemath_ucx_internal_merge_fn merge) {
    int power = 1;
    while (power <= n_ranks / 2) power *= 2;
    /* The first 2 * extra processes are pairs. The second of a pair gives its sum to the first and
     * waits for the result. This leaves a power of two of processes. */
    const int extra = n_ranks - power, pair = s.rank < 2 * extra, partner = s.rank ^ 1;
    const unsigned phase = s.phase;
    ucs_status_t status = UCS_OK;
    if (pair && s.rank % 2 == 1) {
        status = rgsafemath_ucx_internal_exchange(&s, partner, sum, NULL);
        s.phase = phase + 2;
        return status != UCS_OK ? status
                                : rgsafemath_ucx_internal_exchange(&s, partner, NULL, sum);
    }
    if (pair) {
        status = rgsafemath_ucx_internal_exchange(&s, partner, NULL, other);
        if (status != UCS_OK) return status;
        merge(sum, other);
    }
    const int place = pair ? s.rank / 2 : s.rank - extra;
    s.phase = phase + 1;
    for (int bit = 1; bit < power; bit *= 2, ++s.step) {
        const int peer = place ^ bit;
        status = rgsafemath_ucx_internal_exchange(
            &s, peer < extra ? 2 * peer : peer + extra, sum, other);
        if (status != UCS_OK) return status;
        merge(sum, other);
    }
    s.phase = phase + 2;
    s.step = 0;
    return pair ? rgsafemath_ucx_internal_exchange(&s, partner, sum, NULL) : UCS_OK;
}

/* The sum of the numbers of all processes, for each of them. eps[p] is an endpoint to process p for
 * each p but `rank`. The next reduction needs another `epoch`. After an error, *out_sum has not
 * changed, and the other processes can wait for ever. */
static inline ucs_status_t rgsafemath_ucx_allreduce_repro_tag(
    ucp_worker_h worker,
    const ucp_ep_h *eps,
    int rank,
    int n_ranks,
    uint32_t epoch,
    const double *local_buf,
    size_t local_n,
    double *out_sum) {
    if (!out_sum || n_ranks < 1 || n_ranks > RGSAFEMATH_UCX_TAG_RANK_MAX || rank < 0 ||
        rank >= n_ranks || (n_ranks > 1 && (!worker || !eps))) {
        return UCS_ERR_INVALID_PARAM;
    }
    rgsafemath_ucx_internal_step_t s = {worker, eps, rank, epoch, 1, 0, 0};
    rgsafemath_partial_t sum = rgsafemath_partial_sum(local_buf, local_n), other;
    double result = 0.0;
    size_t open = 0, n_open = 0;
    s.bytes = sizeof(sum);
    ucs_status_t status = rgsafemath_ucx_internal_allreduce(
        s, n_ranks, &sum, &other, rgsafemath_ucx_internal_merge_partial);
    if (status != UCS_OK) return status;
    rgsafemath_partial_round(&sum, 1, &result, &open, &n_open);
    if (n_open) {
        /* All processes have the same bits in `sum`, and all of them get here. */
        int64_t digits[RGSAFEMATH_SUM_DIGITS], others[RGSAFEMATH_SUM_DIGITS];
        rgsafemath_sum_digits(local_buf, local_n, digits);
        s.phase = 4;
        s.bytes = sizeof(digits);
        status = rgsafemath_ucx_internal_allreduce(
            s, n_ranks, digits, others, rgsafemath_ucx_internal_merge_digits);
        if (status != UCS_OK) return status;
        result = rgsafemath_round_digits(digits);
    }
    *out_sum = result;
    return UCS_OK;
}

/*
 * The state of the reductions with active messages.
 * Each message has the number of its reduction, the epoch, in its header.
 * A send can complete before process 0 has received it, so that a fast
 * process can start the next reduction before process 0 is done with this
 * one. The callback merges the messages of the reduction that process 0 is
 * on, and keeps later ones in `early` until process 0 gets there.
 * Fill the state with zeros in each process before the first call. Process 0
 * must also call rgsafemath_ucx_am_register.
 */
#define RGSAFEMATH_UCX_AM_READY 0x5247414Du

typedef struct rgsafemath_ucx_am_early {
    uint32_t epoch;
    rgsafemath_repro_acc_t acc;
    struct rgsafemath_ucx_am_early *next;
} rgsafemath_ucx_am_early_t;

typedef struct rgsafemath_ucx_am_ctx {
    rgsafemath_repro_acc_t acc;
    int received_count;
    int failed;
    uint32_t epoch;
    uint32_t ready;
    int lost;
    rgsafemath_ucx_am_early_t *early;
} rgsafemath_ucx_am_ctx_t;

static inline void rgsafemath_ucx_am_ensure(rgsafemath_ucx_am_ctx_t *ctx) {
    if (ctx->ready != RGSAFEMATH_UCX_AM_READY) {
        ctx->early = NULL;
        ctx->epoch = 0;
        ctx->lost = 0;
        ctx->ready = RGSAFEMATH_UCX_AM_READY;
    }
}

static inline void rgsafemath_ucx_am_drop_early(rgsafemath_ucx_am_ctx_t *ctx) {
    if (ctx->ready != RGSAFEMATH_UCX_AM_READY) {
        return;
    }
    rgsafemath_ucx_am_early_t *node = ctx->early;
    while (node) {
        rgsafemath_ucx_am_early_t *next = node->next;
        free(node);
        node = next;
    }
    ctx->early = NULL;
}

static inline void rgsafemath_ucx_am_drain(rgsafemath_ucx_am_ctx_t *ctx) {
    rgsafemath_ucx_am_early_t **pp = &ctx->early;
    while (*pp) {
        rgsafemath_ucx_am_early_t *node = *pp;
        if (node->epoch == ctx->epoch) {
            *pp = node->next;
            rgsafemath_repro_acc_merge(&ctx->acc, &node->acc);
            ctx->received_count++;
            free(node);
        } else {
            pp = &node->next;
        }
    }
}

static inline ucs_status_t rgsafemath_ucx_am_recv_cb(
    void *arg,
    const void *header,
    size_t header_length,
    void *data,
    size_t length,
    const ucp_am_recv_param_t *param) {
    rgsafemath_ucx_am_ctx_t *ctx = (rgsafemath_ucx_am_ctx_t *)arg;
    const int rndv = (param != NULL) &&
        ((param->recv_attr & UCP_AM_RECV_ATTR_FLAG_RNDV) != 0);
    uint32_t msg_epoch = 0;
    const int header_ok = (header != NULL && header_length == sizeof(msg_epoch));
    if (header_ok) {
        memcpy(&msg_epoch, header, sizeof(msg_epoch));
    }
    const int payload_ok = (!rndv && header_ok && data != NULL &&
        length == sizeof(rgsafemath_repro_acc_t));
    if (ctx != NULL) {
        if (payload_ok) {
            rgsafemath_repro_acc_t incoming;
            memcpy(&incoming, data, sizeof(incoming));
            const uint32_t delta = msg_epoch - ctx->epoch;
            if (delta == 0) {
                rgsafemath_repro_acc_merge(&ctx->acc, &incoming);
                ctx->received_count++;
            } else if (delta < 0x80000000u) {
                rgsafemath_ucx_am_early_t *node =
                    (rgsafemath_ucx_am_early_t *)malloc(sizeof(*node));
                if (node == NULL) {
                    ctx->lost = 1;
                } else {
                    node->epoch = msg_epoch;
                    node->acc = incoming;
                    node->next = ctx->early;
                    ctx->early = node;
                }
            } else {
                ctx->failed = 1;
            }
        } else {
            ctx->failed = 1;
            ctx->received_count++;
        }
    }
    /* An error drops the descriptor of a rendezvous message, and its send fails.
     * For all other messages, the callback must return UCS_OK.
     */
    if (rndv) {
        return UCS_ERR_MESSAGE_TRUNCATED;
    }
    return UCS_OK;
}

static inline ucs_status_t rgsafemath_ucx_am_register(
    ucp_worker_h worker, rgsafemath_ucx_am_ctx_t *ctx) {
    rgsafemath_ucx_am_drop_early(ctx);
    ctx->acc = rgsafemath_repro_acc_init();
    ctx->received_count = 0;
    ctx->failed = 0;
    ctx->epoch = 0;
    ctx->lost = 0;
    ctx->early = NULL;
    ctx->ready = RGSAFEMATH_UCX_AM_READY;
    ucp_am_handler_param_t param;
    memset(&param, 0, sizeof(param));
    param.field_mask = UCP_AM_HANDLER_PARAM_FIELD_ID |
                       UCP_AM_HANDLER_PARAM_FIELD_CB |
                       UCP_AM_HANDLER_PARAM_FIELD_ARG;
    param.id = RGSAFEMATH_UCX_AM_ID;
    param.cb = rgsafemath_ucx_am_recv_cb;
    param.arg = ctx;
    return ucp_worker_set_am_recv_handler(worker, &param);
}

/*
 * The sum of the numbers of all processes, for process 0. Each other process
 * sends one message with the 552 bytes of its accumulator, and returns
 * without an answer. So it cannot learn whether fewer bytes would do, as in
 * rgsafemath_ucx_allreduce_repro_tag. Only process 0 writes out_sum.
 */
static inline ucs_status_t rgsafemath_ucx_reduce_repro_am(
    ucp_worker_h worker,
    const ucp_ep_h *eps,
    int rank,
    int n_ranks,
    rgsafemath_ucx_am_ctx_t *am_ctx,
    const double *local_buf,
    size_t local_n,
    double *out_sum) {
    if (!am_ctx || !worker || n_ranks <= 0 || rank < 0 || rank >= n_ranks) {
        return UCS_ERR_INVALID_PARAM;
    }
    if (rank != 0 && !eps) {
        return UCS_ERR_INVALID_PARAM;
    }
    rgsafemath_ucx_am_ensure(am_ctx);
    if (rank == 0 && am_ctx->lost) {
        return UCS_ERR_NO_MEMORY;
    }

    rgsafemath_repro_acc_t local_acc = rgsafemath_repro_acc_init();
    if (local_buf && local_n > 0) {
        rgsafemath_repro_acc_add_slice(&local_acc, local_buf, local_n);
    }

    if (rank == 0) {
        unsigned idle = 0u;
        rgsafemath_ucx_am_drain(am_ctx);
        rgsafemath_repro_acc_merge(&am_ctx->acc, &local_acc);
        while (am_ctx->received_count < n_ranks - 1) {
            rgsafemath_ucx_internal_progress(worker, &idle);
        }
        const int failed = am_ctx->failed;
        double sum = 0.0;
        if (!failed) {
            sum = rgsafemath_repro_acc_finalize(&am_ctx->acc);
        }
        am_ctx->acc = rgsafemath_repro_acc_init();
        am_ctx->received_count = 0;
        am_ctx->failed = 0;
        am_ctx->epoch++;
        if (failed) {
            return UCS_ERR_MESSAGE_TRUNCATED;
        }
        if (out_sum) {
            *out_sum = sum;
        }
        return UCS_OK;
    }
    /* Process 0 counts this reduction as well, whether the message gets there or not. */
    const uint32_t epoch = am_ctx->epoch++;
    ucp_request_param_t param;
    memset(&param, 0, sizeof(param));
    param.op_attr_mask = UCP_OP_ATTR_FIELD_FLAGS;
    param.flags = UCP_AM_SEND_FLAG_EAGER;
    return rgsafemath_ucx_internal_wait(
        worker,
        ucp_am_send_nbx(
            eps[0], RGSAFEMATH_UCX_AM_ID, &epoch, sizeof(epoch), &local_acc, sizeof(local_acc),
            &param));
}

#ifdef __cplusplus
}
#endif

#endif /* RGSAFEMATH_UCX_H */
