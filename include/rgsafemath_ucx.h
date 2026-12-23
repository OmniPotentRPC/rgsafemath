/* MIT License -- Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
 *
 * Direct UCX UCP (<ucp/api/ucp.h>) bit-exact, rank-invariant reproducible
 * collective primitives backed by rgsafemath's 552-byte ReproAcc POD.
 *
 * Provides two zero-MPI-runtime collective transports over any UCX UCP fabric
 * (InfiniBand/RoCE, CMA/POSIX/SysV shared memory, NVLink/CUDA-IPC, TCP):
 *   1. `rgsafemath_ucx_allreduce_repro_tag`: recursive-doubling + non-power-of-two
 *      folding over `ucp_tag_send_nbx` / `ucp_tag_recv_nbx`.
 *   2. `rgsafemath_ucx_reduce_repro_am`: UCX UCP Active-Message collective
 *      (`ucp_worker_set_am_recv_handler` + `ucp_am_send_nbx`) merging incoming
 *      552-byte `ReproAcc` frames inline inside the UCX progress engine callback.
 */
#ifndef RGSAFEMATH_UCX_H
#define RGSAFEMATH_UCX_H

#include "rgsafemath.h"

#include <ucp/api/ucp.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Disjoint tag fields: magic 16, epoch 16, phase 4, step 8, rank 20. */
#define RGSAFEMATH_UCX_TAG_RANK_MAX 1048576
#define RGSAFEMATH_UCX_AM_ID    ((unsigned)17)

static inline ucp_tag_t rgsafemath_ucx_make_tag(
    uint32_t epoch, unsigned phase, unsigned step, int rank_id) {
    return ((ucp_tag_t)0x5247ULL << 48)
        | (((ucp_tag_t)epoch & 0xFFFFULL) << 32)
        | (((ucp_tag_t)phase & 0xFULL) << 28)
        | (((ucp_tag_t)step & 0xFFULL) << 20)
        | ((ucp_tag_t)(unsigned)rank_id & 0xFFFFFULL);
}

typedef struct rgsafemath_ucx_req_state {
    int completed;
    ucs_status_t status;
} rgsafemath_ucx_req_state_t;

static void rgsafemath_ucx_send_cb(void *request, ucs_status_t status, void *user_data) {
    (void)request;
    rgsafemath_ucx_req_state_t *st = (rgsafemath_ucx_req_state_t *)user_data;
    if (st) {
        st->status = status;
        atomic_store_explicit((_Atomic int *)&st->completed, 1, memory_order_release);
    }
}

static void rgsafemath_ucx_recv_cb(
    void *request, ucs_status_t status, const ucp_tag_recv_info_t *info, void *user_data) {
    (void)request;
    (void)info;
    rgsafemath_ucx_req_state_t *st = (rgsafemath_ucx_req_state_t *)user_data;
    if (st) {
        st->status = status;
        atomic_store_explicit((_Atomic int *)&st->completed, 1, memory_order_release);
    }
}

static inline ucs_status_t rgsafemath_ucx_wait_req(
    ucp_worker_h worker, void *req, rgsafemath_ucx_req_state_t *st) {
    if (req == NULL) return UCS_OK;
    if (UCS_PTR_IS_ERR(req)) return UCS_PTR_STATUS(req);
    while (atomic_load_explicit((_Atomic int *)&st->completed, memory_order_acquire) == 0) {
        ucp_worker_progress(worker);
    }
    ucs_status_t s = st->status;
    ucp_request_free(req);
    return s;
}

static inline ucs_status_t rgsafemath_ucx_tag_exchange_acc(
    ucp_worker_h worker,
    ucp_ep_h peer_ep,
    const rgsafemath_repro_acc_t *send_acc,
    rgsafemath_repro_acc_t *recv_acc,
    ucp_tag_t send_tag,
    ucp_tag_t recv_tag) {
    rgsafemath_ucx_req_state_t r_st = {0, UCS_OK};
    rgsafemath_ucx_req_state_t s_st = {0, UCS_OK};

    ucp_request_param_t r_param;
    memset(&r_param, 0, sizeof(r_param));
    r_param.op_attr_mask = UCP_OP_ATTR_FIELD_CALLBACK | UCP_OP_ATTR_FIELD_USER_DATA;
    r_param.cb.recv = rgsafemath_ucx_recv_cb;
    r_param.user_data = &r_st;

    void *r_req = ucp_tag_recv_nbx(
        worker, recv_acc, sizeof(rgsafemath_repro_acc_t), recv_tag, (ucp_tag_t)-1ULL, &r_param);

    ucp_request_param_t s_param;
    memset(&s_param, 0, sizeof(s_param));
    s_param.op_attr_mask = UCP_OP_ATTR_FIELD_CALLBACK | UCP_OP_ATTR_FIELD_USER_DATA;
    s_param.cb.send = rgsafemath_ucx_send_cb;
    s_param.user_data = &s_st;

    void *s_req = ucp_tag_send_nbx(
        peer_ep, send_acc, sizeof(rgsafemath_repro_acc_t), send_tag, &s_param);

    ucs_status_t s1 = rgsafemath_ucx_wait_req(worker, s_req, &s_st);
    ucs_status_t s2 = rgsafemath_ucx_wait_req(worker, r_req, &r_st);
    return (s1 != UCS_OK) ? s1 : s2;
}

static inline ucs_status_t rgsafemath_ucx_tag_send_acc(
    ucp_worker_h worker, ucp_ep_h peer_ep, const rgsafemath_repro_acc_t *acc, ucp_tag_t tag) {
    rgsafemath_ucx_req_state_t s_st = {0, UCS_OK};
    ucp_request_param_t s_param;
    memset(&s_param, 0, sizeof(s_param));
    s_param.op_attr_mask = UCP_OP_ATTR_FIELD_CALLBACK | UCP_OP_ATTR_FIELD_USER_DATA;
    s_param.cb.send = rgsafemath_ucx_send_cb;
    s_param.user_data = &s_st;
    void *req = ucp_tag_send_nbx(peer_ep, acc, sizeof(rgsafemath_repro_acc_t), tag, &s_param);
    return rgsafemath_ucx_wait_req(worker, req, &s_st);
}

static inline ucs_status_t rgsafemath_ucx_tag_recv_acc(
    ucp_worker_h worker, rgsafemath_repro_acc_t *acc, ucp_tag_t tag) {
    rgsafemath_ucx_req_state_t r_st = {0, UCS_OK};
    ucp_request_param_t r_param;
    memset(&r_param, 0, sizeof(r_param));
    r_param.op_attr_mask = UCP_OP_ATTR_FIELD_CALLBACK | UCP_OP_ATTR_FIELD_USER_DATA;
    r_param.cb.recv = rgsafemath_ucx_recv_cb;
    r_param.user_data = &r_st;
    void *req = ucp_tag_recv_nbx(
        worker, acc, sizeof(rgsafemath_repro_acc_t), tag, (ucp_tag_t)-1ULL, &r_param);
    return rgsafemath_ucx_wait_req(worker, req, &r_st);
}

/*
 * Direct UCX UCP tag-matched bit-exact reproducible Allreduce over `n_ranks`
 * peers (supports arbitrary rank counts, including non-power-of-two, via
 * Rabenseifner/recursive-doubling reduction on 552-byte `ReproAcc` frames).
 *
 * `eps[p]` must be a valid `ucp_ep_h` to rank `p` (for `p != rank`).
 * `epoch` disambiguates consecutive collective calls.
 */
static inline ucs_status_t rgsafemath_ucx_allreduce_repro_tag(
    ucp_worker_h worker,
    const ucp_ep_h *eps,
    int rank,
    int n_ranks,
    uint32_t epoch,
    const double *local_buf,
    size_t local_n,
    double *out_sum) {
    if (!out_sum || n_ranks <= 0 || rank < 0 || rank >= n_ranks) {
        return UCS_ERR_INVALID_PARAM;
    }

    rgsafemath_repro_acc_t acc = rgsafemath_repro_acc_init();
    if (local_buf && local_n > 0) {
        rgsafemath_repro_acc_add_slice(&acc, local_buf, local_n);
    }
    if (n_ranks == 1) {
        *out_sum = rgsafemath_repro_acc_finalize(&acc);
        return UCS_OK;
    }

    if (!worker || !eps || n_ranks > RGSAFEMATH_UCX_TAG_RANK_MAX) {
        return UCS_ERR_INVALID_PARAM;
    }

    /* Largest power of two pof2 <= n_ranks, without a signed shift overflow. */
    int pof2 = 1;
    while (pof2 <= (n_ranks >> 1)) {
        pof2 <<= 1;
    }
    const int rem = n_ranks - pof2;
    ucs_status_t st = UCS_OK;

    /* Step 1: Fold extra ranks [2*rem ..] -> even ranks in [0 .. 2*rem-1]. */
    int vrank = -1;
    if (rank < 2 * rem) {
        if ((rank & 1) == 0) {
            rgsafemath_repro_acc_t peer_acc;
            st = rgsafemath_ucx_tag_recv_acc(
                worker, &peer_acc, rgsafemath_ucx_make_tag(epoch, 1, 0, rank + 1));
            if (st != UCS_OK) return st;
            rgsafemath_repro_acc_merge(&acc, &peer_acc);
            vrank = rank / 2;
        } else {
            st = rgsafemath_ucx_tag_send_acc(
                worker, eps[rank - 1], &acc, rgsafemath_ucx_make_tag(epoch, 1, 0, rank));
            if (st != UCS_OK) return st;
            vrank = -1;
        }
    } else {
        vrank = rank - rem;
    }

    /* Step 2: Recursive doubling across the pof2 active virtual ranks. */
    if (vrank != -1) {
        for (int mask = 1, step = 1; mask < pof2; mask <<= 1, ++step) {
            int vpeer = vrank ^ mask;
            int peer = (vpeer < rem) ? (2 * vpeer) : (vpeer + rem);
            rgsafemath_repro_acc_t peer_acc;
            ucp_tag_t s_tag = rgsafemath_ucx_make_tag(epoch, 2, (unsigned)step, rank);
            ucp_tag_t r_tag = rgsafemath_ucx_make_tag(epoch, 2, (unsigned)step, peer);
            st = rgsafemath_ucx_tag_exchange_acc(worker, eps[peer], &acc, &peer_acc, s_tag, r_tag);
            if (st != UCS_OK) return st;
            rgsafemath_repro_acc_merge(&acc, &peer_acc);
        }
    }

    /* Step 3: Unfold final ReproAcc back to odd folded ranks. */
    if (rank < 2 * rem) {
        if ((rank & 1) == 0) {
            st = rgsafemath_ucx_tag_send_acc(
                worker, eps[rank + 1], &acc, rgsafemath_ucx_make_tag(epoch, 3, 0, rank));
            if (st != UCS_OK) return st;
        } else {
            st = rgsafemath_ucx_tag_recv_acc(
                worker, &acc, rgsafemath_ucx_make_tag(epoch, 3, 0, rank - 1));
            if (st != UCS_OK) return st;
        }
    }

    *out_sum = rgsafemath_repro_acc_finalize(&acc);
    return UCS_OK;
}

/*
 * UCX Active-Message (UCP AM) receiver state.
 * Each eager payload carries a native-endian uint32 epoch in its header.
 * UCP eager completion is local: a fast rank can post the next reduction
 * before rank 0 consumes the current one. The callback merges only the
 * epoch rank 0 is on and keeps later epochs on `early` until that call.
 * Zero-initialize `am_ctx` on every rank before the first call. Rank 0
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

static void rgsafemath_ucx_am_ensure(rgsafemath_ucx_am_ctx_t *ctx) {
    if (ctx->ready != RGSAFEMATH_UCX_AM_READY) {
        ctx->early = NULL;
        ctx->epoch = 0;
        ctx->lost = 0;
        ctx->ready = RGSAFEMATH_UCX_AM_READY;
    }
}

static void rgsafemath_ucx_am_drop_early(rgsafemath_ucx_am_ctx_t *ctx) {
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

static void rgsafemath_ucx_am_drain(rgsafemath_ucx_am_ctx_t *ctx) {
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

static ucs_status_t rgsafemath_ucx_am_recv_cb(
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
    /* Eager callbacks may only return UCS_OK. A rendezvous descriptor is not
     * a ReproAcc: returning an error drops it and fails the matching send.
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
 * Direct UCX UCP Active-Message bit-exact reproducible reduce-to-root.
 * Every non-root rank sends an eager Active Message carrying its 552-byte
 * ReproAcc plus a uint32 epoch. Rank 0 merges the current epoch inside
 * rgsafemath_ucx_am_recv_cb and holds later epochs for the matching call.
 * Only rank 0 writes out_sum. This is not a broadcast.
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
        rgsafemath_ucx_am_drain(am_ctx);
        rgsafemath_repro_acc_merge(&am_ctx->acc, &local_acc);
        while (am_ctx->received_count < n_ranks - 1) {
            ucp_worker_progress(worker);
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
    const uint32_t epoch = am_ctx->epoch;
    rgsafemath_ucx_req_state_t s_st = {0, UCS_OK};
    ucp_request_param_t param;
    memset(&param, 0, sizeof(param));
    param.op_attr_mask = UCP_OP_ATTR_FIELD_CALLBACK |
                         UCP_OP_ATTR_FIELD_USER_DATA |
                         UCP_OP_ATTR_FIELD_FLAGS;
    param.cb.send = rgsafemath_ucx_send_cb;
    param.user_data = &s_st;
    param.flags = UCP_AM_SEND_FLAG_EAGER;
    void *req = ucp_am_send_nbx(
        eps[0], RGSAFEMATH_UCX_AM_ID, &epoch, sizeof(epoch),
        &local_acc, sizeof(local_acc), &param);
    ucs_status_t st = rgsafemath_ucx_wait_req(worker, req, &s_st);
    if (st == UCS_OK) {
        am_ctx->epoch++;
    }
    return st;
}

#ifdef __cplusplus
}
#endif

#endif /* RGSAFEMATH_UCX_H */
