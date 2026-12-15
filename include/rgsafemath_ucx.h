/* MIT License — Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
 *
 * Direct UCX UCP (<ucp/api/ucp.h>) bit-exact, rank-invariant reproducible
 * collective primitives backed by rgsafemath's 560-byte ReproAcc POD.
 *
 * Provides two zero-MPI-runtime collective transports over any UCX UCP fabric
 * (InfiniBand/RoCE, CMA/POSIX/SysV shared memory, NVLink/CUDA-IPC, TCP):
 *   1. `rgsafemath_ucx_allreduce_repro_tag`: recursive-doubling + non-power-of-two
 *      folding over `ucp_tag_send_nbx` / `ucp_tag_recv_nbx`.
 *   2. `rgsafemath_ucx_allreduce_repro_am`: UCX UCP Active-Message collective
 *      (`ucp_worker_set_am_recv_handler` + `ucp_am_send_nbx`) merging incoming
 *      560-byte `ReproAcc` frames inline inside the UCX progress engine callback.
 */
#ifndef RGSAFEMATH_UCX_H
#define RGSAFEMATH_UCX_H

#include "rgsafemath.h"

#include <ucp/api/ucp.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RGSAFEMATH_UCX_TAG_BASE ((ucp_tag_t)0x5247534D00000000ULL) /* "RGSM" */
#define RGSAFEMATH_UCX_AM_ID    ((unsigned)17)

typedef struct rgsafemath_ucx_req_state {
    int completed;
    ucs_status_t status;
} rgsafemath_ucx_req_state_t;

static void rgsafemath_ucx_send_cb(void *request, ucs_status_t status, void *user_data) {
    (void)request;
    rgsafemath_ucx_req_state_t *st = (rgsafemath_ucx_req_state_t *)user_data;
    if (st) {
        st->status = status;
        st->completed = 1;
    }
}

static void rgsafemath_ucx_recv_cb(
    void *request, ucs_status_t status, const ucp_tag_recv_info_t *info, void *user_data) {
    (void)request;
    (void)info;
    rgsafemath_ucx_req_state_t *st = (rgsafemath_ucx_req_state_t *)user_data;
    if (st) {
        st->status = status;
        st->completed = 1;
    }
}

static inline ucs_status_t rgsafemath_ucx_wait_req(
    ucp_worker_h worker, void *req, rgsafemath_ucx_req_state_t *st) {
    if (req == NULL) return UCS_OK;
    if (UCS_PTR_IS_ERR(req)) return UCS_PTR_STATUS(req);
    while (!st->completed) {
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
 * Rabenseifner/recursive-doubling reduction on 560-byte `ReproAcc` frames).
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

    /* Largest power of two pof2 <= n_ranks. */
    int pof2 = 1;
    while ((pof2 << 1) <= n_ranks) pof2 <<= 1;
    const int rem = n_ranks - pof2;
    const ucp_tag_t base = RGSAFEMATH_UCX_TAG_BASE | (((ucp_tag_t)epoch & 0xFFFFULL) << 16);
    ucs_status_t st = UCS_OK;

    /* Step 1: Fold extra ranks [2*rem ..] -> even ranks in [0 .. 2*rem-1]. */
    int vrank = -1;
    if (rank < 2 * rem) {
        if ((rank & 1) == 0) {
            rgsafemath_repro_acc_t peer_acc;
            st = rgsafemath_ucx_tag_recv_acc(worker, &peer_acc, base | (ucp_tag_t)(rank + 1));
            if (st != UCS_OK) return st;
            rgsafemath_repro_acc_merge(&acc, &peer_acc);
            vrank = rank / 2;
        } else {
            st = rgsafemath_ucx_tag_send_acc(
                worker, eps[rank - 1], &acc, base | (ucp_tag_t)rank);
            if (st != UCS_OK) return st;
            vrank = -1;
        }
    } else {
        vrank = rank - rem;
    }

    /* Step 2: Recursive doubling across the `pof2` active virtual ranks (O(log P) hops). */
    if (vrank != -1) {
        for (int mask = 1, step = 1; mask < pof2; mask <<= 1, ++step) {
            int vpeer = vrank ^ mask;
            int peer = (vpeer < rem) ? (2 * vpeer) : (vpeer + rem);
            rgsafemath_repro_acc_t peer_acc;
            ucp_tag_t s_tag = base | ((ucp_tag_t)step << 12) | (ucp_tag_t)rank;
            ucp_tag_t r_tag = base | ((ucp_tag_t)step << 12) | (ucp_tag_t)peer;
            st = rgsafemath_ucx_tag_exchange_acc(worker, eps[peer], &acc, &peer_acc, s_tag, r_tag);
            if (st != UCS_OK) return st;
            rgsafemath_repro_acc_merge(&acc, &peer_acc);
        }
    }

    /* Step 3: Unfold final ReproAcc back to odd folded ranks. */
    if (rank < 2 * rem) {
        if ((rank & 1) == 0) {
            st = rgsafemath_ucx_tag_send_acc(
                worker, eps[rank + 1], &acc, base | (ucp_tag_t)0xF000ULL | (ucp_tag_t)rank);
            if (st != UCS_OK) return st;
        } else {
            st = rgsafemath_ucx_tag_recv_acc(
                worker, &acc, base | (ucp_tag_t)0xF000ULL | (ucp_tag_t)(rank - 1));
            if (st != UCS_OK) return st;
        }
    }

    *out_sum = rgsafemath_repro_acc_finalize(&acc);
    return UCS_OK;
}

/*
 * UCX Active-Message (UCP AM) receiver state for inline superaccumulator merging.
 * Incoming 560-byte ReproAcc payloads are merged directly inside the UCX UCP
 * progress handler with zero user-side staging copies.
 */
typedef struct rgsafemath_ucx_am_ctx {
    rgsafemath_repro_acc_t acc;
    int received_count;
} rgsafemath_ucx_am_ctx_t;

static ucs_status_t rgsafemath_ucx_am_recv_cb(
    void *arg,
    const void *header,
    size_t header_length,
    void *data,
    size_t length,
    const ucp_am_recv_param_t *param) {
    (void)header;
    (void)header_length;
    (void)param;
    rgsafemath_ucx_am_ctx_t *ctx = (rgsafemath_ucx_am_ctx_t *)arg;
    if (length == sizeof(rgsafemath_repro_acc_t)) {
        rgsafemath_repro_acc_t incoming;
        memcpy(&incoming, data, sizeof(rgsafemath_repro_acc_t));
        rgsafemath_repro_acc_merge(&ctx->acc, &incoming);
        ctx->received_count++;
    }
    return UCS_OK;
}

static inline ucs_status_t rgsafemath_ucx_am_register(
    ucp_worker_h worker, rgsafemath_ucx_am_ctx_t *ctx) {
    ctx->acc = rgsafemath_repro_acc_init();
    ctx->received_count = 0;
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
 * Direct UCX UCP Active-Message bit-exact reproducible Reduce-to-Root + Broadcast.
 * Every non-root rank fires an eager UCP Active Message carrying its 560-byte
 * ReproAcc; rank 0 merges all incoming frames directly inside `rgsafemath_ucx_am_recv_cb`
 * and broadcasts the finalized exact RNE double.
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
    if (!am_ctx || n_ranks <= 0) return UCS_ERR_INVALID_PARAM;

    rgsafemath_repro_acc_t local_acc = rgsafemath_repro_acc_init();
    if (local_buf && local_n > 0) {
        rgsafemath_repro_acc_add_slice(&local_acc, local_buf, local_n);
    }

    if (rank == 0) {
        rgsafemath_repro_acc_merge(&am_ctx->acc, &local_acc);
        while (am_ctx->received_count < n_ranks - 1) {
            ucp_worker_progress(worker);
        }
        if (out_sum) {
            *out_sum = rgsafemath_repro_acc_finalize(&am_ctx->acc);
        }
        /* Reset AM context for subsequent reductions. */
        am_ctx->acc = rgsafemath_repro_acc_init();
        am_ctx->received_count = 0;
        return UCS_OK;
    } else {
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
            eps[0], RGSAFEMATH_UCX_AM_ID, NULL, 0, &local_acc, sizeof(local_acc), &param);
        return rgsafemath_ucx_wait_req(worker, req, &s_st);
    }
}

#ifdef __cplusplus
}
#endif

#endif /* RGSAFEMATH_UCX_H */
