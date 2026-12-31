/* MIT License -- Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
 *
 * Mailboxes for the tag and active-message calls in rgsafemath_ucx.h.
 * A send copies the payload into the destination worker.
 * The destination completes a posted receive, or an active-message
 * callback, from ucp_worker_progress.
 */
#include "ucp/api/ucp.h"

#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#define MSG_SLOTS 64
#define MSG_MAX 2048
#define HDR_MAX 16

typedef struct queued_msg {
    int live;
    int is_am;
    ucp_tag_t tag;
    unsigned am_id;
    size_t header_len;
    unsigned char header[HDR_MAX];
    size_t length;
    unsigned char data[MSG_MAX];
} queued_msg;

typedef struct recv_req recv_req;

struct ucp_worker {
    pthread_mutex_t mu;
    queued_msg inbox[MSG_SLOTS];
    recv_req *pending;
    int am_set;
    unsigned am_id;
    ucp_am_recv_callback_t am_cb;
    void *am_arg;
};

struct ucp_ep {
    ucp_worker_h dest;
};

struct recv_req {
    int completed;
    ucs_status_t status;
    ucp_tag_recv_info_t info;
    ucp_worker_h worker;
    void *buffer;
    size_t count;
    ucp_tag_t tag;
    ucp_tag_t tag_mask;
    ucp_request_param_t param;
    recv_req *next;
};

static int tag_match(ucp_tag_t have, ucp_tag_t want, ucp_tag_t mask) {
    return (have & mask) == (want & mask);
}

static void invoke_send_cb(const ucp_request_param_t *param, ucs_status_t status) {
    if (!param) {
        return;
    }
    if ((param->op_attr_mask & UCP_OP_ATTR_FIELD_CALLBACK) == 0 || !param->cb.send) {
        return;
    }
    param->cb.send(NULL, status, param->user_data);
}

static void invoke_recv_cb(recv_req *req, const ucp_tag_recv_info_t *info) {
    if ((req->param.op_attr_mask & UCP_OP_ATTR_FIELD_CALLBACK) == 0 || !req->param.cb.recv) {
        return;
    }
    req->param.cb.recv(req, req->status, info, req->param.user_data);
}

static queued_msg *alloc_slot(ucp_worker_h worker) {
    int i;
    for (i = 0; i < MSG_SLOTS; ++i) {
        if (!worker->inbox[i].live) {
            memset(&worker->inbox[i], 0, sizeof(worker->inbox[i]));
            worker->inbox[i].live = 1;
            return &worker->inbox[i];
        }
    }
    return NULL;
}

static void deliver_pending_locked(ucp_worker_h worker) {
    recv_req **link = &worker->pending;
    while (*link) {
        recv_req *req = *link;
        int i;
        int matched = 0;
        for (i = 0; i < MSG_SLOTS; ++i) {
            queued_msg *msg = &worker->inbox[i];
            ucp_tag_recv_info_t info;
            if (!msg->live || msg->is_am) {
                continue;
            }
            if (!tag_match(msg->tag, req->tag, req->tag_mask)) {
                continue;
            }
            if (msg->length != req->count) {
                req->status = UCS_ERR_MESSAGE_TRUNCATED;
            } else if (req->buffer) {
                memcpy(req->buffer, msg->data, msg->length);
                req->status = UCS_OK;
            } else {
                req->status = UCS_ERR_INVALID_PARAM;
            }
            info.sender_tag = msg->tag;
            info.length = msg->length;
            req->info = info;
            if ((req->param.op_attr_mask & UCP_OP_ATTR_FIELD_RECV_INFO) != 0 &&
                req->param.recv_info.tag_info) {
                *req->param.recv_info.tag_info = info;
            }
            msg->live = 0;
            req->completed = 1;
            *link = req->next;
            invoke_recv_cb(req, &info);
            matched = 1;
            break;
        }
        if (!matched) {
            link = &req->next;
        }
    }
}

static void deliver_am_locked(ucp_worker_h worker) {
    int i;
    if (!worker->am_set || !worker->am_cb) {
        return;
    }
    for (i = 0; i < MSG_SLOTS; ++i) {
        queued_msg *msg = &worker->inbox[i];
        ucp_am_recv_param_t param;
        if (!msg->live || !msg->is_am || msg->am_id != worker->am_id) {
            continue;
        }
        memset(&param, 0, sizeof(param));
        msg->live = 0;
        worker->am_cb(
            worker->am_arg,
            msg->header,
            msg->header_len,
            msg->data,
            msg->length,
            &param);
    }
}

ucp_worker_h rgsafemath_wasm_ucp_worker_new(void) {
    ucp_worker_h worker = (ucp_worker_h)calloc(1, sizeof(*worker));
    if (!worker) {
        return NULL;
    }
    pthread_mutex_init(&worker->mu, NULL);
    return worker;
}

ucp_ep_h rgsafemath_wasm_ucp_ep_new(ucp_worker_h dest) {
    ucp_ep_h ep;
    if (!dest) {
        return NULL;
    }
    ep = (ucp_ep_h)calloc(1, sizeof(*ep));
    if (!ep) {
        return NULL;
    }
    ep->dest = dest;
    return ep;
}

void rgsafemath_wasm_ucp_worker_free(ucp_worker_h worker) {
    recv_req *req;
    if (!worker) {
        return;
    }
    req = worker->pending;
    while (req) {
        recv_req *next = req->next;
        free(req);
        req = next;
    }
    pthread_mutex_destroy(&worker->mu);
    free(worker);
}

void rgsafemath_wasm_ucp_ep_free(ucp_ep_h ep) {
    free(ep);
}

static void *status_ptr(ucs_status_t status) {
    return (void *)(intptr_t)status;
}

void *ucp_tag_send_nbx(
    ucp_ep_h ep,
    const void *buffer,
    size_t count,
    ucp_tag_t tag,
    const ucp_request_param_t *param) {
    queued_msg *slot;
    if (!ep || !ep->dest || (!buffer && count != 0) || count > MSG_MAX) {
        return status_ptr(UCS_ERR_INVALID_PARAM);
    }
    pthread_mutex_lock(&ep->dest->mu);
    slot = alloc_slot(ep->dest);
    if (!slot) {
        pthread_mutex_unlock(&ep->dest->mu);
        return status_ptr(UCS_ERR_NO_MEMORY);
    }
    slot->is_am = 0;
    slot->tag = tag;
    slot->length = count;
    if (count && buffer) {
        memcpy(slot->data, buffer, count);
    }
    pthread_mutex_unlock(&ep->dest->mu);
    invoke_send_cb(param, UCS_OK);
    return NULL;
}

void *ucp_tag_recv_nbx(
    ucp_worker_h worker,
    void *buffer,
    size_t count,
    ucp_tag_t tag,
    ucp_tag_t tag_mask,
    const ucp_request_param_t *param) {
    int i;
    recv_req *req;
    if (!worker || count > MSG_MAX) {
        return status_ptr(UCS_ERR_INVALID_PARAM);
    }
    pthread_mutex_lock(&worker->mu);
    for (i = 0; i < MSG_SLOTS; ++i) {
        queued_msg *msg = &worker->inbox[i];
        if (!msg->live || msg->is_am || !tag_match(msg->tag, tag, tag_mask)) {
            continue;
        }
        if (msg->length != count) {
            msg->live = 0;
            pthread_mutex_unlock(&worker->mu);
            return status_ptr(UCS_ERR_MESSAGE_TRUNCATED);
        }
        if (buffer && count) {
            memcpy(buffer, msg->data, count);
        }
        {
            ucp_tag_recv_info_t info;
            info.sender_tag = msg->tag;
            info.length = msg->length;
            msg->live = 0;
            pthread_mutex_unlock(&worker->mu);
            if (param && (param->op_attr_mask & UCP_OP_ATTR_FIELD_RECV_INFO) != 0 &&
                param->recv_info.tag_info) {
                *param->recv_info.tag_info = info;
            }
            if (param && (param->op_attr_mask & UCP_OP_ATTR_FIELD_CALLBACK) && param->cb.recv) {
                param->cb.recv(NULL, UCS_OK, &info, param->user_data);
            }
        }
        return NULL;
    }
    req = (recv_req *)calloc(1, sizeof(*req));
    if (!req) {
        pthread_mutex_unlock(&worker->mu);
        return status_ptr(UCS_ERR_NO_MEMORY);
    }
    req->worker = worker;
    req->buffer = buffer;
    req->count = count;
    req->tag = tag;
    req->tag_mask = tag_mask;
    if (param) {
        req->param = *param;
    }
    req->next = worker->pending;
    worker->pending = req;
    pthread_mutex_unlock(&worker->mu);
    return req;
}

void *ucp_am_send_nbx(
    ucp_ep_h ep,
    unsigned id,
    const void *header,
    size_t header_length,
    const void *buffer,
    size_t count,
    const ucp_request_param_t *param) {
    queued_msg *slot;
    if (!ep || !ep->dest || header_length > HDR_MAX || count > MSG_MAX) {
        return status_ptr(UCS_ERR_INVALID_PARAM);
    }
    if ((header_length && !header) || (count && !buffer)) {
        return status_ptr(UCS_ERR_INVALID_PARAM);
    }
    pthread_mutex_lock(&ep->dest->mu);
    slot = alloc_slot(ep->dest);
    if (!slot) {
        pthread_mutex_unlock(&ep->dest->mu);
        return status_ptr(UCS_ERR_NO_MEMORY);
    }
    slot->is_am = 1;
    slot->am_id = id;
    slot->header_len = header_length;
    if (header_length) {
        memcpy(slot->header, header, header_length);
    }
    slot->length = count;
    if (count) {
        memcpy(slot->data, buffer, count);
    }
    pthread_mutex_unlock(&ep->dest->mu);
    invoke_send_cb(param, UCS_OK);
    return NULL;
}

ucs_status_t ucp_worker_set_am_recv_handler(ucp_worker_h worker, const ucp_am_handler_param_t *param) {
    if (!worker || !param || !param->cb) {
        return UCS_ERR_INVALID_PARAM;
    }
    pthread_mutex_lock(&worker->mu);
    worker->am_set = 1;
    worker->am_id = param->id;
    worker->am_cb = param->cb;
    worker->am_arg = param->arg;
    deliver_am_locked(worker);
    pthread_mutex_unlock(&worker->mu);
    return UCS_OK;
}

void ucp_worker_progress(ucp_worker_h worker) {
    if (!worker) {
        return;
    }
    pthread_mutex_lock(&worker->mu);
    deliver_pending_locked(worker);
    deliver_am_locked(worker);
    pthread_mutex_unlock(&worker->mu);
}

ucs_status_t ucp_request_check_status(void *request) {
    recv_req *req;
    ucs_status_t status;
    if (!UCS_PTR_IS_PTR(request)) {
        return UCS_PTR_STATUS(request);
    }
    req = (recv_req *)request;
    pthread_mutex_lock(&req->worker->mu);
    status = req->completed ? req->status : UCS_INPROGRESS;
    pthread_mutex_unlock(&req->worker->mu);
    return status;
}

ucs_status_t ucp_tag_recv_request_test(void *request, ucp_tag_recv_info_t *info) {
    recv_req *req;
    ucs_status_t status;
    if (!UCS_PTR_IS_PTR(request)) {
        return UCS_PTR_STATUS(request);
    }
    req = (recv_req *)request;
    pthread_mutex_lock(&req->worker->mu);
    status = req->completed ? req->status : UCS_INPROGRESS;
    if (status != UCS_INPROGRESS && info) {
        *info = req->info;
    }
    pthread_mutex_unlock(&req->worker->mu);
    return status;
}

void ucp_request_cancel(ucp_worker_h worker, void *request) {
    recv_req **link;
    if (!worker || !UCS_PTR_IS_PTR(request)) {
        return;
    }
    pthread_mutex_lock(&worker->mu);
    link = &worker->pending;
    while (*link) {
        if (*link == request) {
            recv_req *req = *link;
            *link = req->next;
            req->completed = 1;
            req->status = UCS_ERR_CANCELED;
            break;
        }
        link = &(*link)->next;
    }
    pthread_mutex_unlock(&worker->mu);
}

void ucp_request_free(void *request) {
    if (!UCS_PTR_IS_PTR(request)) {
        return;
    }
    free(request);
}
