#include "ucp/api/ucp.h"

#include <pthread.h>
#include <stdlib.h>
#include <string.h>

typedef struct message {
    ucp_worker_h dest;
    int active;
    ucp_tag_t tag;
    unsigned char *bytes;
    size_t length;
    unsigned char *header;
    size_t header_length;
    struct message *next;
} message_t;

typedef struct request {
    ucp_worker_h worker;
    void *buffer;
    size_t length;
    ucp_tag_t tag;
    ucp_tag_t mask;
    ucp_tag_recv_nbx_callback_t callback;
    void *user_data;
    ucp_tag_recv_info_t *out_info;
    ucp_tag_recv_info_t info;
    ucs_status_t status;
    int pending;
    struct request *next;
} request_t;

static message_t *messages;
static request_t *pending;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;

ucp_worker_h rgsafemath_wasm_ucp_worker(void) {
    ucp_worker_h worker = (ucp_worker_h)calloc(1, sizeof(*worker));
    return worker;
}

ucp_ep_h rgsafemath_wasm_ucp_ep(ucp_worker_h dest) {
    ucp_ep_h ep = (ucp_ep_h)calloc(1, sizeof(*ep));
    if (ep != NULL) {
        ep->dest = dest;
    }
    return ep;
}

static int tag_match(ucp_tag_t have, ucp_tag_t want, ucp_tag_t mask) {
    return (have & mask) == (want & mask);
}

static void deliver(request_t *req, message_t *msg) {
    size_t n = req->length < msg->length ? req->length : msg->length;
    if (n > 0 && req->buffer != NULL && msg->bytes != NULL) {
        memcpy(req->buffer, msg->bytes, n);
    }
    req->info.sender_tag = msg->tag;
    req->info.length = msg->length;
    req->status = (msg->length > req->length) ? UCS_ERR_MESSAGE_TRUNCATED : UCS_OK;
    if (req->out_info != NULL) {
        *req->out_info = req->info;
    }
    if (req->callback != NULL) {
        req->callback(req, req->status, &req->info, req->user_data);
    }
    req->pending = 0;
}

static void match_locked(ucp_worker_h worker) {
    request_t **rp = &pending;
    while (*rp != NULL) {
        request_t *req = *rp;
        if (req->worker != worker) {
            rp = &req->next;
            continue;
        }
        message_t **mp = &messages;
        int found = 0;
        while (*mp != NULL) {
            message_t *msg = *mp;
            if (!msg->active && msg->dest == worker && tag_match(msg->tag, req->tag, req->mask)) {
                *mp = msg->next;
                deliver(req, msg);
                free(msg->bytes);
                free(msg->header);
                free(msg);
                *rp = req->next;
                found = 1;
                break;
            }
            mp = &msg->next;
        }
        if (!found) {
            rp = &req->next;
        }
    }
}

static void progress_am(ucp_worker_h worker) {
    for (;;) {
        message_t *msg = NULL;
        pthread_mutex_lock(&lock);
        message_t **mp = &messages;
        while (*mp != NULL) {
            if ((*mp)->active && (*mp)->dest == worker && worker->has_am &&
                (*mp)->tag == worker->am_id) {
                msg = *mp;
                *mp = msg->next;
                break;
            }
            mp = &(*mp)->next;
        }
        pthread_mutex_unlock(&lock);
        if (msg == NULL) {
            return;
        }
        ucp_am_recv_param_t param;
        memset(&param, 0, sizeof(param));
        if (worker->am_cb != NULL) {
            worker->am_cb(
                worker->am_arg,
                msg->header,
                msg->header_length,
                msg->bytes,
                msg->length,
                &param);
        }
        free(msg->bytes);
        free(msg->header);
        free(msg);
    }
}

void *ucp_tag_recv_nbx(
    ucp_worker_h worker,
    void *buffer,
    size_t count,
    ucp_tag_t tag,
    ucp_tag_t tag_mask,
    const ucp_request_param_t *param) {
    request_t *req = (request_t *)calloc(1, sizeof(*req));
    if (req == NULL) {
        return (void *)(intptr_t)UCS_ERR_NO_MEMORY;
    }
    req->worker = worker;
    req->buffer = buffer;
    req->length = count;
    req->tag = tag;
    req->mask = tag_mask;
    req->status = UCS_INPROGRESS;
    req->pending = 1;
    if (param != NULL) {
        if ((param->op_attr_mask & UCP_OP_ATTR_FIELD_CALLBACK) != 0) {
            req->callback = param->cb.recv;
        }
        if ((param->op_attr_mask & UCP_OP_ATTR_FIELD_USER_DATA) != 0) {
            req->user_data = param->user_data;
        }
        if ((param->op_attr_mask & UCP_OP_ATTR_FIELD_RECV_INFO) != 0) {
            req->out_info = param->recv_info.tag_info;
        }
    }
    pthread_mutex_lock(&lock);
    req->next = pending;
    pending = req;
    match_locked(worker);
    int still = req->pending;
    ucs_status_t st = req->status;
    pthread_mutex_unlock(&lock);
    if (!still) {
        free(req);
        return st == UCS_OK ? NULL : (void *)(intptr_t)st;
    }
    return req;
}

static void *enqueue_send(
    ucp_ep_h ep,
    int active,
    ucp_tag_t tag,
    const void *header,
    size_t header_length,
    const void *buffer,
    size_t count,
    const ucp_request_param_t *param) {
    if (ep == NULL || ep->dest == NULL) {
        return (void *)(intptr_t)UCS_ERR_INVALID_PARAM;
    }
    message_t *msg = (message_t *)calloc(1, sizeof(*msg));
    if (msg == NULL) {
        return (void *)(intptr_t)UCS_ERR_NO_MEMORY;
    }
    msg->dest = ep->dest;
    msg->active = active;
    msg->tag = tag;
    msg->length = count;
    msg->header_length = header_length;
    if (count > 0 && buffer != NULL) {
        msg->bytes = (unsigned char *)malloc(count);
        if (msg->bytes == NULL) {
            free(msg);
            return (void *)(intptr_t)UCS_ERR_NO_MEMORY;
        }
        memcpy(msg->bytes, buffer, count);
    }
    if (header_length > 0 && header != NULL) {
        msg->header = (unsigned char *)malloc(header_length);
        if (msg->header == NULL) {
            free(msg->bytes);
            free(msg);
            return (void *)(intptr_t)UCS_ERR_NO_MEMORY;
        }
        memcpy(msg->header, header, header_length);
    }
    pthread_mutex_lock(&lock);
    msg->next = messages;
    messages = msg;
    if (!active) {
        match_locked(ep->dest);
    }
    pthread_mutex_unlock(&lock);
    if (param != NULL && (param->op_attr_mask & UCP_OP_ATTR_FIELD_CALLBACK) != 0 &&
        param->cb.send != NULL) {
        param->cb.send(NULL, UCS_OK, param->user_data);
    }
    return NULL;
}

void *ucp_tag_send_nbx(
    ucp_ep_h ep, const void *buffer, size_t count, ucp_tag_t tag, const ucp_request_param_t *param) {
    return enqueue_send(ep, 0, tag, NULL, 0, buffer, count, param);
}

ucs_status_t ucp_worker_set_am_recv_handler(ucp_worker_h worker, const ucp_am_handler_param_t *param) {
    if (worker == NULL || param == NULL || param->cb == NULL) {
        return UCS_ERR_INVALID_PARAM;
    }
    worker->am_id = param->id;
    worker->am_cb = param->cb;
    worker->am_arg = param->arg;
    worker->has_am = 1;
    return UCS_OK;
}

void *ucp_am_send_nbx(
    ucp_ep_h ep,
    unsigned id,
    const void *header,
    size_t header_length,
    const void *buffer,
    size_t count,
    const ucp_request_param_t *param) {
    return enqueue_send(ep, 1, (ucp_tag_t)id, header, header_length, buffer, count, param);
}

void ucp_worker_progress(ucp_worker_h worker) {
    if (worker == NULL) {
        return;
    }
    pthread_mutex_lock(&lock);
    match_locked(worker);
    pthread_mutex_unlock(&lock);
    progress_am(worker);
}

ucs_status_t ucp_request_check_status(void *request) {
    if (!UCS_PTR_IS_PTR(request)) {
        return UCS_PTR_STATUS(request);
    }
    request_t *req = (request_t *)request;
    pthread_mutex_lock(&lock);
    ucs_status_t st = req->pending ? UCS_INPROGRESS : req->status;
    pthread_mutex_unlock(&lock);
    return st;
}

ucs_status_t ucp_tag_recv_request_test(void *request, ucp_tag_recv_info_t *info) {
    if (!UCS_PTR_IS_PTR(request)) {
        return UCS_PTR_STATUS(request);
    }
    request_t *req = (request_t *)request;
    pthread_mutex_lock(&lock);
    ucs_status_t st = req->pending ? UCS_INPROGRESS : req->status;
    if (st != UCS_INPROGRESS && info != NULL) {
        *info = req->info;
    }
    pthread_mutex_unlock(&lock);
    return st;
}

void ucp_request_cancel(ucp_worker_h worker, void *request) {
    (void)worker;
    if (!UCS_PTR_IS_PTR(request)) {
        return;
    }
    pthread_mutex_lock(&lock);
    request_t **rp = &pending;
    while (*rp != NULL) {
        if (*rp == request) {
            request_t *req = *rp;
            *rp = req->next;
            req->pending = 0;
            req->status = UCS_ERR_CANCELED;
            break;
        }
        rp = &(*rp)->next;
    }
    pthread_mutex_unlock(&lock);
}

void ucp_request_free(void *request) {
    if (!UCS_PTR_IS_PTR(request)) {
        return;
    }
    pthread_mutex_lock(&lock);
    request_t **rp = &pending;
    while (*rp != NULL) {
        if (*rp == request) {
            *rp = (*rp)->next;
            break;
        }
        rp = &(*rp)->next;
    }
    pthread_mutex_unlock(&lock);
    free(request);
}
