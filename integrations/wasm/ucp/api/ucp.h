/* In-process UCP used only by the WebAssembly collective test.
 * Mailboxes stand in for a fabric. This is not InfiniBand.
 */
#ifndef RGSAFEMATH_WASM_UCP_H
#define RGSAFEMATH_WASM_UCP_H

#include <stddef.h>
#include <stdint.h>

typedef int ucs_status_t;
typedef uint64_t ucp_tag_t;
typedef struct ucp_worker *ucp_worker_h;
typedef struct ucp_ep *ucp_ep_h;

#define UCS_OK 0
#define UCS_INPROGRESS 1
#define UCS_ERR_INVALID_PARAM (-1)
#define UCS_ERR_NO_MEMORY (-2)
#define UCS_ERR_MESSAGE_TRUNCATED (-3)
#define UCS_ERR_CANCELED (-4)

#define UCS_PTR_IS_ERR(_ptr) (((uintptr_t)(_ptr)) > ((uintptr_t)-4096))
#define UCS_PTR_IS_PTR(_ptr) (((uintptr_t)(_ptr) - 1u) < ((uintptr_t)-4096))
#define UCS_PTR_STATUS(_ptr) (UCS_PTR_IS_ERR(_ptr) ? (ucs_status_t)(intptr_t)(_ptr) : UCS_OK)

#define UCP_OP_ATTR_FIELD_CALLBACK ((uint64_t)1)
#define UCP_OP_ATTR_FIELD_USER_DATA ((uint64_t)2)
#define UCP_OP_ATTR_FIELD_FLAGS ((uint64_t)4)
#define UCP_OP_ATTR_FIELD_RECV_INFO ((uint64_t)8)
#define UCP_AM_SEND_FLAG_EAGER 1u

#define UCP_AM_HANDLER_PARAM_FIELD_ID ((uint64_t)1)
#define UCP_AM_HANDLER_PARAM_FIELD_CB ((uint64_t)2)
#define UCP_AM_HANDLER_PARAM_FIELD_ARG ((uint64_t)4)
#define UCP_AM_RECV_ATTR_FLAG_RNDV 1u

typedef struct ucp_tag_recv_info {
    ucp_tag_t sender_tag;
    size_t length;
} ucp_tag_recv_info_t;

typedef struct ucp_am_recv_param {
    unsigned recv_attr;
} ucp_am_recv_param_t;

typedef void (*ucp_send_nbx_callback_t)(void *request, ucs_status_t status, void *user_data);
typedef void (*ucp_tag_recv_nbx_callback_t)(
    void *request, ucs_status_t status, const ucp_tag_recv_info_t *info, void *user_data);
typedef ucs_status_t (*ucp_am_recv_callback_t)(
    void *arg,
    const void *header,
    size_t header_length,
    void *data,
    size_t length,
    const ucp_am_recv_param_t *param);

typedef struct ucp_request_param {
    uint64_t op_attr_mask;
    union {
        ucp_send_nbx_callback_t send;
        ucp_tag_recv_nbx_callback_t recv;
    } cb;
    void *user_data;
    unsigned flags;
    union {
        ucp_tag_recv_info_t *tag_info;
    } recv_info;
} ucp_request_param_t;

typedef struct ucp_am_handler_param {
    uint64_t field_mask;
    unsigned id;
    ucp_am_recv_callback_t cb;
    void *arg;
} ucp_am_handler_param_t;

struct ucp_worker {
    unsigned am_id;
    ucp_am_recv_callback_t am_cb;
    void *am_arg;
    int has_am;
};

struct ucp_ep {
    ucp_worker_h dest;
};

ucp_worker_h rgsafemath_wasm_ucp_worker(void);
ucp_ep_h rgsafemath_wasm_ucp_ep(ucp_worker_h dest);

void *ucp_tag_recv_nbx(
    ucp_worker_h worker,
    void *buffer,
    size_t count,
    ucp_tag_t tag,
    ucp_tag_t tag_mask,
    const ucp_request_param_t *param);
void *ucp_tag_send_nbx(
    ucp_ep_h ep, const void *buffer, size_t count, ucp_tag_t tag, const ucp_request_param_t *param);
ucs_status_t ucp_worker_set_am_recv_handler(ucp_worker_h worker, const ucp_am_handler_param_t *param);
void *ucp_am_send_nbx(
    ucp_ep_h ep,
    unsigned id,
    const void *header,
    size_t header_length,
    const void *buffer,
    size_t count,
    const ucp_request_param_t *param);
void ucp_worker_progress(ucp_worker_h worker);
ucs_status_t ucp_request_check_status(void *request);
ucs_status_t ucp_tag_recv_request_test(void *request, ucp_tag_recv_info_t *info);
void ucp_request_cancel(ucp_worker_h worker, void *request);
void ucp_request_free(void *request);

#endif
