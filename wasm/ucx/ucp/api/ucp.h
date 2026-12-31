/* MIT License -- Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>
 *
 * Subset of UCX UCP used by include/rgsafemath_ucx.h.
 * Tag and active-message payloads move through pthread mailboxes.
 * This is the WebAssembly transport. It does not open a UCX device.
 */
#ifndef RGSAFEMATH_WASM_UCP_H
#define RGSAFEMATH_WASM_UCP_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef uint64_t ucp_tag_t;
typedef int ucs_status_t;

typedef struct ucp_worker *ucp_worker_h;
typedef struct ucp_ep *ucp_ep_h;

#define UCS_OK 0
#define UCS_INPROGRESS 1
#define UCS_ERR_INVALID_PARAM (-1)
#define UCS_ERR_NO_MEMORY (-2)
#define UCS_ERR_MESSAGE_TRUNCATED (-3)
#define UCS_ERR_CANCELED (-4)

#define UCS_PTR_IS_ERR(_ptr) ((uintptr_t)(_ptr) >= (uintptr_t)-4095)
#define UCS_PTR_IS_PTR(_ptr) (((uintptr_t)(_ptr) - 1u) < ((uintptr_t)-4096))
#define UCS_PTR_STATUS(_ptr) (UCS_PTR_IS_ERR(_ptr) ? (ucs_status_t)(intptr_t)(_ptr) : UCS_OK)

#define UCP_OP_ATTR_FIELD_CALLBACK (1u << 0)
#define UCP_OP_ATTR_FIELD_USER_DATA (1u << 1)
#define UCP_OP_ATTR_FIELD_FLAGS (1u << 2)
#define UCP_OP_ATTR_FIELD_RECV_INFO (1u << 3)

#define UCP_AM_HANDLER_PARAM_FIELD_ID (1u << 0)
#define UCP_AM_HANDLER_PARAM_FIELD_CB (1u << 1)
#define UCP_AM_HANDLER_PARAM_FIELD_ARG (1u << 2)

#define UCP_AM_SEND_FLAG_EAGER (1u << 0)
#define UCP_AM_RECV_ATTR_FLAG_RNDV (1u << 0)

typedef struct ucp_tag_recv_info {
    ucp_tag_t sender_tag;
    size_t length;
} ucp_tag_recv_info_t;

typedef struct ucp_am_recv_param {
    uint64_t recv_attr;
} ucp_am_recv_param_t;

typedef void (*ucp_send_nbx_callback_t)(void *request, ucs_status_t status, void *user_data);
typedef void (*ucp_tag_recv_nbx_callback_t)(
    void *request,
    ucs_status_t status,
    const ucp_tag_recv_info_t *info,
    void *user_data);
typedef ucs_status_t (*ucp_am_recv_callback_t)(
    void *arg,
    const void *header,
    size_t header_length,
    void *data,
    size_t length,
    const ucp_am_recv_param_t *param);

typedef struct ucp_request_param {
    uint64_t op_attr_mask;
    struct {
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

void *ucp_tag_send_nbx(
    ucp_ep_h ep,
    const void *buffer,
    size_t count,
    ucp_tag_t tag,
    const ucp_request_param_t *param);
void *ucp_tag_recv_nbx(
    ucp_worker_h worker,
    void *buffer,
    size_t count,
    ucp_tag_t tag,
    ucp_tag_t tag_mask,
    const ucp_request_param_t *param);
void *ucp_am_send_nbx(
    ucp_ep_h ep,
    unsigned id,
    const void *header,
    size_t header_length,
    const void *buffer,
    size_t count,
    const ucp_request_param_t *param);
ucs_status_t ucp_worker_set_am_recv_handler(ucp_worker_h worker, const ucp_am_handler_param_t *param);
void ucp_worker_progress(ucp_worker_h worker);
ucs_status_t ucp_request_check_status(void *request);
ucs_status_t ucp_tag_recv_request_test(void *request, ucp_tag_recv_info_t *info);
void ucp_request_cancel(ucp_worker_h worker, void *request);
void ucp_request_free(void *request);

ucp_worker_h rgsafemath_wasm_ucp_worker_new(void);
ucp_ep_h rgsafemath_wasm_ucp_ep_new(ucp_worker_h dest);
void rgsafemath_wasm_ucp_worker_free(ucp_worker_h worker);
void rgsafemath_wasm_ucp_ep_free(ucp_ep_h ep);

#ifdef __cplusplus
}
#endif

#endif /* RGSAFEMATH_WASM_UCP_H */
