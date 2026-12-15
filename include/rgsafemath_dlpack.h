/* MIT License — Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org> */
#ifndef RGSAFEMATH_DLPACK_H
#define RGSAFEMATH_DLPACK_H

#include "rgsafemath.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Standard DLPack v0.8/v1.0 ABI layout. Guarded by DLPACK_DLPACK_H_ so
 * downstream code may either include <dlpack/dlpack.h> first or use this
 * self-contained header with zero external dependencies.
 */
#ifndef DLPACK_DLPACK_H_
#define DLPACK_DLPACK_H_

typedef enum {
    kDLCPU = 1,
    kDLCUDA = 2,
    kDLCUDAHost = 3,
    kDLOpenCL = 4,
    kDLVulkan = 7,
    kDLMetal = 8,
    kDLVPI = 9,
    kDLROCM = 10,
    kDLROCMHost = 11,
    kDLExtDev = 12,
    kDLCUDAManaged = 13,
    kDLOneAPI = 14,
    kDLWebGPU = 15,
    kDLHexagon = 16,
} DLDeviceType;

typedef struct {
    DLDeviceType device_type;
    int32_t device_id;
} DLDevice;

typedef enum {
    kDLInt = 0U,
    kDLUInt = 1U,
    kDLFloat = 2U,
    kDLOpaqueHandle = 3U,
    kDLBfloat = 4U,
    kDLComplex = 5U,
    kDLBool = 6U,
} DLDataTypeCode;

typedef struct {
    uint8_t code;
    uint8_t bits;
    uint16_t lanes;
} DLDataType;

typedef struct {
    void *data;
    DLDevice device;
    int32_t ndim;
    DLDataType dtype;
    int64_t *shape;
    int64_t *strides;
    uint64_t byte_offset;
} DLTensor;

typedef struct DLManagedTensor {
    DLTensor dl_tensor;
    void *manager_ctx;
    void (*deleter)(struct DLManagedTensor *self);
} DLManagedTensor;

#endif /* DLPACK_DLPACK_H_ */

/* Zero-copy DLPack CPU tensor dispatch (supports f64, f32, f16, bf16). */
int32_t rgsafemath_dlpack_sum2(const DLTensor *tensor, double *out);
int32_t rgsafemath_dlpack_repro_sum(const DLTensor *tensor, double *out);
int32_t rgsafemath_dlpack_dot2(const DLTensor *x, const DLTensor *y, double *out);
int32_t rgsafemath_dlpack_repro_dot(const DLTensor *x, const DLTensor *y, double *out);
int32_t rgsafemath_dlpack_ozaki2_gemm(
    const DLTensor *a, const DLTensor *b, double *out_val, double *out_bound);

#ifdef __cplusplus
}
#endif

#endif /* RGSAFEMATH_DLPACK_H */
