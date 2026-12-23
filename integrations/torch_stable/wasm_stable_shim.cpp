/* MIT License -- Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org> */
/*
 * Shim of the PyTorch 2.16 stable ABI entry points used by the CPU
 * registrations in rgsafemath_stable.cpp. This is not libtorch.
 * RGSAFEMATH_STABLE_WITH_CUDA stays undefined, so the CUDA registrations
 * are not compiled.
 */
#include <torch/csrc/inductor/aoti_torch/generated/c_shim_aten.h>
#include <torch/csrc/stable/c/shim.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <map>
#include <new>
#include <string>
#include <vector>

namespace {

struct Tensor {
    int refcount;
    int32_t dtype;
    int32_t device_type;
    int32_t device_index;
    bool conj;
    bool neg;
    std::vector<int64_t> sizes;
    std::vector<int64_t> strides;
    void *storage;
    size_t nbytes;
};

using Boxed = void (*)(StableIValue *, uint64_t, uint64_t);

std::map<std::string, Boxed> &impls() {
    // Function-local so a registrar in another translation unit can run
    // before this file's ordinary globals are constructed.
    static std::map<std::string, Boxed> registered;
    return registered;
}

int64_t numel_of(const Tensor *tensor) {
    if (tensor->sizes.empty()) {
        return 1;
    }
    int64_t n = 1;
    for (int64_t size : tensor->sizes) {
        n *= size;
    }
    return n;
}

void fill_strides(Tensor *tensor) {
    tensor->strides.assign(tensor->sizes.size(), 0);
    int64_t stride = 1;
    for (int index = static_cast<int>(tensor->sizes.size()) - 1; index >= 0; --index) {
        tensor->strides[static_cast<size_t>(index)] = stride;
        const int64_t size = tensor->sizes[static_cast<size_t>(index)];
        stride *= size == 0 ? 1 : size;
    }
}

size_t element_bytes(int32_t dtype) {
    if (dtype == aoti_torch_dtype_float64() || dtype == aoti_torch_dtype_int64() ||
        dtype == aoti_torch_dtype_uint64()) {
        return 8;
    }
    if (dtype == aoti_torch_dtype_complex128()) {
        return 16;
    }
    if (dtype == aoti_torch_dtype_float32() || dtype == aoti_torch_dtype_int32() ||
        dtype == aoti_torch_dtype_uint32() || dtype == aoti_torch_dtype_complex32()) {
        return 4;
    }
    if (dtype == aoti_torch_dtype_bfloat16() || dtype == aoti_torch_dtype_float16() ||
        dtype == aoti_torch_dtype_int16() || dtype == aoti_torch_dtype_uint16()) {
        return 2;
    }
    if (dtype == aoti_torch_dtype_complex64()) {
        return 8;
    }
    return 1;
}

Tensor *as_tensor(AtenTensorHandle handle) { return reinterpret_cast<Tensor *>(handle); }

void decref(Tensor *tensor) {
    if (tensor == nullptr) {
        return;
    }
    if (--tensor->refcount == 0) {
        std::free(tensor->storage);
        delete tensor;
    }
}

Tensor *make_tensor(const int64_t *sizes, int64_t rank, int32_t dtype, int32_t device_type,
                    const void *src) {
    auto *tensor = new Tensor();
    tensor->refcount = 1;
    tensor->dtype = dtype;
    tensor->device_type = device_type;
    tensor->device_index = 0;
    tensor->conj = false;
    tensor->neg = false;
    tensor->sizes.assign(sizes, sizes + rank);
    fill_strides(tensor);
    const int64_t count = numel_of(tensor);
    tensor->nbytes = static_cast<size_t>(count) * element_bytes(dtype);
    const size_t alloc = tensor->nbytes == 0 ? 16 : (tensor->nbytes + 15) & ~size_t{15};
    tensor->storage = std::aligned_alloc(16, alloc);
    if (tensor->storage == nullptr) {
        delete tensor;
        return nullptr;
    }
    if (src != nullptr && tensor->nbytes > 0) {
        std::memcpy(tensor->storage, src, tensor->nbytes);
    } else {
        std::memset(tensor->storage, 0, alloc);
    }
    return tensor;
}

Tensor *clone_tensor(const Tensor *src) {
    Tensor *copy = make_tensor(src->sizes.data(), static_cast<int64_t>(src->sizes.size()), src->dtype,
                               src->device_type, src->storage);
    if (copy != nullptr) {
        copy->conj = src->conj;
        copy->neg = src->neg;
        copy->device_index = src->device_index;
    }
    return copy;
}

StableIValue pack_handle(AtenTensorHandle handle) {
    StableIValue value = 0;
    std::memcpy(&value, &handle, sizeof(handle));
    return value;
}

AtenTensorHandle unpack_handle(StableIValue value) {
    AtenTensorHandle handle = nullptr;
    std::memcpy(&handle, &value, sizeof(handle));
    return handle;
}

}  // namespace

extern "C" {

uint64_t aoti_torch_abi_version(void) {
    return (2ULL << 56) | (16ULL << 48);
}

const char *torch_exception_get_what(void) { return ""; }

const char *torch_exception_get_what_without_backtrace(void) { return ""; }

#define RG_DTYPE(name, code) \
    int32_t name(void) { return code; }

RG_DTYPE(aoti_torch_dtype_uint8, 1)
RG_DTYPE(aoti_torch_dtype_int8, 2)
RG_DTYPE(aoti_torch_dtype_int16, 3)
RG_DTYPE(aoti_torch_dtype_int32, 4)
RG_DTYPE(aoti_torch_dtype_int64, 5)
RG_DTYPE(aoti_torch_dtype_float16, 6)
RG_DTYPE(aoti_torch_dtype_float32, 7)
RG_DTYPE(aoti_torch_dtype_float64, 8)
RG_DTYPE(aoti_torch_dtype_complex32, 9)
RG_DTYPE(aoti_torch_dtype_complex64, 10)
RG_DTYPE(aoti_torch_dtype_complex128, 11)
RG_DTYPE(aoti_torch_dtype_bool, 12)
RG_DTYPE(aoti_torch_dtype_bfloat16, 13)
RG_DTYPE(aoti_torch_dtype_uint16, 14)
RG_DTYPE(aoti_torch_dtype_uint32, 15)
RG_DTYPE(aoti_torch_dtype_uint64, 16)
RG_DTYPE(aoti_torch_dtype_float8_e5m2, 17)
RG_DTYPE(aoti_torch_dtype_float8_e4m3fn, 18)
RG_DTYPE(aoti_torch_dtype_float8_e5m2fnuz, 19)
RG_DTYPE(aoti_torch_dtype_float8_e4m3fnuz, 20)
RG_DTYPE(aoti_torch_dtype_float8_e8m0fnu, 21)
RG_DTYPE(aoti_torch_dtype_float4_e2m1fn_x2, 22)
RG_DTYPE(torch_dtype_float8_e8m0fnu, 21)
RG_DTYPE(torch_dtype_float4_e2m1fn_x2, 22)

RG_DTYPE(aoti_torch_device_type_cpu, 0)
RG_DTYPE(aoti_torch_device_type_cuda, 1)
RG_DTYPE(aoti_torch_device_type_meta, 2)
RG_DTYPE(aoti_torch_device_type_xpu, 3)
RG_DTYPE(aoti_torch_device_type_mps, 4)
RG_DTYPE(aoti_torch_device_type_mtia, 5)
RG_DTYPE(aoti_torch_device_type_privateuse1, 6)

RG_DTYPE(aoti_torch_memory_format_contiguous_format, 0)
RG_DTYPE(aoti_torch_memory_format_preserve_format, 1)
RG_DTYPE(aoti_torch_memory_format_channels_last, 2)
RG_DTYPE(aoti_torch_memory_format_channels_last_3d, 3)

RG_DTYPE(aoti_torch_layout_strided, 0)
RG_DTYPE(aoti_torch_layout_sparse_coo, 1)
RG_DTYPE(aoti_torch_layout_sparse_csr, 2)
RG_DTYPE(aoti_torch_layout_sparse_csc, 3)
RG_DTYPE(aoti_torch_layout_sparse_bsr, 4)
RG_DTYPE(aoti_torch_layout_sparse_bsc, 5)
RG_DTYPE(aoti_torch_layout__mkldnn, 6)
RG_DTYPE(aoti_torch_layout_jagged, 7)

#define RG_TAG(name, code) \
    int32_t name(void) { return code; }

RG_TAG(torch_tag_core, 1)
RG_TAG(torch_tag_cudagraph_unsafe, 2)
RG_TAG(torch_tag_data_dependent_output, 3)
RG_TAG(torch_tag_dynamic_output_shape, 4)
RG_TAG(torch_tag_flexible_layout, 5)
RG_TAG(torch_tag_generated, 6)
RG_TAG(torch_tag_inplace_view, 7)
RG_TAG(torch_tag_maybe_aliasing_or_mutating, 8)
RG_TAG(torch_tag_needs_contiguous_strides, 9)
RG_TAG(torch_tag_needs_exact_strides, 10)
RG_TAG(torch_tag_needs_fixed_stride_order, 11)
RG_TAG(torch_tag_nondeterministic_bitwise, 12)
RG_TAG(torch_tag_nondeterministic_seeded, 13)
RG_TAG(torch_tag_out_variant, 14)
RG_TAG(torch_tag_pointwise, 15)
RG_TAG(torch_tag_pt2_compliant_tag, 16)
RG_TAG(torch_tag_reduction, 17)
RG_TAG(torch_tag_view_copy, 18)

AOTITorchError aoti_torch_delete_tensor_object(AtenTensorHandle tensor) {
    decref(as_tensor(tensor));
    return 0;
}

AOTITorchError aoti_torch_new_tensor_handle(AtenTensorHandle orig_handle, AtenTensorHandle *new_handle) {
    Tensor *tensor = as_tensor(orig_handle);
    if (tensor == nullptr || new_handle == nullptr) {
        return 1;
    }
    ++tensor->refcount;
    *new_handle = orig_handle;
    return 0;
}

AOTITorchError aoti_torch_get_data_ptr(AtenTensorHandle tensor, void **ret_data_ptr) {
    *ret_data_ptr = as_tensor(tensor)->storage;
    return 0;
}

AOTITorchError torch_get_mutable_data_ptr(AtenTensorHandle tensor, void **ret_data_ptr) {
    *ret_data_ptr = as_tensor(tensor)->storage;
    return 0;
}

AOTITorchError torch_get_const_data_ptr(AtenTensorHandle tensor, const void **ret_data_ptr) {
    *ret_data_ptr = as_tensor(tensor)->storage;
    return 0;
}

AOTITorchError aoti_torch_get_numel(AtenTensorHandle tensor, int64_t *ret_numel) {
    *ret_numel = numel_of(as_tensor(tensor));
    return 0;
}

AOTITorchError aoti_torch_get_dim(AtenTensorHandle tensor, int64_t *ret_dim) {
    *ret_dim = static_cast<int64_t>(as_tensor(tensor)->sizes.size());
    return 0;
}

AOTITorchError aoti_torch_get_sizes(AtenTensorHandle tensor, int64_t **ret_sizes) {
    *ret_sizes = as_tensor(tensor)->sizes.data();
    return 0;
}

AOTITorchError aoti_torch_get_size(AtenTensorHandle tensor, int64_t d, int64_t *ret_size) {
    *ret_size = as_tensor(tensor)->sizes.at(static_cast<size_t>(d));
    return 0;
}

AOTITorchError aoti_torch_get_strides(AtenTensorHandle tensor, int64_t **ret_strides) {
    *ret_strides = as_tensor(tensor)->strides.data();
    return 0;
}

AOTITorchError aoti_torch_get_stride(AtenTensorHandle tensor, int64_t d, int64_t *ret_stride) {
    *ret_stride = as_tensor(tensor)->strides.at(static_cast<size_t>(d));
    return 0;
}

AOTITorchError aoti_torch_get_dtype(AtenTensorHandle tensor, int32_t *ret_dtype) {
    *ret_dtype = as_tensor(tensor)->dtype;
    return 0;
}

AOTITorchError aoti_torch_get_device_type(AtenTensorHandle tensor, int32_t *ret_device_type) {
    *ret_device_type = as_tensor(tensor)->device_type;
    return 0;
}

AOTITorchError aoti_torch_get_device_index(AtenTensorHandle tensor, int32_t *ret_device_index) {
    *ret_device_index = as_tensor(tensor)->device_index;
    return 0;
}

AOTITorchError aoti_torch_is_contiguous(AtenTensorHandle tensor, bool *ret_is_contiguous) {
    (void)tensor;
    *ret_is_contiguous = true;
    return 0;
}

AOTITorchError torch_is_conj(AtenTensorHandle tensor, bool *ret_is_conj) {
    *ret_is_conj = as_tensor(tensor)->conj;
    return 0;
}

AOTITorchError torch_is_neg(AtenTensorHandle tensor, bool *ret_is_neg) {
    *ret_is_neg = as_tensor(tensor)->neg;
    return 0;
}

AOTITorchError aoti_torch_library_init_impl(const char *ns, const char *k, const char *file,
                                            uint32_t line, TorchLibraryHandle *ret_new_torch_lib) {
    (void)ns;
    (void)k;
    (void)file;
    (void)line;
    *ret_new_torch_lib = reinterpret_cast<TorchLibraryHandle>(new int(1));
    return 0;
}

AOTITorchError aoti_torch_library_init_def(const char *ns, const char *file, uint32_t line,
                                           TorchLibraryHandle *ret_new_torch_lib) {
    (void)file;
    (void)line;
    (void)ns;
    *ret_new_torch_lib = reinterpret_cast<TorchLibraryHandle>(new int(2));
    return 0;
}

AOTITorchError aoti_torch_library_init_fragment(const char *ns, const char *file, uint32_t line,
                                                TorchLibraryHandle *ret_new_torch_lib) {
    (void)ns;
    (void)file;
    (void)line;
    *ret_new_torch_lib = reinterpret_cast<TorchLibraryHandle>(new int(3));
    return 0;
}

AOTITorchError aoti_torch_delete_library_object(TorchLibraryHandle tlh) {
    delete reinterpret_cast<int *>(tlh);
    return 0;
}

AOTITorchError aoti_torch_library_def(TorchLibraryHandle self, const char *schema) {
    (void)self;
    (void)schema;
    return 0;
}

AOTITorchError torch_library_def_with_tags(TorchLibraryHandle self, const char *schema,
                                           const int32_t *tags, int32_t num_tags) {
    (void)self;
    (void)schema;
    (void)tags;
    (void)num_tags;
    return 0;
}

AOTITorchError aoti_torch_library_impl(TorchLibraryHandle self, const char *name,
                                       void (*fn)(StableIValue *, uint64_t, uint64_t)) {
    (void)self;
    impls()[name] = fn;
    return 0;
}

AOTITorchError torch_library_impl_v2(TorchLibraryHandle self, const char *name,
                                     void (*fn)(StableIValue *, uint64_t, uint64_t),
                                     uint64_t extension_build_version,
                                     uint64_t extension_target_version) {
    (void)extension_build_version;
    (void)extension_target_version;
    return aoti_torch_library_impl(self, name, fn);
}

AOTITorchError torch_call_dispatcher_v2(const char *opName, const char *overloadName,
                                        StableIValue *stack, uint64_t extension_build_version,
                                        uint64_t extension_target_version) {
    (void)extension_build_version;
    (void)extension_target_version;
    const std::string op = opName ? opName : "";
    const std::string overload = overloadName ? overloadName : "";
    if (op == "aten::contiguous" && overload.empty()) {
        Tensor *input = as_tensor(unpack_handle(stack[0]));
        Tensor *copy = clone_tensor(input);
        decref(input);
        if (copy == nullptr) {
            return 1;
        }
        stack[0] = pack_handle(reinterpret_cast<AtenTensorHandle>(copy));
        return 0;
    }
    if (op == "aten::empty_like" && overload.empty()) {
        Tensor *input = as_tensor(unpack_handle(stack[0]));
        Tensor *fresh = make_tensor(input->sizes.data(), static_cast<int64_t>(input->sizes.size()),
                                    input->dtype, input->device_type, nullptr);
        decref(input);
        if (fresh == nullptr) {
            return 1;
        }
        stack[0] = pack_handle(reinterpret_cast<AtenTensorHandle>(fresh));
        return 0;
    }
    return 1;
}

AOTITorchError aoti_torch_aten_new_empty(AtenTensorHandle self, const int64_t *size,
                                         int64_t size_len_, int32_t *dtype, int32_t *layout,
                                         int32_t *device, int32_t device_index_,
                                         int32_t *pin_memory, AtenTensorHandle *ret0) {
    (void)layout;
    (void)pin_memory;
    (void)device_index_;
    Tensor *like = as_tensor(self);
    const int32_t out_dtype = dtype != nullptr ? *dtype : like->dtype;
    const int32_t out_device = device != nullptr ? *device : like->device_type;
    Tensor *fresh = make_tensor(size, size_len_, out_dtype, out_device, nullptr);
    if (fresh == nullptr || ret0 == nullptr) {
        return 1;
    }
    *ret0 = reinterpret_cast<AtenTensorHandle>(fresh);
    return 0;
}

AtenTensorHandle rgs_shim_tensor(const void *data, const int64_t *sizes, int64_t rank, int32_t dtype) {
    return reinterpret_cast<AtenTensorHandle>(
        make_tensor(sizes, rank, dtype, aoti_torch_device_type_cpu(), data));
}

int rgs_shim_call(const char *name, AtenTensorHandle *args, int nargs, void *out, size_t out_cap,
                  size_t *out_bytes, int32_t *out_dtype, int64_t *out_numel) {
    auto found = impls().find(name);
    if (found == impls().end()) {
        return 2;
    }
    StableIValue stack[8] = {};
    for (int i = 0; i < nargs; ++i) {
        AtenTensorHandle owned = nullptr;
        if (aoti_torch_new_tensor_handle(args[i], &owned) != 0) {
            return 1;
        }
        stack[i] = pack_handle(owned);
    }
    try {
        found->second(stack, static_cast<uint64_t>(nargs), 1);
    } catch (const std::exception &ex) {
        std::fprintf(stderr, "%s threw %s\n", name, ex.what());
        return 1;
    }
    Tensor *result = as_tensor(unpack_handle(stack[0]));
    if (result == nullptr) {
        return 1;
    }
    if (out_bytes != nullptr) {
        *out_bytes = result->nbytes;
    }
    if (out_dtype != nullptr) {
        *out_dtype = result->dtype;
    }
    if (out_numel != nullptr) {
        *out_numel = numel_of(result);
    }
    if (result->nbytes > out_cap) {
        decref(result);
        return 3;
    }
    if (result->nbytes > 0) {
        std::memcpy(out, result->storage, result->nbytes);
    }
    decref(result);
    return 0;
}

}  // extern "C"
