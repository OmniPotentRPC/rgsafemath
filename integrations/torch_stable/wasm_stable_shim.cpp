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

// Every tensor here is dense and row major, and its data starts at its storage.
// A ZeroTensor has no storage, as in PyTorch.
struct Tensor {
    int refcount;
    int32_t dtype;
    int32_t device_type;
    int32_t device_index;
    bool conj;
    bool neg;
    bool zero;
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
    tensor->zero = false;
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

Tensor *zero_tensor(const std::vector<int64_t> &sizes, int32_t dtype, int32_t device_type) {
    auto *tensor = new Tensor();
    tensor->refcount = 1;
    tensor->dtype = dtype;
    tensor->device_type = device_type;
    tensor->zero = true;
    tensor->sizes = sizes;
    fill_strides(tensor);
    tensor->nbytes = static_cast<size_t>(numel_of(tensor)) * element_bytes(dtype);
    return tensor;
}

// A SymInt word at or above this bound is the integer itself. The shim has no
// symbolic integers, so it reports an error for any word below.
constexpr int64_t k_inline_symint_min = -(INT64_C(1) << 62);

int symint_status(int64_t word) { return word >= k_inline_symint_min ? 0 : 1; }

using List = std::vector<StableIValue>;

List *as_list(StableListHandle handle) { return reinterpret_cast<List *>(handle); }

template <typename T>
T unpack(StableIValue value) {
    T out{};
    std::memcpy(&out, &value, sizeof(out));
    return out;
}

std::vector<int64_t> take_ints(StableIValue value) {
    List *list = as_list(unpack<StableListHandle>(value));
    std::vector<int64_t> ints;
    ints.reserve(list->size());
    for (StableIValue item : *list) {
        ints.push_back(unpack<int64_t>(item));
    }
    delete list;
    return ints;
}

// Reads an optional argument and frees its box. Returns false for ``None``.
bool take_optional(StableIValue value, StableIValue *out) {
    auto *box = unpack<StableIValue *>(value);
    if (box == nullptr) {
        return false;
    }
    *out = *box;
    delete box;
    return true;
}

// ``aten::permute``. libtorch returns a view with new strides. This copies the
// elements into the new order, and the kernels only read the result.
Tensor *permuted(const Tensor *src, const std::vector<int64_t> &dims) {
    const size_t rank = src->sizes.size();
    if (dims.size() != rank) {
        return nullptr;
    }
    std::vector<bool> seen(rank, false);
    std::vector<int64_t> sizes(rank);
    std::vector<int64_t> steps(rank);
    for (size_t i = 0; i < rank; ++i) {
        const auto dim = static_cast<size_t>(dims[i]);
        if (dims[i] < 0 || dim >= rank || seen[dim]) {
            return nullptr;
        }
        seen[dim] = true;
        sizes[i] = src->sizes[dim];
        steps[i] = src->strides[dim];
    }
    if (src->zero) {
        return zero_tensor(sizes, src->dtype, src->device_type);
    }
    Tensor *out = make_tensor(sizes.data(), static_cast<int64_t>(rank), src->dtype,
                              src->device_type, nullptr);
    if (out == nullptr) {
        return nullptr;
    }
    out->conj = src->conj;
    out->neg = src->neg;
    const size_t width = element_bytes(src->dtype);
    const int64_t count = numel_of(out);
    for (int64_t flat = 0; flat < count; ++flat) {
        int64_t rest = flat;
        int64_t from = 0;
        for (size_t i = rank; i-- > 0;) {
            from += rest % sizes[i] * steps[i];
            rest /= sizes[i];
        }
        std::memcpy(static_cast<char *>(out->storage) + static_cast<size_t>(flat) * width,
                    static_cast<const char *>(src->storage) + static_cast<size_t>(from) * width,
                    width);
    }
    return out;
}

Tensor *reshaped(const Tensor *src, const std::vector<int64_t> &sizes) {
    int64_t count = 1;
    for (int64_t size : sizes) {
        if (size < 0) {
            return nullptr;
        }
        count *= size;
    }
    if (src->zero || count != numel_of(src)) {
        return nullptr;
    }
    Tensor *out = clone_tensor(src);
    if (out != nullptr) {
        out->sizes = sizes;
        fill_strides(out);
    }
    return out;
}

// A float64 copy of a float32 or float64 tensor.
Tensor *as_double(const Tensor *src) {
    if (src->zero || src->conj || src->neg) {
        return nullptr;
    }
    if (src->dtype == aoti_torch_dtype_float64()) {
        return clone_tensor(src);
    }
    if (src->dtype != aoti_torch_dtype_float32()) {
        return nullptr;
    }
    Tensor *out = make_tensor(src->sizes.data(), static_cast<int64_t>(src->sizes.size()),
                              aoti_torch_dtype_float64(), src->device_type, nullptr);
    if (out != nullptr) {
        const auto *from = static_cast<const float *>(src->storage);
        auto *to = static_cast<double *>(out->storage);
        for (int64_t i = 0; i < numel_of(src); ++i) {
            to[i] = from[i];
        }
    }
    return out;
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

AOTITorchError aoti_torch_get_storage_offset(AtenTensorHandle tensor, int64_t *ret_storage_offset) {
    (void)tensor;
    *ret_storage_offset = 0;
    return 0;
}

size_t aoti_torch_dtype_element_size(int32_t dtype) { return element_bytes(dtype); }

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

AOTITorchError torch_symint_from_int(int64_t value, int64_t *ret_word) {
    *ret_word = value;
    return symint_status(value);
}

AOTITorchError torch_incref_symint(int64_t word) { return symint_status(word); }

AOTITorchError torch_decref_symint(int64_t word) { return symint_status(word); }

AOTITorchError torch_new_stable_ivalue(StableIValue **ret_value) {
    *ret_value = new StableIValue(0);
    return 0;
}

AOTITorchError torch_new_list_reserve_size(size_t size, StableListHandle *ret) {
    auto *list = new List();
    list->reserve(size);
    *ret = reinterpret_cast<StableListHandle>(list);
    return 0;
}

AOTITorchError torch_list_push_back(StableListHandle list_handle, StableIValue element) {
    as_list(list_handle)->push_back(element);
    return 0;
}

AOTITorchError torch_delete_list(StableListHandle list_handle) {
    delete as_list(list_handle);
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
        Tensor *copy = input->zero ? nullptr : clone_tensor(input);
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
    if (op == "aten::_is_zerotensor" && overload.empty()) {
        Tensor *input = as_tensor(unpack_handle(stack[0]));
        stack[0] = input->zero ? 1 : 0;
        decref(input);
        return 0;
    }
    if ((op == "aten::permute" || op == "aten::reshape") && overload.empty()) {
        Tensor *input = as_tensor(unpack_handle(stack[0]));
        const std::vector<int64_t> ints = take_ints(stack[1]);
        Tensor *out = op == "aten::permute" ? permuted(input, ints) : reshaped(input, ints);
        decref(input);
        if (out == nullptr) {
            return 1;
        }
        stack[0] = pack_handle(reinterpret_cast<AtenTensorHandle>(out));
        return 0;
    }
    if (op == "aten::to" && overload == "dtype_layout") {
        // Only a contiguous float64 copy on the same device.
        Tensor *input = as_tensor(unpack_handle(stack[0]));
        StableIValue dtype = 0;
        StableIValue format = 0;
        StableIValue other = 0;
        const bool has_dtype = take_optional(stack[1], &dtype);
        const bool has_layout = take_optional(stack[2], &other);
        const bool has_device = take_optional(stack[3], &other);
        const bool has_pin_memory = take_optional(stack[4], &other);
        const bool copies = unpack<bool>(stack[6]);
        const bool has_format = take_optional(stack[7], &format);
        const bool known = has_dtype && unpack<int32_t>(dtype) == aoti_torch_dtype_float64() &&
                           !has_layout && !has_device && !has_pin_memory && copies && has_format &&
                           unpack<int32_t>(format) == aoti_torch_memory_format_contiguous_format();
        Tensor *out = known ? as_double(input) : nullptr;
        decref(input);
        if (out == nullptr) {
            return 1;
        }
        stack[0] = pack_handle(reinterpret_cast<AtenTensorHandle>(out));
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

AOTITorchError aoti_torch_aten_new_zeros(AtenTensorHandle self, const int64_t *size,
                                         int64_t size_len_, int32_t *dtype, int32_t *layout,
                                         int32_t *device, int32_t device_index_,
                                         int32_t *pin_memory, AtenTensorHandle *ret0) {
    // make_tensor clears the storage when it has no source.
    return aoti_torch_aten_new_empty(self, size, size_len_, dtype, layout, device, device_index_,
                                     pin_memory, ret0);
}

AtenTensorHandle rgs_shim_tensor(const void *data, const int64_t *sizes, int64_t rank, int32_t dtype) {
    return reinterpret_cast<AtenTensorHandle>(
        make_tensor(sizes, rank, dtype, aoti_torch_device_type_cpu(), data));
}

AtenTensorHandle rgs_shim_zero_tensor(const int64_t *sizes, int64_t rank, int32_t dtype) {
    return reinterpret_cast<AtenTensorHandle>(zero_tensor(
        std::vector<int64_t>(sizes, sizes + rank), dtype, aoti_torch_device_type_cpu()));
}

// The tensors come first on the stack, then the ``int`` and ``bool`` arguments.
int rgs_shim_call(const char *name, AtenTensorHandle *args, int nargs, const int64_t *ints,
                  int nints, void *out, size_t out_cap, size_t *out_bytes, int32_t *out_dtype,
                  int64_t *out_numel) {
    auto found = impls().find(name);
    if (found == impls().end()) {
        return 2;
    }
    StableIValue stack[8] = {};
    if (nargs + nints > 8) {
        return 1;
    }
    for (int i = 0; i < nargs; ++i) {
        AtenTensorHandle owned = nullptr;
        if (aoti_torch_new_tensor_handle(args[i], &owned) != 0) {
            return 1;
        }
        stack[i] = pack_handle(owned);
    }
    for (int i = 0; i < nints; ++i) {
        std::memcpy(&stack[nargs + i], &ints[i], sizeof(ints[i]));
    }
    try {
        found->second(stack, static_cast<uint64_t>(nargs + nints), 1);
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
