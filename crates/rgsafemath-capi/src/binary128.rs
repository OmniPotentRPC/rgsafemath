// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! C ABI for the optional IEEE binary128 path.
//!
//! Values are two little-endian `uint64_t` limbs.
//! On aarch64 Linux, `long double` is this encoding.
//! On x86_64, `long double` is the 80-bit extended format.
//! A null options pointer selects the correctly rounded default.

use std::ffi::{CStr, c_char};
use std::slice;

use rgsafemath_core::binary128::{
    Binary128, Binary128Error, Binary128Opts, add_slice, div_slice, dot, fma_slice, gemm, gemv,
    mul_slice, norm2, selected_tier, sqrt_slice, sub_slice, sum,
};
const OK: i32 = 0;
const INVALID: i32 = 1;
const SHAPE: i32 = 2;
const RANGE: i32 = 3;

fn status(result: Result<(), Binary128Error>) -> i32 {
    match result {
        Ok(()) => OK,
        Err(Binary128Error::Shape) => SHAPE,
    }
}

fn opts_from(ptr: *const Binary128Opts) -> Result<Binary128Opts, i32> {
    if ptr.is_null() {
        return Ok(Binary128Opts::correct());
    }
    if !aligned(ptr) {
        return Err(INVALID);
    }
    Ok(unsafe { *ptr })
}

fn aligned<T>(ptr: *const T) -> bool {
    !ptr.is_null() && (ptr as usize).is_multiple_of(align_of::<T>())
}

fn view<'a>(ptr: *const Binary128, n: usize) -> Result<&'a [Binary128], i32> {
    if n == 0 {
        return Ok(&[]);
    }
    if !aligned(ptr) || n.checked_mul(size_of::<Binary128>()).is_none() {
        return Err(INVALID);
    }
    Ok(unsafe { slice::from_raw_parts(ptr, n) })
}

fn view_mut<'a>(ptr: *mut Binary128, n: usize) -> Result<&'a mut [Binary128], i32> {
    if n == 0 {
        return Ok(&mut []);
    }
    if ptr.is_null()
        || !aligned(ptr.cast_const())
        || n.checked_mul(size_of::<Binary128>()).is_none()
    {
        return Err(INVALID);
    }
    Ok(unsafe { slice::from_raw_parts_mut(ptr, n) })
}

fn load(ptr: *const Binary128) -> Result<Binary128, i32> {
    if !aligned(ptr) {
        Err(INVALID)
    } else {
        Ok(unsafe { *ptr })
    }
}

fn store(ptr: *mut Binary128, value: Binary128) -> i32 {
    if ptr.is_null() || !aligned(ptr.cast_const()) {
        return INVALID;
    }
    unsafe { *ptr = value };
    OK
}

fn scalar2(
    a: *const Binary128,
    b: *const Binary128,
    out: *mut Binary128,
    op: fn(Binary128, Binary128) -> Binary128,
) -> i32 {
    match (load(a), load(b)) {
        (Ok(x), Ok(y)) => store(out, op(x, y)),
        _ => INVALID,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_add(
    a: *const Binary128,
    b: *const Binary128,
    out: *mut Binary128,
) -> i32 {
    scalar2(a, b, out, Binary128::add)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_sub(
    a: *const Binary128,
    b: *const Binary128,
    out: *mut Binary128,
) -> i32 {
    scalar2(a, b, out, Binary128::sub)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_mul(
    a: *const Binary128,
    b: *const Binary128,
    out: *mut Binary128,
) -> i32 {
    scalar2(a, b, out, Binary128::mul)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_div(
    a: *const Binary128,
    b: *const Binary128,
    out: *mut Binary128,
) -> i32 {
    scalar2(a, b, out, Binary128::div)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_sqrt(
    a: *const Binary128,
    out: *mut Binary128,
) -> i32 {
    match load(a) {
        Ok(x) => store(out, x.sqrt()),
        Err(code) => code,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_fma(
    a: *const Binary128,
    b: *const Binary128,
    c: *const Binary128,
    out: *mut Binary128,
) -> i32 {
    match (load(a), load(b), load(c)) {
        (Ok(x), Ok(y), Ok(z)) => store(out, x.fma(y, z)),
        _ => INVALID,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_add_slice(
    a: *const Binary128,
    b: *const Binary128,
    out: *mut Binary128,
    n: usize,
    opts: *const Binary128Opts,
) -> i32 {
    map2(a, b, out, n, opts, add_slice)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_sub_slice(
    a: *const Binary128,
    b: *const Binary128,
    out: *mut Binary128,
    n: usize,
    opts: *const Binary128Opts,
) -> i32 {
    map2(a, b, out, n, opts, sub_slice)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_mul_slice(
    a: *const Binary128,
    b: *const Binary128,
    out: *mut Binary128,
    n: usize,
    opts: *const Binary128Opts,
) -> i32 {
    map2(a, b, out, n, opts, mul_slice)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_div_slice(
    a: *const Binary128,
    b: *const Binary128,
    out: *mut Binary128,
    n: usize,
    opts: *const Binary128Opts,
) -> i32 {
    map2(a, b, out, n, opts, div_slice)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_sqrt_slice(
    a: *const Binary128,
    out: *mut Binary128,
    n: usize,
    opts: *const Binary128Opts,
) -> i32 {
    let Ok(opts) = opts_from(opts) else {
        return INVALID;
    };
    let Ok(xs) = view(a, n) else { return INVALID };
    let Ok(ys) = view_mut(out, n) else {
        return INVALID;
    };
    status(sqrt_slice(xs, ys, opts))
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn rgsafemath_binary128_fma_slice(
    a: *const Binary128,
    b: *const Binary128,
    c: *const Binary128,
    out: *mut Binary128,
    n: usize,
    opts: *const Binary128Opts,
) -> i32 {
    let Ok(opts) = opts_from(opts) else {
        return INVALID;
    };
    let Ok(xs) = view(a, n) else { return INVALID };
    let Ok(ys) = view(b, n) else { return INVALID };
    let Ok(zs) = view(c, n) else { return INVALID };
    let Ok(dst) = view_mut(out, n) else {
        return INVALID;
    };
    status(fma_slice(xs, ys, zs, dst, opts))
}

type PairOp =
    fn(&[Binary128], &[Binary128], &mut [Binary128], Binary128Opts) -> Result<(), Binary128Error>;

fn map2(
    a: *const Binary128,
    b: *const Binary128,
    out: *mut Binary128,
    n: usize,
    opts: *const Binary128Opts,
    op: PairOp,
) -> i32 {
    let Ok(opts) = opts_from(opts) else {
        return INVALID;
    };
    let Ok(xs) = view(a, n) else { return INVALID };
    let Ok(ys) = view(b, n) else { return INVALID };
    let Ok(dst) = view_mut(out, n) else {
        return INVALID;
    };
    status(op(xs, ys, dst, opts))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_sum(
    values: *const Binary128,
    n: usize,
    opts: *const Binary128Opts,
    out: *mut Binary128,
) -> i32 {
    let Ok(opts) = opts_from(opts) else {
        return INVALID;
    };
    let Ok(xs) = view(values, n) else {
        return INVALID;
    };
    store(out, sum(xs, opts))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_dot(
    x: *const Binary128,
    y: *const Binary128,
    n: usize,
    opts: *const Binary128Opts,
    out: *mut Binary128,
) -> i32 {
    let Ok(opts) = opts_from(opts) else {
        return INVALID;
    };
    let Ok(xs) = view(x, n) else { return INVALID };
    let Ok(ys) = view(y, n) else { return INVALID };
    store(out, dot(xs, ys, opts))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_norm2(
    values: *const Binary128,
    n: usize,
    opts: *const Binary128Opts,
    out: *mut Binary128,
) -> i32 {
    let Ok(opts) = opts_from(opts) else {
        return INVALID;
    };
    let Ok(xs) = view(values, n) else {
        return INVALID;
    };
    store(out, norm2(xs, opts))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_gemv(
    a: *const Binary128,
    m: usize,
    k: usize,
    x: *const Binary128,
    y: *mut Binary128,
    opts: *const Binary128Opts,
) -> i32 {
    let Ok(opts) = opts_from(opts) else {
        return INVALID;
    };
    let mk = match m.checked_mul(k) {
        Some(v) => v,
        None => return SHAPE,
    };
    let Ok(rows) = view(a, mk) else {
        return INVALID;
    };
    let Ok(xs) = view(x, k) else { return INVALID };
    let Ok(ys) = view_mut(y, m) else {
        return INVALID;
    };
    status(gemv(rows, m, k, xs, ys, opts))
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn rgsafemath_binary128_gemm(
    a: *const Binary128,
    b: *const Binary128,
    c: *mut Binary128,
    m: usize,
    n: usize,
    k: usize,
    opts: *const Binary128Opts,
) -> i32 {
    let Ok(opts) = opts_from(opts) else {
        return INVALID;
    };
    let mk = match m.checked_mul(k) {
        Some(v) => v,
        None => return SHAPE,
    };
    let kn = match k.checked_mul(n) {
        Some(v) => v,
        None => return SHAPE,
    };
    let mn = match m.checked_mul(n) {
        Some(v) => v,
        None => return SHAPE,
    };
    let Ok(aa) = view(a, mk) else { return INVALID };
    let Ok(bb) = view(b, kn) else { return INVALID };
    let Ok(cc) = view_mut(c, mn) else {
        return INVALID;
    };
    status(gemm(aa, bb, cc, m, n, k, opts))
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_binary128_selected_tier(requested: u32) -> u32 {
    selected_tier(requested)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_from_f64(x: f64, out: *mut Binary128) -> i32 {
    store(out, Binary128::from_f64(x))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_to_f64(x: *const Binary128, out: *mut f64) -> i32 {
    let Ok(value) = load(x) else { return INVALID };
    if out.is_null() {
        return INVALID;
    }
    unsafe { *out = value.to_f64() };
    OK
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_from_f32(x: f32, out: *mut Binary128) -> i32 {
    store(out, Binary128::from_f32(x))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_to_f32(x: *const Binary128, out: *mut f32) -> i32 {
    let Ok(value) = load(x) else { return INVALID };
    if out.is_null() {
        return INVALID;
    }
    unsafe { *out = value.to_f32() };
    OK
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_from_f16(bits: u16, out: *mut Binary128) -> i32 {
    store(out, Binary128::from_f16(bits))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_to_f16(x: *const Binary128, out: *mut u16) -> i32 {
    let Ok(value) = load(x) else { return INVALID };
    if out.is_null() {
        return INVALID;
    }
    unsafe { *out = value.to_f16() };
    OK
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_from_bf16(bits: u16, out: *mut Binary128) -> i32 {
    store(out, Binary128::from_bf16(bits))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_to_bf16(x: *const Binary128, out: *mut u16) -> i32 {
    let Ok(value) = load(x) else { return INVALID };
    if out.is_null() {
        return INVALID;
    }
    unsafe { *out = value.to_bf16() };
    OK
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_from_i64(x: i64, out: *mut Binary128) -> i32 {
    store(out, Binary128::from_i64(x))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_to_i64(x: *const Binary128, out: *mut i64) -> i32 {
    let Ok(value) = load(x) else { return INVALID };
    if out.is_null() {
        return INVALID;
    }
    match value.to_i64() {
        Some(v) => {
            unsafe { *out = v };
            OK
        }
        None => RANGE,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_from_u64(x: u64, out: *mut Binary128) -> i32 {
    store(out, Binary128::from_u64(x))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_to_u64(x: *const Binary128, out: *mut u64) -> i32 {
    let Ok(value) = load(x) else { return INVALID };
    if out.is_null() {
        return INVALID;
    }
    match value.to_u64() {
        Some(v) => {
            unsafe { *out = v };
            OK
        }
        None => RANGE,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_from_i128(
    lo: u64,
    hi: u64,
    out: *mut Binary128,
) -> i32 {
    let bits = (hi as u128) << 64 | lo as u128;
    store(out, Binary128::from_i128(bits as i128))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_to_i128(
    x: *const Binary128,
    lo: *mut u64,
    hi: *mut u64,
) -> i32 {
    let Ok(value) = load(x) else { return INVALID };
    if lo.is_null() || hi.is_null() {
        return INVALID;
    }
    match value.to_i128() {
        Some(v) => {
            let bits = v as u128;
            unsafe {
                *lo = bits as u64;
                *hi = (bits >> 64) as u64;
            }
            OK
        }
        None => RANGE,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_parse(
    text: *const c_char,
    out: *mut Binary128,
) -> i32 {
    if text.is_null() {
        return INVALID;
    }
    let text = unsafe { CStr::from_ptr(text) };
    let Ok(text) = text.to_str() else {
        return INVALID;
    };
    match Binary128::parse(text) {
        Some(value) => store(out, value),
        None => INVALID,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_format_hex(
    x: *const Binary128,
    buf: *mut c_char,
    buflen: usize,
    out_len: *mut usize,
) -> i32 {
    let Ok(value) = load(x) else { return INVALID };
    write_text(&value.to_hex(), buf, buflen, out_len)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_format_decimal(
    x: *const Binary128,
    buf: *mut c_char,
    buflen: usize,
    out_len: *mut usize,
) -> i32 {
    let Ok(value) = load(x) else { return INVALID };
    write_text(&value.to_decimal(), buf, buflen, out_len)
}

fn write_text(text: &str, buf: *mut c_char, buflen: usize, out_len: *mut usize) -> i32 {
    if !out_len.is_null() {
        unsafe { *out_len = text.len() };
    }
    if buf.is_null() {
        return if buflen == 0 { OK } else { INVALID };
    }
    if buflen < text.len() + 1 {
        return SHAPE;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(text.as_ptr(), buf.cast(), text.len());
        *buf.add(text.len()) = 0;
    }
    OK
}
