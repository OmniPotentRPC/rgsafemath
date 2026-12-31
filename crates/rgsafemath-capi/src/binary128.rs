// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! C ABI for the optional IEEE binary128 path.
//!
//! Values are two little-endian `uint64_t` limbs.
//! On aarch64 Linux, `long double` is this encoding.
//! On x86_64, `long double` is the 80-bit extended format.
//! A null options pointer selects the correctly rounded default.

use std::ffi::{CStr, c_char};

use super::buffers::{
    area, elem_span, load, map_slices, separate, status, store, store_optional, view, view_mut,
};
use super::{RGSAFEMATH_ERR_INVALID_ARG, RGSAFEMATH_ERR_RANGE, RGSAFEMATH_ERR_SHAPE};
use rgsafemath_core::binary128::{
    Binary128, Binary128Error, Binary128Opts, add_slice, div_slice, dot, fma_slice, gemm,
    gemm_ozaki2, gemv, mul_slice, norm2, selected_tier, sqrt_slice, sub_slice, sum,
};

fn error_code(error: Binary128Error) -> i32 {
    match error {
        Binary128Error::Shape => RGSAFEMATH_ERR_SHAPE,
    }
}

/// # Safety
/// `ptr` is null, misaligned, or addresses readable options.
unsafe fn opts_from(ptr: *const Binary128Opts) -> Result<Binary128Opts, i32> {
    if ptr.is_null() {
        return Ok(Binary128Opts::correct());
    }
    unsafe { load(ptr) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_add(
    a: *const Binary128,
    b: *const Binary128,
    out: *mut Binary128,
) -> i32 {
    status(|| unsafe { store(out, &[load(a)?.add(load(b)?)]) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_sub(
    a: *const Binary128,
    b: *const Binary128,
    out: *mut Binary128,
) -> i32 {
    status(|| unsafe { store(out, &[load(a)?.sub(load(b)?)]) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_mul(
    a: *const Binary128,
    b: *const Binary128,
    out: *mut Binary128,
) -> i32 {
    status(|| unsafe { store(out, &[load(a)?.mul(load(b)?)]) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_div(
    a: *const Binary128,
    b: *const Binary128,
    out: *mut Binary128,
) -> i32 {
    status(|| unsafe { store(out, &[load(a)?.div(load(b)?)]) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_sqrt(
    a: *const Binary128,
    out: *mut Binary128,
) -> i32 {
    status(|| unsafe { store(out, &[load(a)?.sqrt()]) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_fma(
    a: *const Binary128,
    b: *const Binary128,
    c: *const Binary128,
    out: *mut Binary128,
) -> i32 {
    status(|| unsafe { store(out, &[load(a)?.fma(load(b)?, load(c)?)]) })
}

/// Runs the elementwise `kernel`. The output may be an input or overlap it.
///
/// # Safety
/// Each of the `inputs` addresses `n` readable values, `out` addresses `n` writable ones, and
/// `opts` is null or addresses readable options.
unsafe fn map<const N: usize>(
    inputs: [*const Binary128; N],
    out: *mut Binary128,
    n: usize,
    opts: *const Binary128Opts,
    kernel: impl FnOnce(
        [&[Binary128]; N],
        &mut [Binary128],
        Binary128Opts,
    ) -> Result<(), Binary128Error>,
) -> i32 {
    status(|| {
        let opts = unsafe { opts_from(opts) }?;
        let kernel = |inputs: [&[Binary128]; N], out: &mut [Binary128]| {
            kernel(inputs, out, opts).map_err(error_code)
        };
        unsafe { map_slices(inputs, out, n, kernel) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_add_slice(
    a: *const Binary128,
    b: *const Binary128,
    out: *mut Binary128,
    n: usize,
    opts: *const Binary128Opts,
) -> i32 {
    unsafe {
        map([a, b], out, n, opts, |[a, b], out, opts| {
            add_slice(a, b, out, opts)
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_sub_slice(
    a: *const Binary128,
    b: *const Binary128,
    out: *mut Binary128,
    n: usize,
    opts: *const Binary128Opts,
) -> i32 {
    unsafe {
        map([a, b], out, n, opts, |[a, b], out, opts| {
            sub_slice(a, b, out, opts)
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_mul_slice(
    a: *const Binary128,
    b: *const Binary128,
    out: *mut Binary128,
    n: usize,
    opts: *const Binary128Opts,
) -> i32 {
    unsafe {
        map([a, b], out, n, opts, |[a, b], out, opts| {
            mul_slice(a, b, out, opts)
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_div_slice(
    a: *const Binary128,
    b: *const Binary128,
    out: *mut Binary128,
    n: usize,
    opts: *const Binary128Opts,
) -> i32 {
    unsafe {
        map([a, b], out, n, opts, |[a, b], out, opts| {
            div_slice(a, b, out, opts)
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_sqrt_slice(
    a: *const Binary128,
    out: *mut Binary128,
    n: usize,
    opts: *const Binary128Opts,
) -> i32 {
    unsafe { map([a], out, n, opts, |[a], out, opts| sqrt_slice(a, out, opts)) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_fma_slice(
    a: *const Binary128,
    b: *const Binary128,
    c: *const Binary128,
    out: *mut Binary128,
    n: usize,
    opts: *const Binary128Opts,
) -> i32 {
    unsafe {
        map([a, b, c], out, n, opts, |[a, b, c], out, opts| {
            fma_slice(a, b, c, out, opts)
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_sum(
    values: *const Binary128,
    n: usize,
    opts: *const Binary128Opts,
    out: *mut Binary128,
) -> i32 {
    status(|| {
        let opts = unsafe { opts_from(opts) }?;
        elem_span(out, 1)?;
        let sum = sum(unsafe { view(values, n) }?, opts);
        unsafe { store(out, &[sum]) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_dot(
    x: *const Binary128,
    y: *const Binary128,
    n: usize,
    opts: *const Binary128Opts,
    out: *mut Binary128,
) -> i32 {
    status(|| {
        let opts = unsafe { opts_from(opts) }?;
        elem_span(out, 1)?;
        let dot = unsafe { dot(view(x, n)?, view(y, n)?, opts) };
        unsafe { store(out, &[dot]) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_norm2(
    values: *const Binary128,
    n: usize,
    opts: *const Binary128Opts,
    out: *mut Binary128,
) -> i32 {
    status(|| {
        let opts = unsafe { opts_from(opts) }?;
        elem_span(out, 1)?;
        let norm = norm2(unsafe { view(values, n) }?, opts);
        unsafe { store(out, &[norm]) }
    })
}

/// `y = A * x` for a row-major `m x k` matrix. `y` must not overlap an input.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_gemv(
    a: *const Binary128,
    m: usize,
    k: usize,
    x: *const Binary128,
    y: *mut Binary128,
    opts: *const Binary128Opts,
) -> i32 {
    status(|| {
        let opts = unsafe { opts_from(opts) }?;
        let mk = area(m, k)?;
        separate(&[elem_span(y, m)?], &[elem_span(a, mk)?, elem_span(x, k)?])?;
        let (a, x, y) = unsafe { (view(a, mk)?, view(x, k)?, view_mut(y, m)?) };
        gemv(a, m, k, x, y, opts).map_err(error_code)
    })
}

/// `C = A * B` for row-major `m x k` and `k x n` matrices. `c` must not overlap an input.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_gemm(
    a: *const Binary128,
    b: *const Binary128,
    c: *mut Binary128,
    m: usize,
    n: usize,
    k: usize,
    opts: *const Binary128Opts,
) -> i32 {
    status(|| {
        let opts = unsafe { opts_from(opts) }?;
        let [mk, kn, mn] = [area(m, k)?, area(k, n)?, area(m, n)?];
        separate(
            &[elem_span(c, mn)?],
            &[elem_span(a, mk)?, elem_span(b, kn)?],
        )?;
        let (a, b, c) = unsafe { (view(a, mk)?, view(b, kn)?, view_mut(c, mn)?) };
        gemm(a, b, c, m, n, k, opts).map_err(error_code)
    })
}

/// `C = A * B` via Ozaki Scheme II CRT over 15-bit primes for row-major `m x k` and `k x n`
/// binary128 matrices. `c` must not overlap an input.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_gemm_ozaki2(
    a: *const Binary128,
    b: *const Binary128,
    c: *mut Binary128,
    m: usize,
    n: usize,
    k: usize,
    opts: *const Binary128Opts,
) -> i32 {
    status(|| {
        let opts = unsafe { opts_from(opts) }?;
        let [mk, kn, mn] = [area(m, k)?, area(k, n)?, area(m, n)?];
        separate(
            &[elem_span(c, mn)?],
            &[elem_span(a, mk)?, elem_span(b, kn)?],
        )?;
        let (a, b, c) = unsafe { (view(a, mk)?, view(b, kn)?, view_mut(c, mn)?) };
        gemm_ozaki2(a, b, c, m, n, k, opts).map_err(error_code)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn rgsafemath_binary128_selected_tier(requested: u32) -> u32 {
    selected_tier(requested)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_from_f64(x: f64, out: *mut Binary128) -> i32 {
    status(|| unsafe { store(out, &[Binary128::from_f64(x)]) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_to_f64(x: *const Binary128, out: *mut f64) -> i32 {
    status(|| unsafe { store(out, &[load(x)?.to_f64()]) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_from_f32(x: f32, out: *mut Binary128) -> i32 {
    status(|| unsafe { store(out, &[Binary128::from_f32(x)]) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_to_f32(x: *const Binary128, out: *mut f32) -> i32 {
    status(|| unsafe { store(out, &[load(x)?.to_f32()]) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_from_f16(bits: u16, out: *mut Binary128) -> i32 {
    status(|| unsafe { store(out, &[Binary128::from_f16(bits)]) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_to_f16(x: *const Binary128, out: *mut u16) -> i32 {
    status(|| unsafe { store(out, &[load(x)?.to_f16()]) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_from_bf16(bits: u16, out: *mut Binary128) -> i32 {
    status(|| unsafe { store(out, &[Binary128::from_bf16(bits)]) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_to_bf16(x: *const Binary128, out: *mut u16) -> i32 {
    status(|| unsafe { store(out, &[load(x)?.to_bf16()]) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_from_i64(x: i64, out: *mut Binary128) -> i32 {
    status(|| unsafe { store(out, &[Binary128::from_i64(x)]) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_to_i64(x: *const Binary128, out: *mut i64) -> i32 {
    unsafe { to_integer(x, out, Binary128::to_i64) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_from_u64(x: u64, out: *mut Binary128) -> i32 {
    status(|| unsafe { store(out, &[Binary128::from_u64(x)]) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_to_u64(x: *const Binary128, out: *mut u64) -> i32 {
    unsafe { to_integer(x, out, Binary128::to_u64) }
}

/// Stores the integer that `convert` gives, or reports a value out of its range.
///
/// # Safety
/// `x` is null or readable, and `out` is null or writable.
unsafe fn to_integer<T: Copy>(
    x: *const Binary128,
    out: *mut T,
    convert: fn(Binary128) -> Option<T>,
) -> i32 {
    status(|| {
        let value = unsafe { load(x) }?;
        elem_span(out, 1)?;
        let integer = convert(value).ok_or(RGSAFEMATH_ERR_RANGE)?;
        unsafe { store(out, &[integer]) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_from_i128(
    lo: u64,
    hi: u64,
    out: *mut Binary128,
) -> i32 {
    let bits = (hi as u128) << 64 | lo as u128;
    status(|| unsafe { store(out, &[Binary128::from_i128(bits as i128)]) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_to_i128(
    x: *const Binary128,
    lo: *mut u64,
    hi: *mut u64,
) -> i32 {
    status(|| {
        let value = unsafe { load(x) }?;
        separate(&[elem_span(lo, 1)?, elem_span(hi, 1)?], &[])?;
        let bits = value.to_i128().ok_or(RGSAFEMATH_ERR_RANGE)? as u128;
        unsafe { (*lo, *hi) = (bits as u64, (bits >> 64) as u64) };
        Ok(())
    })
}

/// Reads a decimal or hexadecimal number that ends with a zero byte.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_parse(
    text: *const c_char,
    out: *mut Binary128,
) -> i32 {
    status(|| {
        elem_span(text, 1)?;
        let text = unsafe { CStr::from_ptr(text) };
        let value = text.to_str().ok().and_then(Binary128::parse);
        unsafe { store(out, &[value.ok_or(RGSAFEMATH_ERR_INVALID_ARG)?]) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_format_hex(
    x: *const Binary128,
    buf: *mut c_char,
    buflen: usize,
    out_len: *mut usize,
) -> i32 {
    unsafe { format(x, buf, buflen, out_len, Binary128::to_hex) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgsafemath_binary128_format_decimal(
    x: *const Binary128,
    buf: *mut c_char,
    buflen: usize,
    out_len: *mut usize,
) -> i32 {
    unsafe { format(x, buf, buflen, out_len, Binary128::to_decimal) }
}

/// Stores the text of a value with a zero byte at its end, and its length without that byte.
///
/// # Safety
/// `x` is null or readable, `out_len` is null or writable, and `buf` addresses `buflen` writable
/// bytes. A null `buf` with a `buflen` of zero asks for the length only.
unsafe fn format(
    x: *const Binary128,
    buf: *mut c_char,
    buflen: usize,
    out_len: *mut usize,
    convert: fn(Binary128) -> String,
) -> i32 {
    status(|| {
        let mut text = convert(unsafe { load(x) }?);
        unsafe { store_optional(out_len, &[text.len()]) }?;
        if buf.is_null() {
            return if buflen == 0 {
                Ok(())
            } else {
                Err(RGSAFEMATH_ERR_INVALID_ARG)
            };
        }
        text.push('\0');
        if buflen < text.len() {
            return Err(RGSAFEMATH_ERR_SHAPE);
        }
        unsafe { store(buf.cast(), text.as_bytes()) }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::{array, ptr};

    type Pointer = *const Binary128;
    type Opts = *const Binary128Opts;

    const N: usize = 40;

    fn values(step: i64) -> [Binary128; N + 1] {
        array::from_fn(|i| Binary128::from_i64(step * i as i64 + 3))
    }

    /// Runs `call` with the output over its first input, and one value behind it.
    fn check_in_place(call: impl Fn(Pointer, *mut Binary128) -> i32) {
        let input = values(7);
        for shift in [0, 1] {
            let mut want = input;
            assert_eq!(call(input.as_ptr(), want[shift..].as_mut_ptr()), 0);
            let mut buf = input;
            let p = buf.as_mut_ptr();
            assert_eq!(call(p, unsafe { p.add(shift) }), 0);
            assert_eq!(buf, want);
        }
    }

    #[test]
    fn slices_over_an_input_match_separate_buffers() {
        type Pair = unsafe extern "C" fn(Pointer, Pointer, *mut Binary128, usize, Opts) -> i32;
        let (b, c) = (values(5), values(11));
        let (b, c, opts) = (b.as_ptr(), c.as_ptr(), ptr::null());
        let pairs: [Pair; 4] = [
            rgsafemath_binary128_add_slice,
            rgsafemath_binary128_sub_slice,
            rgsafemath_binary128_mul_slice,
            rgsafemath_binary128_div_slice,
        ];
        for pair in pairs {
            check_in_place(|a, out| unsafe { pair(a, b, out, N, opts) });
            check_in_place(|a, out| unsafe { pair(b, a, out, N, opts) });
            check_in_place(|a, out| unsafe { pair(a, a, out, N, opts) });
        }
        check_in_place(|a, out| unsafe { rgsafemath_binary128_sqrt_slice(a, out, N, opts) });
        check_in_place(|a, out| unsafe { rgsafemath_binary128_fma_slice(a, b, c, out, N, opts) });
        check_in_place(|a, out| unsafe { rgsafemath_binary128_fma_slice(b, c, a, out, N, opts) });
    }

    #[test]
    fn a_size_that_no_buffer_has_is_refused() {
        let one = Binary128::ONE;
        let x: Pointer = &one;
        let n = isize::MAX as usize / size_of::<Binary128>() + 1;
        let opts = ptr::null();
        let mut slot = Binary128::TWO;
        let out: *mut Binary128 = &mut slot;
        let codes = unsafe {
            [
                rgsafemath_binary128_sum(x, n, opts, out),
                rgsafemath_binary128_norm2(x, n, opts, out),
                rgsafemath_binary128_dot(x, x, n, opts, out),
                rgsafemath_binary128_add_slice(x, x, out, n, opts),
                rgsafemath_binary128_sqrt_slice(x, out, n, opts),
                rgsafemath_binary128_fma_slice(x, x, x, out, n, opts),
                rgsafemath_binary128_gemv(x, 1, n, x, out, opts),
                rgsafemath_binary128_gemm(x, x, out, 1, 1, n, opts),
            ]
        };
        assert_eq!(codes, [RGSAFEMATH_ERR_SHAPE; 8]);
        assert_eq!(slot, Binary128::TWO);
    }

    #[test]
    fn products_refuse_an_output_over_an_input() {
        let mut buf = values(1);
        let before = buf;
        let p = buf.as_mut_ptr();
        let opts = ptr::null();
        for [a, b, out] in [[0, 8, 3], [0, 8, 11], [8, 0, 3]] {
            let (a, b, out) = unsafe { (p.add(a), p.add(b), p.add(out)) };
            let codes = unsafe {
                [
                    rgsafemath_binary128_gemv(a, 2, 4, b, out, opts),
                    rgsafemath_binary128_gemm(a, b, out, 2, 2, 4, opts),
                ]
            };
            assert_eq!(codes, [RGSAFEMATH_ERR_INVALID_ARG; 2]);
        }
        assert_eq!(buf, before);
    }

    #[test]
    fn a_misaligned_pointer_is_refused() {
        let mut raw = [0_u64; 4];
        let odd = raw.as_mut_ptr().cast::<u8>().wrapping_add(1);
        let one = Binary128::ONE;
        let (mut out, mut slot) = (Binary128::ZERO, 0_u64);
        let codes = unsafe {
            [
                rgsafemath_binary128_to_f64(&one, odd.cast()),
                rgsafemath_binary128_to_f32(&one, odd.cast()),
                rgsafemath_binary128_to_f16(&one, odd.cast()),
                rgsafemath_binary128_to_bf16(&one, odd.cast()),
                rgsafemath_binary128_to_i64(&one, odd.cast()),
                rgsafemath_binary128_to_u64(&one, odd.cast()),
                rgsafemath_binary128_to_i128(&one, odd.cast(), &mut slot),
                rgsafemath_binary128_to_i128(&one, &mut slot, odd.cast()),
                rgsafemath_binary128_from_f64(1.0, odd.cast()),
                rgsafemath_binary128_sqrt(odd.cast(), odd.cast()),
                rgsafemath_binary128_sum(&one, 1, odd.cast(), &mut out),
                rgsafemath_binary128_format_hex(&one, ptr::null_mut(), 0, odd.cast()),
            ]
        };
        assert_eq!(codes, [RGSAFEMATH_ERR_INVALID_ARG; 12]);
        assert_eq!((raw, slot), ([0; 4], 0));
    }

    #[test]
    fn the_two_halves_of_an_integer_need_two_places() {
        let mut slot = 7_u64;
        let place: *mut u64 = &mut slot;
        let code = unsafe { rgsafemath_binary128_to_i128(&Binary128::ONE, place, place) };
        assert_eq!((code, slot), (RGSAFEMATH_ERR_INVALID_ARG, 7));
    }
}
