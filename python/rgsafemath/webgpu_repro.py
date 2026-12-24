"""WebGPU kernels for the reproducible sum and the in-range exact dot.

The computation is ``webgpu_repro.wgsl``. On emscripten, ``repro_sum`` and
``repro_dot`` submit that shader through ``navigator.gpu``. Other platforms
use the wgpu device. A missing device raises ``WebGPUUnavailable``.
``sum2``, ``dot2``, ``erfcx``, and ``erfcx_deriv`` have no binary64 shader
and raise ``WebGPUUnsupported``. Neither path calls a host rgsafemath kernel.
"""

from __future__ import annotations

import os
import sys

import numpy as np

SHADER = r"""
const LIMBS: i32 = 67;
const MIN_EXP: i32 = -1074;

struct I64 {
    lo: u32,
    hi: u32,
}

struct Partial {
    bins: array<I64, 67>,
    flags: u32,
    pad: u32,
}

fn z64() -> I64 { return I64(0u, 0u); }

fn neg_u32(v: u32) -> I64 {
    if (v == 0u) { return z64(); }
    return I64(0u - v, 0xffffffffu);
}

fn add64(a: I64, b: I64) -> I64 {
    let lo = a.lo + b.lo;
    let carry = select(0u, 1u, lo < a.lo);
    return I64(lo, a.hi + b.hi + carry);
}

fn is_neg(a: I64) -> bool { return (a.hi & 0x80000000u) != 0u; }

fn shr32(a: I64) -> I64 {
    let sign = select(0u, 0xffffffffu, is_neg(a));
    return I64(a.hi, sign);
}

fn low_pos(a: I64) -> I64 { return I64(a.lo, 0u); }

fn add_mag(bins: ptr<function, array<I64, 67>>, limb: i32, mag: u32, neg: bool) {
    if (mag == 0u) { return; }
    var term = I64(mag, 0u);
    if (neg) { term = neg_u32(mag); }
    (*bins)[limb] = add64((*bins)[limb], term);
}

fn normalize(bins: ptr<function, array<I64, 67>>) {
    var carry = z64();
    for (var i = 0; i < LIMBS - 1; i = i + 1) {
        let v = add64((*bins)[i], carry);
        carry = shr32(v);
        (*bins)[i] = low_pos(v);
    }
    (*bins)[LIMBS - 1] = add64((*bins)[LIMBS - 1], carry);
}

fn mul32(a: u32, b: u32) -> vec2<u32> {
    let a0 = a & 0xffffu;
    let a1 = a >> 16u;
    let b0 = b & 0xffffu;
    let b1 = b >> 16u;
    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let p11 = a1 * b1;
    let mid = (p00 >> 16u) + (p01 & 0xffffu) + (p10 & 0xffffu);
    let lo = (p00 & 0xffffu) | ((mid & 0xffffu) << 16u);
    let hi = p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u);
    return vec2<u32>(lo, hi);
}

fn add_u32_at(words: ptr<function, array<u32, 6>>, index: i32, value: u32) {
    if (value == 0u || index < 0 || index >= 6) { return; }
    var carry = value;
    var i = index;
    loop {
        if (carry == 0u || i >= 6) { break; }
        let sum = (*words)[i] + carry;
        let c = select(0u, 1u, sum < (*words)[i]);
        (*words)[i] = sum;
        carry = c;
        i = i + 1;
    }
}

fn mant_of(bits: vec2<u32>) -> vec3<u32> {
    // returns (mant_lo, mant_hi, bit_pos). bit_pos is the absolute ReproAcc index of the LSB.
    let exp_bits = (bits.y >> 20u) & 0x7ffu;
    let frac_lo = bits.x;
    let frac_hi = bits.y & 0x000fffffu;
    if (exp_bits == 0u) {
        return vec3<u32>(frac_lo, frac_hi, 0u);
    }
    return vec3<u32>(frac_lo, frac_hi | 0x00100000u, exp_bits - 1u);
}

fn add_product(bins: ptr<function, array<I64, 67>>, flags: ptr<function, u32>, a: vec2<u32>, b: vec2<u32>) {
    let a_exp = (a.y >> 20u) & 0x7ffu;
    let b_exp = (b.y >> 20u) & 0x7ffu;
    let a_frac = (a.x != 0u) || ((a.y & 0x000fffffu) != 0u);
    let b_frac = (b.x != 0u) || ((b.y & 0x000fffffu) != 0u);
    let a_neg = (a.y >> 31u) != 0u;
    let b_neg = (b.y >> 31u) != 0u;
    let neg = a_neg != b_neg;
    if ((a_exp == 0x7ffu && a_frac) || (b_exp == 0x7ffu && b_frac)) {
        *flags = *flags | 1u;
        return;
    }
    let a_inf = a_exp == 0x7ffu;
    let b_inf = b_exp == 0x7ffu;
    let a_zero = a_exp == 0u && !a_frac;
    let b_zero = b_exp == 0u && !b_frac;
    if ((a_inf && b_zero) || (b_inf && a_zero)) {
        *flags = *flags | 1u;
        return;
    }
    if (a_inf || b_inf) {
        *flags = *flags | select(2u, 4u, neg);
        return;
    }
    if (a_zero || b_zero) {
        *flags = *flags | select(8u, 16u, neg);
        return;
    }
    let ma = mant_of(a);
    let mb = mant_of(b);
    // Absolute bit of the product LSB. Negative means it falls below 2^-1074.
    let bit_sum = i32(ma.z) + i32(mb.z) - 1074;
    let p0 = mul32(ma.x, mb.x);
    let p1 = mul32(ma.x, mb.y);
    let p2 = mul32(ma.y, mb.x);
    let p3 = mul32(ma.y, mb.y);
    var words: array<u32, 6>;
    for (var i = 0; i < 6; i = i + 1) { words[i] = 0u; }
    add_u32_at(&words, 0, p0.x);
    add_u32_at(&words, 1, p0.y);
    add_u32_at(&words, 1, p1.x);
    add_u32_at(&words, 2, p1.y);
    add_u32_at(&words, 1, p2.x);
    add_u32_at(&words, 2, p2.y);
    add_u32_at(&words, 2, p3.x);
    add_u32_at(&words, 3, p3.y);
    var top: i32 = -1;
    for (var i = 5; i >= 0; i = i - 1) {
        if (words[i] != 0u) { top = i; break; }
    }
    if (top < 0) {
        *flags = *flags | select(8u, 16u, neg);
        return;
    }
    let msb = bit_sum + top * 32 + (31 - clz32(words[top]));
    // 67 limbs cover bit indices 0..2143. Anything above that needs the wide accumulator.
    if (msb >= LIMBS * 32) {
        *flags = *flags | 32u;
        return;
    }
    var bit0 = bit_sum;
    if (bit_sum < 0) {
        let shift_right = -bit_sum;
        if (shift_right >= 192) {
            *flags = *flags | 32u;
            return;
        }
        var lost: u32 = 0u;
        var remain = shift_right;
        for (var i = 0; i < 6; i = i + 1) {
            if (remain <= 0) { break; }
            if (remain >= 32) {
                lost = lost | words[i];
                remain = remain - 32;
            } else {
                let mask = (1u << u32(remain)) - 1u;
                lost = lost | (words[i] & mask);
                remain = 0;
            }
        }
        if (lost != 0u) {
            *flags = *flags | 32u;
            return;
        }
        var src: array<u32, 6>;
        for (var i = 0; i < 6; i = i + 1) { src[i] = words[i]; }
        let whole = shift_right >> 5;
        let sh = u32(shift_right & 31);
        for (var i = 0; i < 6; i = i + 1) { words[i] = 0u; }
        for (var i = 0; i < 6; i = i + 1) {
            let src_i = i + whole;
            if (src_i >= 6) { break; }
            var v = src[src_i] >> sh;
            if (sh != 0u && src_i + 1 < 6) {
                v = v | (src[src_i + 1] << (32u - sh));
            }
            words[i] = v;
        }
        top = -1;
        for (var i = 5; i >= 0; i = i - 1) {
            if (words[i] != 0u) { top = i; break; }
        }
        if (top < 0) {
            *flags = *flags | select(8u, 16u, neg);
            return;
        }
        bit0 = 0;
    }
    let limb0 = bit0 >> 5;
    let shift = u32(bit0 & 31);
    var placed: array<u32, 6>;
    for (var i = 0; i < 6; i = i + 1) { placed[i] = 0u; }
    if (shift == 0u) {
        for (var i = 0; i < 6; i = i + 1) { placed[i] = words[i]; }
    } else {
        var carry: u32 = 0u;
        for (var i = 0; i < 6; i = i + 1) {
            placed[i] = (words[i] << shift) | carry;
            carry = words[i] >> (32u - shift);
        }
        if (carry != 0u) {
            *flags = *flags | 32u;
            return;
        }
    }
    var ptop: i32 = -1;
    for (var i = 5; i >= 0; i = i - 1) {
        if (placed[i] != 0u) { ptop = i; break; }
    }
    if (ptop < 0) {
        *flags = *flags | select(8u, 16u, neg);
        return;
    }
    if (limb0 + ptop >= LIMBS) {
        *flags = *flags | 32u;
        return;
    }
    for (var i = 0; i <= ptop; i = i + 1) {
        add_mag(bins, limb0 + i, placed[i], neg);
    }
    *flags = *flags | 8u;
}

fn add_f64(bins: ptr<function, array<I64, 67>>, flags: ptr<function, u32>, bits: vec2<u32>) {
    let lo = bits.x;
    let hi = bits.y;
    let exp_bits = (hi >> 20u) & 0x7ffu;
    let frac_lo = lo;
    let frac_hi = hi & 0x000fffffu;
    let neg = (hi >> 31u) != 0u;
    let frac_nonzero = (frac_lo != 0u) || (frac_hi != 0u);
    if (exp_bits == 0x7ffu) {
        if (frac_nonzero) {
            *flags = *flags | 1u;
        } else if (neg) {
            *flags = *flags | 4u;
        } else {
            *flags = *flags | 2u;
        }
        return;
    }
    if (exp_bits == 0u && !frac_nonzero) {
        *flags = *flags | select(8u, 16u, neg);
        return;
    }
    *flags = *flags | 8u;
    var mant_lo = frac_lo;
    var mant_hi = frac_hi;
    var bit_pos: u32 = 0u;
    if (exp_bits != 0u) {
        mant_hi = frac_hi | 0x00100000u;
        bit_pos = exp_bits - 1u;
    }
    let limb = bit_pos >> 5u;
    let shift = bit_pos & 31u;
    // 53-bit mantissa shifted left by `shift` (0..31). At most three 32-bit pieces.
    var wide_lo = mant_lo;
    var wide_mid = mant_hi;
    var wide_hi: u32 = 0u;
    if (shift != 0u) {
        let up_lo = wide_lo >> (32u - shift);
        let up_mid = wide_mid >> (32u - shift);
        wide_hi = up_mid;
        wide_mid = (wide_mid << shift) | up_lo;
        wide_lo = wide_lo << shift;
    }
    add_mag(bins, i32(limb), wide_lo, neg);
    add_mag(bins, i32(limb) + 1, wide_mid, neg);
    add_mag(bins, i32(limb) + 2, wide_hi, neg);
}

fn clz32(x: u32) -> i32 {
    if (x == 0u) { return 32; }
    var n: i32 = 0;
    var v = x;
    if ((v & 0xffff0000u) == 0u) { n = n + 16; v = v << 16u; }
    if ((v & 0xff000000u) == 0u) { n = n + 8; v = v << 8u; }
    if ((v & 0xf0000000u) == 0u) { n = n + 4; v = v << 4u; }
    if ((v & 0xc0000000u) == 0u) { n = n + 2; v = v << 2u; }
    if ((v & 0x80000000u) == 0u) { n = n + 1; }
    return n;
}

fn as_u32_pos(a: I64) -> u32 { return a.lo; }

fn finalize(bins_in: array<I64, 67>, flags: u32) -> vec2<u32> {
    if ((flags & 1u) != 0u) {
        return vec2<u32>(0u, 0x7ff80000u);
    }
    let pos_inf = (flags & 2u) != 0u;
    let neg_inf = (flags & 4u) != 0u;
    if (pos_inf && neg_inf) { return vec2<u32>(0u, 0x7ff80000u); }
    if (pos_inf) { return vec2<u32>(0u, 0x7ff00000u); }
    if (neg_inf) { return vec2<u32>(0u, 0xfff00000u); }

    var bins = bins_in;
    normalize(&bins);
    let negative = is_neg(bins[LIMBS - 1]);
    var mag: array<u32, 67>;
    var top_extra: u32 = 0u;
    if (!negative) {
        for (var i = 0; i < LIMBS - 1; i = i + 1) {
            mag[i] = as_u32_pos(bins[i]);
        }
        mag[LIMBS - 1] = bins[LIMBS - 1].lo;
        top_extra = bins[LIMBS - 1].hi;
    } else {
        var borrow: u32 = 0u;
        for (var i = 0; i < LIMBS - 1; i = i + 1) {
            // -bins[i] - borrow, bins[i] is in [0, 2^32).
            let b = bins[i].lo;
            var v: u32 = 0u - b;
            var br: u32 = select(0u, 1u, b != 0u);
            if (borrow != 0u) {
                let v2 = v - 1u;
                br = br | select(0u, 1u, v == 0u);
                v = v2;
            }
            mag[i] = v;
            borrow = br;
        }
        // top = -bins[last] - borrow
        let top = bins[LIMBS - 1];
        // two's complement of the i64, then subtract borrow
        var nlo = 0u - top.lo;
        var nhi = 0u - top.hi;
        if (top.lo != 0u) { nhi = nhi - 1u; }
        if (borrow != 0u) {
            let nlo2 = nlo - 1u;
            if (nlo == 0u) { nhi = nhi - 1u; }
            nlo = nlo2;
        }
        mag[LIMBS - 1] = nlo;
        top_extra = nhi;
    }
    if (top_extra != 0u) {
        if (negative) { return vec2<u32>(0u, 0xfff00000u); }
        return vec2<u32>(0u, 0x7ff00000u);
    }
    var hi_idx: i32 = -1;
    for (var i = LIMBS - 1; i >= 0; i = i - 1) {
        if (mag[i] != 0u) { hi_idx = i; break; }
    }
    if (hi_idx < 0) {
        let only_neg = ((flags & 16u) != 0u) && ((flags & 8u) == 0u);
        if (only_neg) { return vec2<u32>(0u, 0x80000000u); }
        return vec2<u32>(0u, 0u);
    }
    let bit_in = 31 - clz32(mag[hi_idx]);
    let msb_bit = hi_idx * 32 + bit_in;
    let e_msb = msb_bit + MIN_EXP;
    if (e_msb > 1023) {
        if (negative) { return vec2<u32>(0u, 0xfff00000u); }
        return vec2<u32>(0u, 0x7ff00000u);
    }
    let sign_hi = select(0u, 0x80000000u, negative);
    if (e_msb < -1022) {
        let hi_w = mag[1] & 0x000fffffu;
        return vec2<u32>(mag[0], sign_hi | hi_w);
    }
    let lsb_bit = msb_bit - 52;
    let l0 = lsb_bit >> 5;
    let s = u32(lsb_bit & 31);
    let w0 = mag[l0];
    var w1: u32 = 0u;
    var w2: u32 = 0u;
    if (l0 + 1 < LIMBS) { w1 = mag[l0 + 1]; }
    if (s > 11u && l0 + 2 < LIMBS) { w2 = mag[l0 + 2]; }
    var sig_lo: u32 = 0u;
    var sig_hi: u32 = 0u;
    // sig is 53 bits. Build it in two u32 (lo has 32, hi has 21).
    if (s == 0u) {
        sig_lo = w0;
        sig_hi = w1 & 0x001fffffu;
    } else {
        sig_lo = (w0 >> s) | (w1 << (32u - s));
        sig_hi = (w1 >> s);
        if (s > 11u) {
            sig_hi = sig_hi | (w2 << (32u - s));
        }
        sig_hi = sig_hi & 0x001fffffu;
    }
    var guard: u32 = 0u;
    var sticky = false;
    if (lsb_bit > 0) {
        let gbit = lsb_bit - 1;
        let gl = gbit >> 5;
        let gb = u32(gbit & 31);
        guard = (mag[gl] >> gb) & 1u;
        if (gb > 0u) {
            sticky = (mag[gl] & ((1u << gb) - 1u)) != 0u;
        }
        if (!sticky) {
            for (var k = 0; k < gl; k = k + 1) {
                if (mag[k] != 0u) { sticky = true; break; }
            }
        }
        let lsb = sig_lo & 1u;
        if (guard == 1u && (sticky || lsb == 1u)) {
            sig_lo = sig_lo + 1u;
            if (sig_lo == 0u) { sig_hi = sig_hi + 1u; }
        }
    }
    var biased = u32(e_msb + 1023);
    // sig == 2^53 means carry out of the 53-bit field: hi bit 21 set (0x00200000)
    if ((sig_hi & 0x00200000u) != 0u) {
        // shift sig right by 1
        let new_lo = (sig_lo >> 1u) | ((sig_hi & 1u) << 31u);
        sig_hi = sig_hi >> 1u;
        sig_lo = new_lo;
        biased = biased + 1u;
        if (biased >= 0x7ffu) {
            if (negative) { return vec2<u32>(0u, 0xfff00000u); }
            return vec2<u32>(0u, 0x7ff00000u);
        }
    }
    let frac_hi = sig_hi & 0x000fffffu;
    return vec2<u32>(sig_lo, sign_hi | (biased << 20u) | frac_hi);
}

@group(0) @binding(0) var<storage, read> xs: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read> params: array<u32>;
@group(0) @binding(2) var<storage, read_write> partials: array<Partial>;
@group(0) @binding(3) var<storage, read_write> outw: array<u32>;
@group(0) @binding(4) var<storage, read> ys: array<vec2<u32>>;

@compute @workgroup_size(64)
fn accum(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = gid.x;
    let nthreads = params[1];
    if (tid >= nthreads) { return; }
    let n = params[0];
    let mode = params[2];
    var bins: array<I64, 67>;
    for (var i = 0; i < LIMBS; i = i + 1) { bins[i] = z64(); }
    var flags: u32 = 0u;
    var seen: u32 = 0u;
    for (var i = tid; i < n; i = i + nthreads) {
        if (mode == 0u) {
            add_f64(&bins, &flags, xs[i]);
        } else {
            add_product(&bins, &flags, xs[i], ys[i]);
        }
        seen = seen + 1u;
        if (seen == 1024u) {
            normalize(&bins);
            seen = 0u;
        }
    }
    normalize(&bins);
    partials[tid].bins = bins;
    partials[tid].flags = flags;
}

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let nthreads = params[1];
    var bins: array<I64, 67>;
    for (var i = 0; i < LIMBS; i = i + 1) { bins[i] = z64(); }
    var flags: u32 = 0u;
    for (var t = 0u; t < nthreads; t = t + 1) {
        flags = flags | partials[t].flags;
        for (var i = 0; i < LIMBS; i = i + 1) {
            bins[i] = add64(bins[i], partials[t].bins[i]);
        }
    }
    let bits = finalize(bins, flags);
    outw[0] = bits.x;
    outw[1] = bits.y;
    outw[2] = flags;
}
"""
_PARTIAL_BYTES = 67 * 8 + 8
_WIDE_FLAG = 32


class WebGPUUnavailable(RuntimeError):
    """No WebGPU device can run the requested kernel."""


class WebGPUUnsupported(RuntimeError):
    """This kernel has no binary64 WebGPU shader."""


class WideAccumulatorRequired(RuntimeError):
    """The product does not fit in the 67-limb shader accumulator."""


class GpuArray:
    """Values resident in a WebGPU storage buffer.

    ``to_host`` copies that buffer back. Arithmetic reads the buffer on the
    device. It does not recompute from a saved host array.
    """

    device = "webgpu"

    def __init__(self, backend, buffer, count: int, shape: tuple[int, ...]):
        self._backend = backend
        self._buffer = buffer
        self._count = count
        self.shape = shape
        self.dtype = np.dtype(np.float64)

    def to_host(self) -> np.ndarray:
        raw = self._backend.read(self._buffer)
        values = np.frombuffer(raw, dtype=np.float64, count=self._count).copy()
        return values.reshape(self.shape)


def _icd_default() -> None:
    icd = "/usr/share/vulkan/icd.d/lvp_icd.json"
    if os.path.isfile(icd):
        os.environ.setdefault("VK_ICD_FILENAMES", icd)


def _navigator_note() -> str:
    try:
        import js
    except ImportError:
        return "This process has no JavaScript navigator.gpu."
    navigator = getattr(js, "navigator", None)
    gpu = getattr(navigator, "gpu", None) if navigator is not None else None
    if gpu is None:
        return "navigator.gpu is absent, so no browser device can be opened."
    return (
        "navigator.gpu is present, but this process has no binding that "
        "submitted the shader. A host kernel is not substituted."
    )


class _WgpuBackend:
    def __init__(self) -> None:
        _icd_default()
        try:
            import wgpu
        except ImportError as exc:
            raise WebGPUUnavailable(
                "The wgpu package is not installed. A host kernel is not substituted. "
                + _navigator_note()
            ) from exc
        try:
            adapter = wgpu.gpu.request_adapter_sync(power_preference="low-power")
        except Exception as exc:
            raise WebGPUUnavailable(
                "WebGPU adapter request failed. A host kernel is not substituted. "
                f"{type(exc).__name__}: {exc}. " + _navigator_note()
            ) from exc
        if adapter is None:
            raise WebGPUUnavailable(
                "No WebGPU adapter is available. A host kernel is not substituted. "
                + _navigator_note()
            )
        try:
            device = adapter.request_device_sync()
        except Exception as exc:
            raise WebGPUUnavailable(
                "WebGPU device request failed. A host kernel is not substituted. "
                f"{type(exc).__name__}: {exc}."
            ) from exc
        self.wgpu = wgpu
        self.adapter = adapter
        self.device = device
        self.shader = device.create_shader_module(code=SHADER)
        self._pipelines: dict[str, object] = {}
        self._layout = None
        self._pipe_layout = None

    def info(self) -> dict[str, str]:
        raw = getattr(self.adapter, "info", None)
        found: dict[str, str] = {}
        mapping = dict(raw) if raw is not None else {}
        for key in ("vendor", "device", "description", "adapter_type", "backend_type"):
            value = mapping.get(key)
            if value not in (None, ""):
                found[key] = str(value)
        summary = getattr(self.adapter, "summary", None)
        if summary:
            found["summary"] = str(summary)
        fallback = getattr(raw, "is_fallback_adapter", None) if raw is not None else None
        if fallback is not None:
            found["is_fallback_adapter"] = str(bool(fallback))
        return found

    def upload(self, values: np.ndarray):
        data = np.ascontiguousarray(values, dtype=np.float64).reshape(-1)
        usage = self.wgpu.BufferUsage.STORAGE | self.wgpu.BufferUsage.COPY_SRC
        return self.device.create_buffer_with_data(data=data, usage=usage)

    def read(self, buffer) -> bytes:
        return bytes(self.device.queue.read_buffer(buffer))

    def _layouts(self):
        if self._layout is not None:
            return self._layout, self._pipe_layout
        wgpu = self.wgpu
        entries = []
        for index in (0, 1, 2, 3, 4):
            readonly = index in (0, 1, 4)
            entries.append(
                {
                    "binding": index,
                    "visibility": wgpu.ShaderStage.COMPUTE,
                    "buffer": {
                        "type": (
                            wgpu.BufferBindingType.read_only_storage
                            if readonly
                            else wgpu.BufferBindingType.storage
                        ),
                        "has_dynamic_offset": False,
                    },
                }
            )
        layout = self.device.create_bind_group_layout(entries=entries)
        pipe_layout = self.device.create_pipeline_layout(bind_group_layouts=[layout])
        self._layout = layout
        self._pipe_layout = pipe_layout
        return layout, pipe_layout

    def _pipeline(self, entry: str, pipe_layout):
        cached = self._pipelines.get(entry)
        if cached is not None:
            return cached
        pipe = self.device.create_compute_pipeline(
            layout=pipe_layout,
            compute={"module": self.shader, "entry_point": entry},
        )
        self._pipelines[entry] = pipe
        return pipe

    def reduce(
        self,
        xs: np.ndarray | None,
        ys: np.ndarray | None,
        count: int,
        mode: int,
        x_buffer=None,
        y_buffer=None,
    ) -> tuple[float, int]:
        wgpu = self.wgpu
        nthreads = 64 if count >= 64 else max(count, 1)
        usage_in = wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST
        usage_rw = wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC
        own = []
        if x_buffer is None:
            data = xs if count else np.zeros(1, dtype=np.float64)
            x_buffer = self.device.create_buffer_with_data(
                data=np.ascontiguousarray(data, dtype=np.float64),
                usage=usage_in,
            )
            own.append(x_buffer)
        if y_buffer is None:
            data = ys if ys is not None and count else np.zeros(1, dtype=np.float64)
            y_buffer = self.device.create_buffer_with_data(
                data=np.ascontiguousarray(data, dtype=np.float64),
                usage=usage_in,
            )
            own.append(y_buffer)
        params = np.array([count, nthreads, mode], dtype=np.uint32)
        bparams = self.device.create_buffer_with_data(data=params, usage=usage_in)
        bpartial = self.device.create_buffer(
            size=nthreads * _PARTIAL_BYTES,
            usage=usage_rw,
        )
        bout = self.device.create_buffer(size=12, usage=usage_rw)
        own.extend([bparams, bpartial, bout])
        try:
            layout, pipe_layout = self._layouts()
            buffers = {
                0: x_buffer,
                1: bparams,
                2: bpartial,
                3: bout,
                4: y_buffer,
            }
            entries = [
                {
                    "binding": index,
                    "resource": {"buffer": buf, "offset": 0, "size": buf.size},
                }
                for index, buf in buffers.items()
            ]
            group = self.device.create_bind_group(layout=layout, entries=entries)

            def dispatch(entry: str, groups: int) -> None:
                pipe = self._pipeline(entry, pipe_layout)
                encoder = self.device.create_command_encoder()
                compute = encoder.begin_compute_pass()
                compute.set_pipeline(pipe)
                compute.set_bind_group(0, group)
                compute.dispatch_workgroups(groups, 1, 1)
                compute.end()
                self.device.queue.submit([encoder.finish()])

            dispatch("accum", (nthreads + 63) // 64)
            dispatch("main", 1)
            raw = np.frombuffer(self.read(bout), dtype=np.uint32).copy()
            value = raw[:2].view(np.float64)[0]
            return value, int(raw[2])
        finally:
            for buf in own:
                destroy = getattr(buf, "destroy", None)
                if destroy is not None:
                    destroy()


_BACKEND: _WgpuBackend | None = None


def _backend() -> _WgpuBackend:
    global _BACKEND
    if _BACKEND is None:
        _BACKEND = _WgpuBackend()
    return _BACKEND


def _host_vector(values) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    return np.ascontiguousarray(array, dtype=np.float64).reshape(-1)


def _raise_if_wide(flags: int, dot: bool) -> None:
    if (flags & _WIDE_FLAG) == 0:
        return
    if dot:
        raise WideAccumulatorRequired(
            "This dot needs the wide full-exponent accumulator. The WebGPU shader "
            "keeps products whose bits lie in the 67-limb reproducible sum. "
            "A host kernel is not substituted."
        )
    raise WideAccumulatorRequired(
        "The WebGPU sum overflowed its accumulator. A host kernel is not substituted."
    )


def _browser_pair(xs: np.ndarray | None, ys: np.ndarray | None, count: int, mode: int):
    """Ask the shared browser owner to submit ``webgpu_repro.wgsl``."""
    from .webgpu_device import dispatch_repro

    try:
        return dispatch_repro(xs, ys, count, mode)
    except RuntimeError as exc:
        raise WebGPUUnavailable(f"{exc} A host kernel is not substituted.") from exc


def require_device() -> dict[str, str]:
    """Open a WebGPU device, or raise ``WebGPUUnavailable``."""
    return _backend().info()


def device_info() -> dict[str, str]:
    return require_device()


def to_device(values) -> GpuArray:
    array = np.ascontiguousarray(values, dtype=np.float64)
    backend = _backend()
    buffer = backend.upload(array.reshape(-1))
    return GpuArray(backend, buffer, int(array.size), tuple(int(dim) for dim in array.shape))


def _as_pair(values):
    if isinstance(values, GpuArray):
        return values._count, None, values._buffer, values._backend
    array = np.ascontiguousarray(np.asarray(values, dtype=np.float64), dtype=np.float64)
    return int(array.size), array.reshape(-1), None, _backend()


def repro_sum(values) -> np.float64:
    """Reproducible sum. The number is the shader's stored result."""
    if sys.platform == "emscripten" and not isinstance(values, GpuArray):
        host = _host_vector(values)
        value, flags = _browser_pair(host, None, int(host.size), 0)
        _raise_if_wide(flags, False)
        return value
    count, host, buffer, backend = _as_pair(values)
    value, flags = backend.reduce(host, None, count, 0, x_buffer=buffer)
    _raise_if_wide(flags, False)
    return value


def repro_dot(left, right) -> np.float64:
    """In-range exact dot. Products outside the 67-limb window raise."""
    if (
        sys.platform == "emscripten"
        and not isinstance(left, GpuArray)
        and not isinstance(right, GpuArray)
    ):
        left_host = _host_vector(left)
        right_host = _host_vector(right)
        if int(left_host.size) != int(right_host.size):
            raise ValueError(
                f"repro_dot lengths differ: {int(left_host.size)} and {int(right_host.size)}"
            )
        value, flags = _browser_pair(left_host, right_host, int(left_host.size), 1)
        _raise_if_wide(flags, True)
        return value
    left_n, left_host, left_buf, left_backend = _as_pair(left)
    right_n, right_host, right_buf, right_backend = _as_pair(right)
    if left_n != right_n:
        raise ValueError(f"repro_dot lengths differ: {left_n} and {right_n}")
    if left_buf is not None and right_buf is not None and left_backend is not right_backend:
        raise ValueError("repro_dot buffers are on different WebGPU devices")
    value, flags = left_backend.reduce(
        left_host,
        right_host,
        left_n,
        1,
        x_buffer=left_buf,
        y_buffer=right_buf,
    )
    _raise_if_wide(flags, True)
    return value


def _refuse_binary64(name: str) -> None:
    raise WebGPUUnsupported(
        f"WebGPU has no binary64 arithmetic, so rgsafemath.webgpu_repro.{name} is refused. "
        f"rgsafemath.webgpu.{name} runs the integer binary64 shader. "
        "A host kernel is not substituted."
    )


def sum2(*_args, **_kwargs):
    _refuse_binary64("sum2")


def dot2(*_args, **_kwargs):
    _refuse_binary64("dot2")


def erfcx(*_args, **_kwargs):
    _refuse_binary64("erfcx")


def erfcx_deriv(*_args, **_kwargs):
    _refuse_binary64("erfcx_deriv")


__all__ = [
    "GpuArray",
    "WebGPUUnavailable",
    "WebGPUUnsupported",
    "WideAccumulatorRequired",
    "device_info",
    "dot2",
    "erfcx",
    "erfcx_deriv",
    "repro_dot",
    "repro_sum",
    "require_device",
    "sum2",
    "to_device",
]
