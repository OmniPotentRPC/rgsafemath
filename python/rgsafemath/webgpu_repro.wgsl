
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
    var words = array<u32, 6>();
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
        var src = array<u32, 6>();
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
    var placed = array<u32, 6>();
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
    var mag = array<u32, 67>();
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
    var bins = array<I64, 67>();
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
    var bins = array<I64, 67>();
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
