// ReproAcc for one WebGPU invocation. Little-endian f64 words in, one f64 out.
// The limb update is the 3-limb split from rgsafemath ReproAcc::add.

const LIMBS: u32 = 67u;
const MIN_EXP: i32 = -1074;
const NORM_EVERY: u32 = 4096u;
const CANON_NAN_LO: u32 = 0u;
const CANON_NAN_HI: u32 = 0x7ff80000u;
const POS_INF_HI: u32 = 0x7ff00000u;
const NEG_INF_HI: u32 = 0xfff00000u;

const FLAG_NAN: u32 = 1u;
const FLAG_POS_INF: u32 = 2u;
const FLAG_NEG_INF: u32 = 4u;
const FLAG_POS: u32 = 8u;
const FLAG_NEG_ZERO: u32 = 16u;

fn i64_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let lo = a.x + b.x;
    let carry = select(0u, 1u, lo < a.x);
    return vec2<u32>(lo, a.y + b.y + carry);
}

fn i64_neg(a: vec2<u32>) -> vec2<u32> {
    let lo = 0u - a.x;
    let borrow = select(0u, 1u, a.x != 0u);
    return vec2<u32>(lo, 0u - a.y - borrow);
}

fn i64_sub(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    return i64_add(a, i64_neg(b));
}

fn i64_is_neg(a: vec2<u32>) -> bool {
    return (a.y >> 31u) == 1u;
}

fn i64_from_u32(v: u32) -> vec2<u32> {
    return vec2<u32>(v, 0u);
}

fn i64_asr32(a: vec2<u32>) -> vec2<u32> {
    let fill = select(0u, 0xffffffffu, i64_is_neg(a));
    return vec2<u32>(a.y, fill);
}

fn u64_shl(v: vec2<u32>, s: u32) -> vec2<u32> {
    if (s == 0u) {
        return v;
    }
    if (s >= 64u) {
        return vec2<u32>(0u, 0u);
    }
    if (s >= 32u) {
        let k = s - 32u;
        if (k == 0u) {
            return vec2<u32>(0u, v.x);
        }
        return vec2<u32>(0u, v.x << k);
    }
    return vec2<u32>(v.x << s, (v.y << s) | (v.x >> (32u - s)));
}

fn u64_shr(v: vec2<u32>, s: u32) -> vec2<u32> {
    if (s == 0u) {
        return v;
    }
    if (s >= 64u) {
        return vec2<u32>(0u, 0u);
    }
    if (s >= 32u) {
        let k = s - 32u;
        if (k == 0u) {
            return vec2<u32>(v.y, 0u);
        }
        return vec2<u32>(v.y >> k, 0u);
    }
    return vec2<u32>((v.x >> s) | (v.y << (32u - s)), v.y >> s);
}

fn u64_and(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    return vec2<u32>(a.x & b.x, a.y & b.y);
}

fn signed_piece(piece: u32, neg: bool) -> vec2<u32> {
    if (!neg || piece == 0u) {
        return vec2<u32>(piece, 0u);
    }
    return vec2<u32>(0u - piece, 0xffffffffu);
}

struct State {
    bins: array<vec2<u32>, 67>,
    flags: u32,
    pending: u32,
}

fn normalize(state: ptr<function, State>) {
    var carry = vec2<u32>(0u, 0u);
    for (var i = 0u; i < 66u; i = i + 1u) {
        let v = i64_add((*state).bins[i], carry);
        carry = i64_asr32(v);
        (*state).bins[i] = vec2<u32>(v.x, 0u);
    }
    (*state).bins[66] = i64_add((*state).bins[66], carry);
    (*state).pending = 0u;
}

fn add_word(state: ptr<function, State>, limb: u32, piece: u32, neg: bool) {
    (*state).bins[limb] = i64_add((*state).bins[limb], signed_piece(piece, neg));
}

fn add_normal(state: ptr<function, State>, bits: vec2<u32>, exp_m1: u32) {
    let limb = exp_m1 >> 5u;
    let shift = exp_m1 & 31u;
    let mant = vec2<u32>(bits.x, (bits.y & 0x000fffffu) | 0x00100000u);
    let shifted = u64_shl(mant, shift);
    let lo = shifted.x;
    let upper = u64_shr(mant, 32u - shift);
    let mid = upper.x;
    let hi = upper.y;
    let neg = (bits.y >> 31u) == 1u;
    add_word(state, limb, lo, neg);
    add_word(state, limb + 1u, mid, neg);
    add_word(state, limb + 2u, hi, neg);
}

fn note_pending(state: ptr<function, State>) {
    (*state).pending = (*state).pending + 1u;
    if ((*state).pending >= NORM_EVERY) {
        normalize(state);
    }
}

fn add_bits(state: ptr<function, State>, bits: vec2<u32>) {
    let exp_bits = (bits.y >> 20u) & 0x7ffu;
    let exp_m1 = exp_bits - 1u;
    if (exp_m1 < 2046u) {
        (*state).flags = (*state).flags | FLAG_POS;
        add_normal(state, bits, exp_m1);
        note_pending(state);
        return;
    }
    let frac_hi = bits.y & 0x000fffffu;
    let neg = (bits.y >> 31u) == 1u;
    if (exp_bits == 0x7ffu) {
        if (bits.x != 0u || frac_hi != 0u) {
            (*state).flags = (*state).flags | FLAG_NAN;
        } else if (neg) {
            (*state).flags = (*state).flags | FLAG_NEG_INF;
        } else {
            (*state).flags = (*state).flags | FLAG_POS_INF;
        }
        return;
    }
    if (bits.x == 0u && frac_hi == 0u) {
        if (neg) {
            (*state).flags = (*state).flags | FLAG_NEG_ZERO;
        } else {
            (*state).flags = (*state).flags | FLAG_POS;
        }
        return;
    }
    (*state).flags = (*state).flags | FLAG_POS;
    add_word(state, 0u, bits.x, neg);
    add_word(state, 1u, frac_hi, neg);
    note_pending(state);
}

fn store_bits(outp: ptr<function, vec2<u32>>, lo: u32, hi: u32) {
    *outp = vec2<u32>(lo, hi);
}

fn finalize(state: ptr<function, State>) -> vec2<u32> {
    let flags = (*state).flags;
    if ((flags & FLAG_NAN) != 0u) {
        return vec2<u32>(CANON_NAN_LO, CANON_NAN_HI);
    }
    let has_pos = (flags & FLAG_POS_INF) != 0u;
    let has_neg = (flags & FLAG_NEG_INF) != 0u;
    if (has_pos && has_neg) {
        return vec2<u32>(CANON_NAN_LO, CANON_NAN_HI);
    }
    if (has_pos) {
        return vec2<u32>(0u, POS_INF_HI);
    }
    if (has_neg) {
        return vec2<u32>(0u, NEG_INF_HI);
    }
    normalize(state);
    let negative = i64_is_neg((*state).bins[66]);
    var mag: array<u32, 67>;
    var top_extra: u32 = 0u;
    if (!negative) {
        for (var i = 0u; i < 66u; i = i + 1u) {
            mag[i] = (*state).bins[i].x;
        }
        mag[66] = (*state).bins[66].x;
        top_extra = (*state).bins[66].y;
    } else {
        var borrow = vec2<u32>(0u, 0u);
        for (var i = 0u; i < 66u; i = i + 1u) {
            let v = i64_sub(i64_neg((*state).bins[i]), borrow);
            mag[i] = v.x;
            if (i64_is_neg(v)) {
                borrow = i64_from_u32(1u);
            } else {
                borrow = i64_from_u32(0u);
            }
        }
        let top = i64_sub(i64_neg((*state).bins[66]), borrow);
        mag[66] = top.x;
        // The absolute top limb is a non-negative integer. Its high word is
        // the overflow past 32 bits. A negative two's-complement encoding
        // would mean the negation borrowed past this word.
        if (i64_is_neg(top)) {
            top_extra = 1u;
        } else {
            top_extra = top.y;
        }
    }
    if (top_extra != 0u) {
        if (negative) {
            return vec2<u32>(0u, NEG_INF_HI);
        }
        return vec2<u32>(0u, POS_INF_HI);
    }
    var hi_idx: i32 = -1;
    for (var i = 66; i >= 0; i = i - 1) {
        if (mag[u32(i)] != 0u) {
            hi_idx = i;
            break;
        }
    }
    if (hi_idx < 0) {
        let only_neg = ((flags & FLAG_NEG_ZERO) != 0u) && ((flags & FLAG_POS) == 0u);
        if (only_neg) {
            return vec2<u32>(0u, 0x80000000u);
        }
        return vec2<u32>(0u, 0u);
    }
    let hi = u32(hi_idx);
    let bit_in_limb = 31u - countLeadingZeros(mag[hi]);
    let msb_bit = hi * 32u + bit_in_limb;
    let e_msb = i32(msb_bit) + MIN_EXP;
    if (e_msb > 1023) {
        if (negative) {
            return vec2<u32>(0u, NEG_INF_HI);
        }
        return vec2<u32>(0u, POS_INF_HI);
    }
    var sign_hi: u32 = 0u;
    if (negative) {
        sign_hi = 0x80000000u;
    }
    if (e_msb < -1022) {
        let lo_w = mag[0];
        let hi_w = mag[1] & ((1u << 20u) - 1u);
        return vec2<u32>(lo_w, sign_hi | hi_w);
    }
    let lsb_bit = msb_bit - 52u;
    let l0 = lsb_bit >> 5u;
    let s = lsb_bit & 31u;
    let w0 = mag[l0];
    var w1: u32 = 0u;
    var w2: u32 = 0u;
    if (l0 + 1u < LIMBS) {
        w1 = mag[l0 + 1u];
    }
    if (s > 11u && l0 + 2u < LIMBS) {
        w2 = mag[l0 + 2u];
    }
    // sig = ((w0 >> s) | (w1 << (32 - s)) | (s > 11 ? w2 << (64 - s) : 0)) & ((1<<53)-1)
    var sig = u64_shr(vec2<u32>(w0, 0u), s);
    sig = vec2<u32>(sig.x | u64_shl(vec2<u32>(w1, 0u), 32u - s).x, sig.y | u64_shl(vec2<u32>(w1, 0u), 32u - s).y);
    if (s > 11u) {
        let shifted = u64_shl(vec2<u32>(w2, 0u), 64u - s);
        sig = vec2<u32>(sig.x | shifted.x, sig.y | shifted.y);
    }
    sig = vec2<u32>(sig.x, sig.y & 0x001fffffu);

    if (lsb_bit > 0u) {
        let gbit = lsb_bit - 1u;
        let gl = gbit >> 5u;
        let gb = gbit & 31u;
        let guard = (mag[gl] >> gb) & 1u;
        var sticky = false;
        if (gb > 0u && (mag[gl] & ((1u << gb) - 1u)) != 0u) {
            sticky = true;
        }
        if (!sticky) {
            for (var k = 0u; k < gl; k = k + 1u) {
                if (mag[k] != 0u) {
                    sticky = true;
                    break;
                }
            }
        }
        let round_up = guard == 1u && (sticky || (sig.x & 1u) == 1u);
        if (round_up) {
            let lo = sig.x + 1u;
            let c = select(0u, 1u, lo == 0u);
            sig = vec2<u32>(lo, sig.y + c);
        }
    }
    var biased = u32(e_msb + 1023);
    // sig == 1<<53
    if (sig.y == 0x00200000u && sig.x == 0u) {
        sig = u64_shr(sig, 1u);
        biased = biased + 1u;
        if (biased >= 0x7ffu) {
            if (negative) {
                return vec2<u32>(0u, NEG_INF_HI);
            }
            return vec2<u32>(0u, POS_INF_HI);
        }
    }
    let frac_lo = sig.x;
    let frac_hi = sig.y & 0x000fffffu;
    return vec2<u32>(frac_lo, sign_hi | (biased << 20u) | frac_hi);
}

struct Pair {
    s: vec2<u32>,
    e: vec2<u32>,
}

fn is_nonfinite(bits: vec2<u32>) -> bool {
    return ((bits.y >> 20u) & 0x7ffu) == 0x7ffu;
}

fn f64_neg(bits: vec2<u32>) -> vec2<u32> {
    return vec2<u32>(bits.x, bits.y ^ 0x80000000u);
}

fn two_sum_bits(a: vec2<u32>, b: vec2<u32>) -> Pair {
    var state: State;
    add_bits(&state, a);
    add_bits(&state, b);
    let s = finalize(&state);
    if (is_nonfinite(s)) {
        return Pair(s, vec2<u32>(CANON_NAN_LO, CANON_NAN_HI));
    }
    add_bits(&state, f64_neg(s));
    let err = finalize(&state);
    return Pair(s, err);
}

fn fadd_bits(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    return two_sum_bits(a, b).s;
}

fn sum2_add(sum: vec2<u32>, comp: vec2<u32>, x: vec2<u32>) -> Pair {
    let ts = two_sum_bits(sum, x);
    return Pair(ts.s, fadd_bits(comp, ts.e));
}

fn sum2_merge(sum: vec2<u32>, comp: vec2<u32>, osum: vec2<u32>, ocomp: vec2<u32>) -> Pair {
    let ts = two_sum_bits(sum, osum);
    let mid = fadd_bits(ts.e, ocomp);
    return Pair(ts.s, fadd_bits(comp, mid));
}

fn sum2_value(sum: vec2<u32>, comp: vec2<u32>) -> vec2<u32> {
    return fadd_bits(sum, comp);
}

fn reduce4(
    s: ptr<function, array<vec2<u32>, 4>>,
    c: ptr<function, array<vec2<u32>, 4>>,
) -> Pair {
    let a0 = sum2_merge((*s)[0], (*c)[0], (*s)[2], (*c)[2]);
    let a1 = sum2_merge((*s)[1], (*c)[1], (*s)[3], (*c)[3]);
    return sum2_merge(a0.s, a0.e, a1.s, a1.e);
}

fn reduce8(
    s: ptr<function, array<vec2<u32>, 8>>,
    c: ptr<function, array<vec2<u32>, 8>>,
) -> Pair {
    var s4: array<vec2<u32>, 4>;
    var c4: array<vec2<u32>, 4>;
    for (var k = 0u; k < 4u; k = k + 1u) {
        let merged = sum2_merge((*s)[k], (*c)[k], (*s)[k + 4u], (*c)[k + 4u]);
        s4[k] = merged.s;
        c4[k] = merged.e;
    }
    return reduce4(&s4, &c4);
}

fn reduce16(
    s: ptr<function, array<vec2<u32>, 16>>,
    c: ptr<function, array<vec2<u32>, 16>>,
) -> Pair {
    var s8: array<vec2<u32>, 8>;
    var c8: array<vec2<u32>, 8>;
    for (var k = 0u; k < 8u; k = k + 1u) {
        let merged = sum2_merge((*s)[k], (*c)[k], (*s)[k + 8u], (*c)[k + 8u]);
        s8[k] = merged.s;
        c8[k] = merged.e;
    }
    return reduce8(&s8, &c8);
}

fn store_pair(bits: vec2<u32>) {
    outp[0] = bits.x;
    outp[1] = bits.y;
}

@group(0) @binding(0) var<storage, read> xs: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read_write> outp: array<u32>;

@compute @workgroup_size(1)
fn main() {
    let n = arrayLength(&xs);
    var state: State;
    if (n == 0u) {
        outp[0] = 0u;
        outp[1] = 0u;
        return;
    }
    for (var i = 0u; i < n; i = i + 1u) {
        add_bits(&state, xs[i]);
    }
    let bits = finalize(&state);
    outp[0] = bits.x;
    outp[1] = bits.y;
}

@compute @workgroup_size(1)
fn sum2_main() {
    let n = arrayLength(&xs);
    let zero = vec2<u32>(0u, 0u);
    if (n == 0u) {
        outp[0] = 0u;
        outp[1] = 0u;
        return;
    }
    if (n < 8u) {
        var sum = zero;
        var comp = zero;
        for (var i = 0u; i < n; i = i + 1u) {
            let nxt = sum2_add(sum, comp, xs[i]);
            sum = nxt.s;
            comp = nxt.e;
        }
        store_pair(sum2_value(sum, comp));
        return;
    }
    if (n < 16u) {
        var s8: array<vec2<u32>, 8>;
        var c8: array<vec2<u32>, 8>;
        for (var k = 0u; k < 8u; k = k + 1u) {
            let nxt = sum2_add(zero, zero, xs[k]);
            s8[k] = nxt.s;
            c8[k] = nxt.e;
        }
        let acc = reduce8(&s8, &c8);
        var sum = acc.s;
        var comp = acc.e;
        for (var i = 8u; i < n; i = i + 1u) {
            let nxt = sum2_add(sum, comp, xs[i]);
            sum = nxt.s;
            comp = nxt.e;
        }
        store_pair(sum2_value(sum, comp));
        return;
    }
    var s16: array<vec2<u32>, 16>;
    var c16: array<vec2<u32>, 16>;
    let chunks = n / 16u;
    for (var chunk = 0u; chunk < chunks; chunk = chunk + 1u) {
        let base = chunk * 16u;
        for (var k = 0u; k < 16u; k = k + 1u) {
            let nxt = sum2_add(s16[k], c16[k], xs[base + k]);
            s16[k] = nxt.s;
            c16[k] = nxt.e;
        }
    }
    var i = chunks * 16u;
    if (i + 8u <= n) {
        for (var k = 0u; k < 8u; k = k + 1u) {
            let nxt = sum2_add(s16[k], c16[k], xs[i + k]);
            s16[k] = nxt.s;
            c16[k] = nxt.e;
        }
        i = i + 8u;
    }
    let acc = reduce16(&s16, &c16);
    var sum = acc.s;
    var comp = acc.e;
    for (var j = i; j < n; j = j + 1u) {
        let nxt = sum2_add(sum, comp, xs[j]);
        sum = nxt.s;
        comp = nxt.e;
    }
    store_pair(sum2_value(sum, comp));
}
