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
    var mag = array<u32, 67>();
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

fn frac_nonzero(bits: vec2<u32>) -> bool {
    return (bits.y & 0x000fffffu) != 0u || bits.x != 0u;
}

fn is_nan_bits(bits: vec2<u32>) -> bool {
    return ((bits.y >> 20u) & 0x7ffu) == 0x7ffu && frac_nonzero(bits);
}

fn is_inf_bits(bits: vec2<u32>) -> bool {
    return ((bits.y >> 20u) & 0x7ffu) == 0x7ffu && !frac_nonzero(bits);
}

fn quiet_nan_bits(bits: vec2<u32>) -> vec2<u32> {
    return vec2<u32>(bits.x, bits.y | 0x00080000u);
}

fn f64_neg(bits: vec2<u32>) -> vec2<u32> {
    return vec2<u32>(bits.x, bits.y ^ 0x80000000u);
}

// Host SSE returns the first NaN, quieted, with its sign and payload kept.
// Opposite infinities, and infinities of one sign subtracted, are the
// negative quiet NaN 0xfff8000000000000. That is the native sum2 result of
// [1e308, 1e308]. A positive canonical NaN does not match those bits.
const NEG_QNAN: vec2<u32> = vec2<u32>(0u, 0xfff80000u);

fn ieee_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    if (is_nan_bits(a)) {
        return quiet_nan_bits(a);
    }
    if (is_nan_bits(b)) {
        return quiet_nan_bits(b);
    }
    if (is_inf_bits(a) && is_inf_bits(b)) {
        let sa = a.y & 0x80000000u;
        let sb = b.y & 0x80000000u;
        if (sa != sb) {
            return NEG_QNAN;
        }
        return a;
    }
    if (is_inf_bits(a)) {
        return a;
    }
    if (is_inf_bits(b)) {
        return b;
    }
    var state = State();
    add_bits(&state, a);
    add_bits(&state, b);
    return finalize(&state);
}

fn ieee_sub(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    if (is_nan_bits(a)) {
        return quiet_nan_bits(a);
    }
    if (is_nan_bits(b)) {
        return quiet_nan_bits(b);
    }
    if (is_inf_bits(a) && is_inf_bits(b)) {
        let sa = a.y & 0x80000000u;
        let sb = b.y & 0x80000000u;
        if (sa == sb) {
            return NEG_QNAN;
        }
        return a;
    }
    if (is_inf_bits(a)) {
        return a;
    }
    if (is_inf_bits(b)) {
        return f64_neg(b);
    }
    return ieee_add(a, f64_neg(b));
}

fn knuth_error(a: vec2<u32>, b: vec2<u32>, s: vec2<u32>) -> vec2<u32> {
    let z = ieee_sub(s, a);
    return ieee_add(ieee_sub(a, ieee_sub(s, z)), ieee_sub(b, z));
}

fn two_sum_bits(a: vec2<u32>, b: vec2<u32>) -> Pair {
    if (is_nan_bits(a) || is_nan_bits(b) || is_inf_bits(a) || is_inf_bits(b)) {
        let s = ieee_add(a, b);
        return Pair(s, knuth_error(a, b, s));
    }
    var state = State();
    add_bits(&state, a);
    add_bits(&state, b);
    let s = finalize(&state);
    if (is_nonfinite(s)) {
        return Pair(s, knuth_error(a, b, s));
    }
    add_bits(&state, f64_neg(s));
    let err = finalize(&state);
    return Pair(s, err);
}

fn fadd_bits(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    if (is_nan_bits(a) || is_nan_bits(b) || is_inf_bits(a) || is_inf_bits(b)) {
        return ieee_add(a, b);
    }
    return two_sum_bits(a, b).s;
}

fn sum2_add(sum: vec2<u32>, comp: vec2<u32>, x: vec2<u32>) -> Pair {
    let ts = two_sum_bits(sum, x);
    return Pair(ts.s, fadd_bits(comp, ts.e));
}

fn sum2_value(sum: vec2<u32>, comp: vec2<u32>) -> vec2<u32> {
    return fadd_bits(sum, comp);
}

fn sum2_merge(as_: vec2<u32>, ac: vec2<u32>, bs: vec2<u32>, bc: vec2<u32>) -> Pair {
    let ts = two_sum_bits(as_, bs);
    return Pair(ts.s, fadd_bits(ac, fadd_bits(ts.e, bc)));
}

@group(0) @binding(0) var<storage, read> xs: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read_write> outp: array<u32>;

fn store_pair(bits: vec2<u32>) {
    outp[0] = bits.x;
    outp[1] = bits.y;
}

@compute @workgroup_size(1)
fn repro_sum() {
    let n = arrayLength(&xs);
    var state = State();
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

// One sequential sum2 chain. The 16-wide merge tree inlined a 67-limb
// accumulator at every node, and SwiftShader's pipeline compile dropped the
// Dawn instance ("A valid external Instance reference no longer exists").
@compute @workgroup_size(1)
fn sum2() {
    let n = arrayLength(&xs);
    let zero = vec2<u32>(0u, 0u);
    if (n == 0u) {
        outp[0] = 0u;
        outp[1] = 0u;
        return;
    }
    var sum = zero;
    var comp = zero;
    for (var i = 0u; i < n; i = i + 1u) {
        let nxt = sum2_add(sum, comp, xs[i]);
        sum = nxt.s;
        comp = nxt.e;
    }
    store_pair(sum2_value(sum, comp));
}

// Four workgroups of four lanes. Fill, merge, and tail are separate entry
// points so each one inlines a single 67-limb accumulator. One entry that
// inlines both the add and the merge drops the Dawn instance.
// The host dispatches four workgroups of fill, then one merge, then one tail.
// Lengths below 8 stay on sum2.
// Lane i lives at u32 index 16 + 4*i: sum, then compensation.

fn lane_at(lane: u32) -> u32 {
    return 16u + lane * 4u;
}

fn load_u2(at: u32) -> vec2<u32> {
    return vec2<u32>(outp[at], outp[at + 1u]);
}

fn store_u2(at: u32, bits: vec2<u32>) {
    outp[at] = bits.x;
    outp[at + 1u] = bits.y;
}

fn sum2_base(n: u32) -> u32 {
    if (n >= 16u) {
        var base = (n >> 4u) * 16u;
        if ((n & 15u) >= 8u) {
            base = base + 8u;
        }
        return base;
    }
    if (n >= 8u) {
        return 8u;
    }
    return 0u;
}

@compute @workgroup_size(4)
fn sum2_par_fill(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let lane = wid.x * 4u + lid.x;
    if (lane >= 16u) {
        return;
    }
    let n = arrayLength(&xs);
    let wide = n >= 16u;
    let blocks = n >> 4u;
    var trips = 0u;
    if (wide) {
        trips = blocks;
        if ((n & 15u) >= 8u) {
            trips = trips + 1u;
        }
    } else if (n >= 8u) {
        trips = 1u;
    }
    var sum = vec2<u32>(0u, 0u);
    var comp = vec2<u32>(0u, 0u);
    for (var job = 0u; job < trips; job = job + 1u) {
        var take = false;
        var index = lane;
        if (!wide) {
            take = lane < 8u;
        } else if (job < blocks) {
            take = true;
            index = job * 16u + lane;
        } else {
            take = lane < 8u;
            index = blocks * 16u + lane;
        }
        if (take) {
            let nxt = sum2_add(sum, comp, xs[index]);
            sum = nxt.s;
            comp = nxt.e;
        }
    }
    if (n >= 8u) {
        let at = lane_at(lane);
        store_u2(at, sum);
        store_u2(at + 2u, comp);
    }
}

@compute @workgroup_size(1)
fn sum2_par_merge() {
    let n = arrayLength(&xs);
    var span = 4u;
    var merges = 7u;
    if (n >= 16u) {
        span = 8u;
        merges = 15u;
    }
    var k = 0u;
    for (var m = 0u; m < merges; m = m + 1u) {
        let dest = lane_at(k);
        let src = lane_at(k + span);
        let merged = sum2_merge(
            load_u2(dest),
            load_u2(dest + 2u),
            load_u2(src),
            load_u2(src + 2u),
        );
        store_u2(dest, merged.s);
        store_u2(dest + 2u, merged.e);
        k = k + 1u;
        if (k == span) {
            span = span >> 1u;
            k = 0u;
        }
    }
}

@compute @workgroup_size(1)
fn sum2_par_tail() {
    let n = arrayLength(&xs);
    let top = lane_at(0u);
    var acc_s = load_u2(top);
    var acc_c = load_u2(top + 2u);
    let start = sum2_base(n);
    for (var i = start; i < n; i = i + 1u) {
        let nxt = sum2_add(acc_s, acc_c, xs[i]);
        acc_s = nxt.s;
        acc_c = nxt.e;
    }
    store_pair(sum2_value(acc_s, acc_c));
}
