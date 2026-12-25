// IEEE-754 binary64 add, mul, div, and fma, then the dot2 / erfcx kernels.
// WGSL has no f64. The limb code matches the host operations those kernels use.
// dot2_lanes is the canonical 16-lane product, one workgroup per lane.
// erfcx stays on the interpreter so each arithmetic step has one call site.

struct Wide {
    w: array<u32, 8>,
}

struct Pair {
    s: vec2<u32>,
    e: vec2<u32>,
}

struct Parts {
    sign: u32,
    exp: i32,
    mlo: u32,
    mhi: u32,
}

const POS_INF: vec2<u32> = vec2<u32>(0u, 0x7ff00000u);
const NEG_INF: vec2<u32> = vec2<u32>(0u, 0xfff00000u);
const NEG_QNAN: vec2<u32> = vec2<u32>(0u, 0xfff80000u);
const F64_OP_ADD: u32 = 1u;
const F64_OP_SUB: u32 = 2u;
const F64_OP_MUL: u32 = 3u;
const F64_OP_FMA: u32 = 4u;
const F64_OP_NEG: u32 = 5u;
const F64_ZERO: vec2<u32> = vec2<u32>(0u, 0u);
const F64_ONE: vec2<u32> = vec2<u32>(0u, 0x3ff00000u);
const F64_TWO: vec2<u32> = vec2<u32>(0u, 0x40000000u);
const F64_THREE: vec2<u32> = vec2<u32>(0u, 0x40080000u);
const F64_HALF: vec2<u32> = vec2<u32>(0u, 0x3fe00000u);
const F64_TEN: vec2<u32> = vec2<u32>(0u, 0x40240000u);
const F64_SIX5: vec2<u32> = vec2<u32>(0u, 0x401a0000u);
const F64_E15: vec2<u32> = vec2<u32>(0x26340000u, 0x430c6bf5u);
const F64_E162: vec2<u32> = vec2<u32>(0xbd3f7d78u, 0x6191c835u);
const THRESH: vec2<u32> = vec2<u32>(0xd2e063cfu, 0x403aa0f4u);
const INV_SQRT_PI_HI: vec2<u32> = vec2<u32>(0x50429b6du, 0x3fe20dd7u);
const INV_SQRT_PI_LO: vec2<u32> = vec2<u32>(0x914fed80u, 0x3c61ae3au);
const INV_LN2_32: vec2<u32> = vec2<u32>(0x652b82feu, 0x40471547u);
const LN2_32_HI: vec2<u32> = vec2<u32>(0xff000000u, 0x3f962e42u);
const LN2_32_LO: vec2<u32> = vec2<u32>(0x2a1b0e26u, 0xbd771843u);
const LN2_32_LO2: vec2<u32> = vec2<u32>(0x42542fc3u, 0xba09ff03u);
const MAGIC: vec2<u32> = vec2<u32>(0x00000000u, 0x43380000u);

const EXP_POLY6 = array<vec2<u32>, 5>(
    vec2<u32>(0x00000000u, 0x3fe00000u),
    vec2<u32>(0x5554afd0u, 0x3fc55555u),
    vec2<u32>(0x555534c2u, 0x3fa55555u),
    vec2<u32>(0x6a7aa42du, 0x3f811115u),
    vec2<u32>(0x8ee77865u, 0x3f56c16fu)
);
const SERIES = array<vec2<u32>, 16>(
    vec2<u32>(0x00000000u, 0x3ff80000u),
    vec2<u32>(0x00000000u, 0x400e0000u),
    vec2<u32>(0x00000000u, 0x402a4000u),
    vec2<u32>(0x00000000u, 0x404d8800u),
    vec2<u32>(0x00000000u, 0x40744d80u),
    vec2<u32>(0x00000000u, 0x40a07ef8u),
    vec2<u32>(0x00000000u, 0x40ceee11u),
    vec2<u32>(0x08000000u, 0x41006e79u),
    vec2<u32>(0xb9800000u, 0x4133832fu),
    vec2<u32>(0xa3780000u, 0x41699c2eu),
    vec2<u32>(0x857e4000u, 0x41a26841u),
    vec2<u32>(0x60954400u, 0x41dcc2e6u),
    vec2<u32>(0x617df160u, 0x42184472u),
    vec2<u32>(0xa85a22bfu, 0x4255fe07u),
    vec2<u32>(0x6b1751a9u, 0x42954e17u),
    vec2<u32>(0x26700c36u, 0x42d5f888u)
);
const EXP2_HI = array<vec2<u32>, 32>(
    vec2<u32>(0x00000000u, 0x3ff00000u),
    vec2<u32>(0xd3158574u, 0x3ff059b0u),
    vec2<u32>(0x6cf9890fu, 0x3ff0b558u),
    vec2<u32>(0xd0125b51u, 0x3ff11301u),
    vec2<u32>(0x3c7d517bu, 0x3ff172b8u),
    vec2<u32>(0x3168b9aau, 0x3ff1d487u),
    vec2<u32>(0x6e756238u, 0x3ff2387au),
    vec2<u32>(0xf51fdee1u, 0x3ff29e9du),
    vec2<u32>(0x0a31b715u, 0x3ff306feu),
    vec2<u32>(0x373aa9cbu, 0x3ff371a7u),
    vec2<u32>(0x4c123422u, 0x3ff3dea6u),
    vec2<u32>(0x6061892du, 0x3ff44e08u),
    vec2<u32>(0xd5362a27u, 0x3ff4bfdau),
    vec2<u32>(0x569d4f82u, 0x3ff5342bu),
    vec2<u32>(0xdd485429u, 0x3ff5ab07u),
    vec2<u32>(0xb03a5585u, 0x3ff6247eu),
    vec2<u32>(0x667f3bcdu, 0x3ff6a09eu),
    vec2<u32>(0xe8ec5f74u, 0x3ff71f75u),
    vec2<u32>(0x73eb0187u, 0x3ff7a114u),
    vec2<u32>(0x994cce13u, 0x3ff82589u),
    vec2<u32>(0x422aa0dbu, 0x3ff8ace5u),
    vec2<u32>(0xb0cdc5e5u, 0x3ff93737u),
    vec2<u32>(0x82a3f090u, 0x3ff9c491u),
    vec2<u32>(0xb23e255du, 0x3ffa5503u),
    vec2<u32>(0x995ad3adu, 0x3ffae89fu),
    vec2<u32>(0xf2fb5e47u, 0x3ffb7f76u),
    vec2<u32>(0xdd85529cu, 0x3ffc199bu),
    vec2<u32>(0xdcef9069u, 0x3ffcb720u),
    vec2<u32>(0xdcfba487u, 0x3ffd5818u),
    vec2<u32>(0x337b9b5fu, 0x3ffdfc97u),
    vec2<u32>(0xa2a490dau, 0x3ffea4afu),
    vec2<u32>(0x5b6e4540u, 0x3fff5076u)
);
const EXP2_LO = array<vec2<u32>, 32>(
    vec2<u32>(0x00000000u, 0x00000000u),
    vec2<u32>(0xa475b465u, 0x3c8d73e2u),
    vec2<u32>(0x4adc610bu, 0x3c98a62eu),
    vec2<u32>(0x39449b3au, 0xbc96c510u),
    vec2<u32>(0xb9d78a76u, 0xbc819041u),
    vec2<u32>(0x00a2643cu, 0x3c9e016eu),
    vec2<u32>(0xb6c70573u, 0x3c99b07eu),
    vec2<u32>(0xafad1255u, 0x3c8612e8u),
    vec2<u32>(0xd23182e4u, 0x3c86f46au),
    vec2<u32>(0xbf42eae2u, 0xbc963aeau),
    vec2<u32>(0x11f09ebcu, 0x3c8ada09u),
    vec2<u32>(0x04ef80d0u, 0x3c489b7au),
    vec2<u32>(0xafec42e2u, 0x3c7d4397u),
    vec2<u32>(0x1db13cadu, 0xbc807abeu),
    vec2<u32>(0x054647adu, 0x3c96324cu),
    vec2<u32>(0x7e40b497u, 0xbc9383c1u),
    vec2<u32>(0x13b26456u, 0xbc9bdd34u),
    vec2<u32>(0x86887a99u, 0xbc816e47u),
    vec2<u32>(0xee04992fu, 0xbc841577u),
    vec2<u32>(0xd41532d8u, 0xbc9d4c1du),
    vec2<u32>(0x56864b27u, 0x3c96e9f1u),
    vec2<u32>(0x81b57ebcu, 0xbc675fc7u),
    vec2<u32>(0xb071f2beu, 0x3c7c7c46u),
    vec2<u32>(0xdb8d41e1u, 0xbc9d2f6eu),
    vec2<u32>(0x345dcc81u, 0x3c97a1cdu),
    vec2<u32>(0x7e54ac3bu, 0xbc75584fu),
    vec2<u32>(0x895048ddu, 0x3c811065u),
    vec2<u32>(0xd1e949dbu, 0x3c7503cbu),
    vec2<u32>(0xd75b3707u, 0x3c82ed02u),
    vec2<u32>(0x4f184b5cu, 0xbc91a5cdu),
    vec2<u32>(0x179c2893u, 0xbc9e9c23u),
    vec2<u32>(0x2dd8a18bu, 0x3c99d3e1u)
);
const ERFCX_P_HI = array<vec2<u32>, 12>(
    vec2<u32>(0xddd9f5e2u, 0x3ff12f21u),
    vec2<u32>(0x7808ec33u, 0xbfd4d78eu),
    vec2<u32>(0x8cacad4eu, 0x3ff01ad7u),
    vec2<u32>(0x836b20f0u, 0xbfd0e2cfu),
    vec2<u32>(0x102b62eau, 0x3fd792c8u),
    vec2<u32>(0xdd900327u, 0xbfb6284fu),
    vec2<u32>(0x61b3b644u, 0x3fafd2bau),
    vec2<u32>(0x5dffbefdu, 0xbf892753u),
    vec2<u32>(0x9b38742au, 0x3f71ba2au),
    vec2<u32>(0x3867811bu, 0xbf43b729u),
    vec2<u32>(0x3cec3c8au, 0x3f15520eu),
    vec2<u32>(0xc0dd9f43u, 0xbed27584u)
);
const ERFCX_P_LO = array<vec2<u32>, 12>(
    vec2<u32>(0x15856590u, 0xbc9961e6u),
    vec2<u32>(0x7804faf4u, 0x3c7ab885u),
    vec2<u32>(0x8c79845eu, 0x3c75038fu),
    vec2<u32>(0xc9a71b03u, 0x3c7dfad3u),
    vec2<u32>(0xd36e93fdu, 0x3c7bd21eu),
    vec2<u32>(0x38450620u, 0x3c574a3cu),
    vec2<u32>(0xe199be6cu, 0x3c4249b7u),
    vec2<u32>(0xfc1c9743u, 0x3c1a9e56u),
    vec2<u32>(0xf5aea768u, 0xbc18d74cu),
    vec2<u32>(0x73da0e50u, 0xbbe60257u),
    vec2<u32>(0xbdb44062u, 0xbb4fa54bu),
    vec2<u32>(0xa481a6e9u, 0x3b535401u)
);
const ERFCX_Q_HI = array<vec2<u32>, 12>(
    vec2<u32>(0x00000000u, 0x3ff00000u),
    vec2<u32>(0x061778f4u, 0x3fe09e27u),
    vec2<u32>(0x3ed58f60u, 0x3fea12a8u),
    vec2<u32>(0x9a2eefdcu, 0x3fdb678du),
    vec2<u32>(0xfd5bc5e3u, 0x3fd2514du),
    vec2<u32>(0xc346e6a0u, 0x3fbf4a20u),
    vec2<u32>(0x9d51fdc8u, 0x3fa8bcffu),
    vec2<u32>(0xb2525157u, 0x3f8d59fcu),
    vec2<u32>(0xb166c76fu, 0x3f6be0a4u),
    vec2<u32>(0x2196a818u, 0x3f43095fu),
    vec2<u32>(0x94a59aa7u, 0x3f111800u),
    vec2<u32>(0xcb96c8e3u, 0x3ecdfbc5u)
);
const ERFCX_Q_LO = array<vec2<u32>, 12>(
    vec2<u32>(0x00000000u, 0x00000000u),
    vec2<u32>(0x715ea291u, 0x3c87211cu),
    vec2<u32>(0x6f96f280u, 0xbc8a07b6u),
    vec2<u32>(0xa1beab4cu, 0xbc7f36e4u),
    vec2<u32>(0x2f7b96adu, 0xbc51fb22u),
    vec2<u32>(0x33e8f723u, 0xbc5589dbu),
    vec2<u32>(0x3df47a2au, 0xbc3f545fu),
    vec2<u32>(0xcdb90742u, 0xbc06f261u),
    vec2<u32>(0xd12647aeu, 0xbc00eadfu),
    vec2<u32>(0xc12343deu, 0xbbdc8610u),
    vec2<u32>(0xa45d3d18u, 0x3baac5dbu),
    vec2<u32>(0x7b276f5du, 0xbb0cf2b0u)
);


fn msb32(x: u32) -> u32 {
    var v = x;
    var n = 0u;
    if (v > 0xffffu) { v = v >> 16u; n = n + 16u; }
    if (v > 0xffu) { v = v >> 8u; n = n + 8u; }
    if (v > 0xfu) { v = v >> 4u; n = n + 4u; }
    if (v > 0x3u) { v = v >> 2u; n = n + 2u; }
    if (v > 0x1u) { n = n + 1u; }
    return n;
}

fn wide_zero() -> Wide {
    var w = Wide();
    return w;
}

fn wide_is_zero(a: Wide) -> bool {
    for (var i = 0u; i < 8u; i = i + 1u) {
        if (a.w[i] != 0u) { return false; }
    }
    return true;
}

fn wide_top(a: Wide) -> i32 {
    for (var i = 7; i >= 0; i = i - 1) {
        let word = a.w[u32(i)];
        if (word != 0u) { return i * 32 + i32(msb32(word)); }
    }
    return -1;
}

fn wide_mant(lo: u32, hi: u32) -> Wide {
    var w = Wide();
    w.w[0] = lo;
    w.w[1] = hi;
    return w;
}

fn wide_shl(a: Wide, n: u32) -> Wide {
    if (n == 0u) { return a; }
    if (n >= 256u) { return wide_zero(); }
    let words = n >> 5u;
    let bits = n & 31u;
    var out = Wide();
    for (var i = 0; i < 8; i = i + 1) {
        let src = i - i32(words);
        if (src >= 0) {
            var val = a.w[u32(src)];
            if (bits != 0u) {
                val = val << bits;
                if (src > 0) {
                    val = val | (a.w[u32(src - 1)] >> (32u - bits));
                }
            }
            out.w[u32(i)] = val;
        }
    }
    return out;
}

fn wide_shr(a: Wide, n: u32) -> Wide {
    if (n == 0u) { return a; }
    if (n >= 256u) { return wide_zero(); }
    let words = n >> 5u;
    let bits = n & 31u;
    var out = Wide();
    for (var i = 0; i < 8; i = i + 1) {
        let src = i + i32(words);
        if (src < 8) {
            var val = a.w[u32(src)];
            if (bits != 0u) {
                val = val >> bits;
                if (src + 1 < 8) {
                    val = val | (a.w[u32(src + 1)] << (32u - bits));
                }
            }
            out.w[u32(i)] = val;
        }
    }
    return out;
}

fn wide_bit(a: Wide, index: i32) -> u32 {
    if (index < 0 || index >= 256) { return 0u; }
    return (a.w[u32(index) >> 5u] >> (u32(index) & 31u)) & 1u;
}

fn sticky_below(a: Wide, index: i32, extra: bool) -> bool {
    if (index <= 0) { return extra; }
    let full = u32(index) >> 5u;
    let rem = u32(index) & 31u;
    for (var i = 0u; i < full; i = i + 1u) {
        if (a.w[i] != 0u) { return true; }
    }
    if (rem != 0u && (a.w[full] & ((1u << rem) - 1u)) != 0u) { return true; }
    return extra;
}

fn wide_set_bit(a: Wide, bit: i32) -> Wide {
    var out = a;
    let limb = u32(bit) >> 5u;
    out.w[limb] = out.w[limb] | (1u << (u32(bit) & 31u));
    return out;
}

fn wide_eq(a: Wide, b: Wide) -> bool {
    for (var i = 0u; i < 8u; i = i + 1u) {
        if (a.w[i] != b.w[i]) { return false; }
    }
    return true;
}

fn wide_ge(a: Wide, b: Wide) -> bool {
    for (var i = 7; i >= 0; i = i - 1) {
        let aa = a.w[u32(i)];
        let bb = b.w[u32(i)];
        if (aa != bb) { return aa > bb; }
    }
    return true;
}

fn wide_add(a: Wide, b: Wide) -> Wide {
    var out = Wide();
    var carry = 0u;
    for (var i = 0u; i < 8u; i = i + 1u) {
        let sum = a.w[i] + b.w[i];
        let c1 = select(0u, 1u, sum < a.w[i]);
        let sum2 = sum + carry;
        let c2 = select(0u, 1u, sum2 < sum);
        out.w[i] = sum2;
        carry = c1 + c2;
    }
    return out;
}

fn wide_sub(a: Wide, b: Wide) -> Wide {
    var out = Wide();
    var borrow = 0u;
    for (var i = 0u; i < 8u; i = i + 1u) {
        let aa = a.w[i];
        let bb = b.w[i];
        let t = aa - borrow;
        let b1 = select(0u, 1u, aa < borrow);
        let d = t - bb;
        let b2 = select(0u, 1u, t < bb);
        out.w[i] = d;
        borrow = b1 | b2;
    }
    return out;
}

fn u64_add1(a: vec2<u32>) -> vec2<u32> {
    let lo = a.x + 1u;
    return vec2<u32>(lo, a.y + select(0u, 1u, lo == 0u));
}

fn u64_sub1(a: vec2<u32>) -> vec2<u32> {
    let borrow = select(0u, 1u, a.x == 0u);
    return vec2<u32>(a.x - 1u, a.y - borrow);
}

fn u64_shl(a: vec2<u32>, n: u32) -> vec2<u32> {
    if (n == 0u) { return a; }
    if (n >= 64u) { return vec2<u32>(0u, 0u); }
    if (n < 32u) {
        return vec2<u32>(a.x << n, (a.y << n) | (a.x >> (32u - n)));
    }
    return vec2<u32>(0u, a.x << (n - 32u));
}

fn u64_shr(a: vec2<u32>, n: u32) -> vec2<u32> {
    if (n == 0u) { return a; }
    if (n >= 64u) { return vec2<u32>(0u, 0u); }
    if (n < 32u) {
        return vec2<u32>((a.x >> n) | (a.y << (32u - n)), a.y >> n);
    }
    return vec2<u32>(a.y >> (n - 32u), 0u);
}

fn u64_top(a: vec2<u32>) -> i32 {
    if (a.y != 0u) { return 32 + i32(msb32(a.y)); }
    if (a.x != 0u) { return i32(msb32(a.x)); }
    return -1;
}

fn u64_ge(a: vec2<u32>, b: vec2<u32>) -> bool {
    if (a.y != b.y) { return a.y > b.y; }
    return a.x >= b.x;
}

fn u64_sub(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let borrow = select(0u, 1u, a.x < b.x);
    return vec2<u32>(a.x - b.x, a.y - b.y - borrow);
}

fn wide_from_u64(a: vec2<u32>) -> Wide {
    return wide_mant(a.x, a.y);
}

fn wide_low64(a: Wide) -> vec2<u32> {
    return vec2<u32>(a.w[0], a.w[1]);
}

fn shift_mag(a: Wide, ulp: i32) -> Wide {
    if (ulp > 0) { return wide_shr(a, u32(ulp)); }
    if (ulp < 0) { return wide_shl(a, u32(-ulp)); }
    return a;
}

fn is_nan(v: vec2<u32>) -> bool {
    return (v.y & 0x7ff00000u) == 0x7ff00000u && ((v.y & 0xfffffu) != 0u || v.x != 0u);
}

fn is_inf(v: vec2<u32>) -> bool {
    return (v.y & 0x7fffffffu) == 0x7ff00000u && v.x == 0u;
}

fn is_zero(v: vec2<u32>) -> bool {
    return (v.y & 0x7fffffffu) == 0u && v.x == 0u;
}

fn quiet(v: vec2<u32>) -> vec2<u32> {
    return vec2<u32>(v.x, v.y | 0x00080000u);
}

fn f64_neg(v: vec2<u32>) -> vec2<u32> {
    return vec2<u32>(v.x, v.y ^ 0x80000000u);
}

fn f64_lt(a: vec2<u32>, b: vec2<u32>) -> bool {
    let asg = a.y >> 31u;
    let bsg = b.y >> 31u;
    if (asg != bsg) {
        if (is_zero(a) && is_zero(b)) { return false; }
        return asg == 1u;
    }
    if (asg == 0u) {
        return a.y < b.y || (a.y == b.y && a.x < b.x);
    }
    return b.y < a.y || (b.y == a.y && b.x < a.x);
}

fn parts_of(u: vec2<u32>) -> Parts {
    let sign = u.y >> 31u;
    let exp = (u.y >> 20u) & 0x7ffu;
    let frac_hi = u.y & 0xfffffu;
    if (exp == 0u) {
        return Parts(sign, -1074, u.x, frac_hi);
    }
    return Parts(sign, i32(exp) - 1023 - 52, u.x, frac_hi | 0x00100000u);
}

fn round_pack(sign: u32, exp_in: i32, mag_in: Wide, sticky_in: bool) -> vec2<u32> {
    var exp_lsb = exp_in;
    var mag = mag_in;
    var sticky = sticky_in;
    for (var guard = 0; guard < 3; guard = guard + 1) {
        if (wide_is_zero(mag)) {
            return vec2<u32>(0u, sign << 31u);
        }
        let top = wide_top(mag);
        let exp_unb = exp_lsb + top;
        var ulp = 0;
        if (exp_unb >= -1022) {
            ulp = top - 52;
        } else {
            ulp = -1074 - exp_lsb;
        }
        if (ulp >= top + 1) {
            let half_bit = ulp - 1;
            if (half_bit < 0) { return vec2<u32>(0u, sign << 31u); }
            let half = wide_set_bit(wide_zero(), half_bit);
            let gt = !wide_ge(half, mag);
            if (gt || (wide_eq(mag, half) && sticky)) {
                return vec2<u32>(1u, sign << 31u);
            }
            return vec2<u32>(0u, sign << 31u);
        }
        var keep = wide_low64(shift_mag(mag, ulp));
        if (ulp > 0) {
            let round_bit = wide_bit(mag, ulp - 1) == 1u;
            let below = sticky_below(mag, ulp - 1, sticky);
            if (round_bit && (below || (keep.x & 1u) == 1u)) {
                keep = u64_add1(keep);
            }
        }
        if (keep.x == 0u && keep.y == 0u) {
            return vec2<u32>(0u, sign << 31u);
        }
        let new_top = u64_top(keep);
        if (exp_unb >= -1022) {
            var eu = exp_unb;
            let grew = new_top - 52;
            if (grew > 0) {
                keep = u64_shr(keep, u32(grew));
                eu = eu + grew;
            }
            if (eu > 1023) {
                return vec2<u32>(0u, (sign << 31u) | 0x7ff00000u);
            }
            if (eu < -1022) {
                mag = wide_from_u64(keep);
                exp_lsb = eu - 52;
                sticky = false;
                continue;
            }
            return vec2<u32>(keep.x, (sign << 31u) | (u32(eu + 1023) << 20u) | (keep.y & 0xfffffu));
        }
        if (u64_ge(keep, vec2<u32>(0u, 0x00100000u))) {
            let grew2 = u64_top(keep) - 52;
            return vec2<u32>(0u, (sign << 31u) | (u32(1 + grew2) << 20u));
        }
        return vec2<u32>(keep.x, (sign << 31u) | (keep.y & 0xfffffu));
    }
    return NEG_QNAN;
}

fn f64_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    if (is_nan(a)) { return quiet(a); }
    if (is_nan(b)) { return quiet(b); }
    if (is_inf(a) || is_inf(b)) {
        if (is_inf(a) && is_inf(b) && ((a.y ^ b.y) >> 31u) == 1u) { return NEG_QNAN; }
        if (is_inf(a)) { return a; }
        return b;
    }
    if (is_zero(a) && is_zero(b)) {
        if ((a.y >> 31u) == 1u && (b.y >> 31u) == 1u) { return vec2<u32>(0u, 0x80000000u); }
        return F64_ZERO;
    }
    if (is_zero(a)) { return b; }
    if (is_zero(b)) { return a; }
    var pa = parts_of(a);
    var pb = parts_of(b);
    var abits = a;
    if (pa.exp < pb.exp) {
        let tp = pa;
        pa = pb;
        pb = tp;
        abits = b;
    }
    let shift = pa.exp - pb.exp;
    if (shift >= 54) { return abits; }
    let av = wide_shl(wide_mant(pa.mlo, pa.mhi), u32(shift));
    let bv = wide_mant(pb.mlo, pb.mhi);
    if (pa.sign == pb.sign) {
        return round_pack(pa.sign, pb.exp, wide_add(av, bv), false);
    }
    if (wide_ge(av, bv)) {
        let mag = wide_sub(av, bv);
        if (wide_is_zero(mag)) { return F64_ZERO; }
        return round_pack(pa.sign, pb.exp, mag, false);
    }
    return round_pack(pb.sign, pb.exp, wide_sub(bv, av), false);
}

fn f64_sub(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    if (is_nan(a)) { return quiet(a); }
    if (is_nan(b)) { return quiet(b); }
    return f64_add(a, f64_neg(b));
}

fn mul53(alo: u32, ahi: u32, blo: u32, bhi: u32) -> Wide {
    // 16-bit schoolbook on the two 32-bit halves. ahi and bhi hold at most 21 bits.
    let a0 = alo & 0xffffu;
    let a1 = alo >> 16u;
    let a2 = ahi & 0xffffu;
    let a3 = ahi >> 16u;
    let b0 = blo & 0xffffu;
    let b1 = blo >> 16u;
    let b2 = bhi & 0xffffu;
    let b3 = bhi >> 16u;
    var out = Wide();
    // Accumulate 16-bit partial products into 8 limbs of 32, via a 16-slot scratch in the limbs.
    // p[i+j] += ai * bj, with carry.
    var slot = array<u32, 8>();
    let av = array<u32, 4>(a0, a1, a2, a3);
    let bv = array<u32, 4>(b0, b1, b2, b3);
    for (var i = 0u; i < 4u; i = i + 1u) {
        var carry = 0u;
        for (var j = 0u; j < 4u; j = j + 1u) {
            let idx = i + j;
            let prod = av[i] * bv[j];
            let sum = slot[idx] + (prod & 0xffffu) + carry;
            slot[idx] = sum & 0xffffu;
            carry = (prod >> 16u) + (sum >> 16u);
        }
        slot[i + 4u] = slot[i + 4u] + carry;
    }
    for (var fold = 0u; fold < 7u; fold = fold + 1u) {
        slot[fold + 1u] = slot[fold + 1u] + (slot[fold] >> 16u);
        slot[fold] = slot[fold] & 0xffffu;
    }
    // Pack 16-bit slots into 32-bit limbs.
    for (var k = 0u; k < 4u; k = k + 1u) {
        out.w[k] = slot[k * 2u] | (slot[k * 2u + 1u] << 16u);
    }
    return out;
}

fn f64_mul(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    if (is_nan(a)) { return quiet(a); }
    if (is_nan(b)) { return quiet(b); }
    let sign = (a.y ^ b.y) >> 31u;
    if (is_inf(a) || is_inf(b)) {
        if (is_zero(a) || is_zero(b)) { return NEG_QNAN; }
        return vec2<u32>(0u, (sign << 31u) | 0x7ff00000u);
    }
    if (is_zero(a) || is_zero(b)) { return vec2<u32>(0u, sign << 31u); }
    let pa = parts_of(a);
    let pb = parts_of(b);
    return round_pack(sign, pa.exp + pb.exp, mul53(pa.mlo, pa.mhi, pb.mlo, pb.mhi), false);
}

fn f64_div(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    if (is_nan(a)) { return quiet(a); }
    if (is_nan(b)) { return quiet(b); }
    let sign = (a.y ^ b.y) >> 31u;
    if (is_inf(a)) {
        if (is_inf(b)) { return NEG_QNAN; }
        return vec2<u32>(0u, (sign << 31u) | 0x7ff00000u);
    }
    if (is_inf(b)) { return vec2<u32>(0u, sign << 31u); }
    if (is_zero(b)) {
        if (is_zero(a)) { return NEG_QNAN; }
        return vec2<u32>(0u, (sign << 31u) | 0x7ff00000u);
    }
    if (is_zero(a)) { return vec2<u32>(0u, sign << 31u); }
    let pa = parts_of(a);
    let pb = parts_of(b);
    let mb = vec2<u32>(pb.mlo, pb.mhi);
    var rem = vec2<u32>(0u, 0u);
    var q = Wide();
    for (var bit = 180; bit >= 0; bit = bit - 1) {
        var incoming = 0u;
        if (bit >= 128) {
            let src = bit - 128;
            if (src < 32) { incoming = (pa.mlo >> u32(src)) & 1u; }
            else { incoming = (pa.mhi >> u32(src - 32)) & 1u; }
        }
        let new_lo = (rem.x << 1u) | incoming;
        let new_hi = (rem.y << 1u) | (rem.x >> 31u);
        rem = vec2<u32>(new_lo, new_hi);
        if (u64_ge(rem, mb)) {
            rem = u64_sub(rem, mb);
            q = wide_set_bit(q, bit);
        }
    }
    let sticky = rem.x != 0u || rem.y != 0u;
    return round_pack(sign, pa.exp - pb.exp - 128, q, sticky);
}

fn f64_fma(a: vec2<u32>, b: vec2<u32>, c: vec2<u32>) -> vec2<u32> {
    if (is_nan(b)) { return quiet(b); }
    if (is_nan(a)) { return quiet(a); }
    if (is_nan(c)) { return quiet(c); }
    let sign_p = (a.y ^ b.y) >> 31u;
    if ((is_inf(a) || is_inf(b)) && (is_zero(a) || is_zero(b))) { return NEG_QNAN; }
    if ((is_inf(a) || is_inf(b)) && is_inf(c)) {
        if ((c.y >> 31u) != sign_p) { return NEG_QNAN; }
        return vec2<u32>(0u, (sign_p << 31u) | 0x7ff00000u);
    }
    if (is_inf(a) || is_inf(b)) { return vec2<u32>(0u, (sign_p << 31u) | 0x7ff00000u); }
    if (is_inf(c)) { return c; }
    if (is_zero(a) || is_zero(b)) {
        if (is_zero(c)) {
            if (sign_p == 1u && (c.y >> 31u) == 1u) { return vec2<u32>(0u, 0x80000000u); }
            return F64_ZERO;
        }
        return c;
    }
    let pa = parts_of(a);
    let pb = parts_of(b);
    let prod = mul53(pa.mlo, pa.mhi, pb.mlo, pb.mhi);
    let exp_p = pa.exp + pb.exp;
    if (is_zero(c)) { return round_pack(sign_p, exp_p, prod, false); }
    let pc = parts_of(c);
    let cmag = wide_mant(pc.mlo, pc.mhi);
    let top_p = exp_p + wide_top(prod);
    let top_c = pc.exp + wide_top(cmag);
    var top = top_p;
    if (top_c > top) { top = top_c; }
    let window = top - 250;
    let sp = exp_p - window;
    let sc = pc.exp - window;
    var pv = Wide();
    var cv = Wide();
    if (sp >= 0) { pv = wide_shl(prod, u32(sp)); } else { pv = wide_shr(prod, u32(-sp)); }
    if (sc >= 0) { cv = wide_shl(cmag, u32(sc)); } else { cv = wide_shr(cmag, u32(-sc)); }
    if (sign_p == pc.sign) {
        let sum = wide_add(pv, cv);
        if (wide_is_zero(sum)) { return F64_ZERO; }
        return round_pack(sign_p, window, sum, false);
    }
    if (wide_ge(pv, cv)) {
        let mag = wide_sub(pv, cv);
        if (wide_is_zero(mag)) { return F64_ZERO; }
        return round_pack(sign_p, window, mag, false);
    }
    let mag = wide_sub(cv, pv);
    if (wide_is_zero(mag)) { return F64_ZERO; }
    return round_pack(pc.sign, window, mag, false);
}


// The dot2 and erfcx programs below are a bytecode loop. Each soft-float
// operation has one call site, so the pipeline is not a copy of the operation
// at every arithmetic step.

fn fast_two_sum(a: vec2<u32>, b: vec2<u32>) -> Pair {
    let s = f64_add(a, b);
    return Pair(s, f64_sub(b, f64_sub(s, a)));
}

fn f64_to_i32(v: vec2<u32>) -> i32 {
    let sign = v.y >> 31u;
    let biased = i32((v.y >> 20u) & 0x7ffu);
    if (biased == 0) { return 0; }
    let e = biased - 1023;
    var sig = vec2<u32>(v.x, (v.y & 0xfffffu) | 0x00100000u);
    let sh = e - 52;
    if (sh >= 0) { sig = u64_shl(sig, u32(sh)); }
    else { sig = u64_shr(sig, u32(-sh)); }
    var n = i32(sig.x);
    if (sign == 1u) { n = -n; }
    return n;
}

fn i32_to_f64(n: i32) -> vec2<u32> {
    if (n == 0) { return F64_ZERO; }
    var sign = 0u;
    var mag = u32(n);
    if (n < 0) {
        sign = 1u;
        mag = u32(-n);
    }
    let top = i32(msb32(mag));
    let sh = 52 - top;
    var sig = vec2<u32>(mag, 0u);
    if (sh >= 0) { sig = u64_shl(sig, u32(sh)); }
    else { sig = u64_shr(sig, u32(-sh)); }
    return vec2<u32>(sig.x, (sign << 31u) | (u32(top + 1023) << 20u) | (sig.y & 0xfffffu));
}

fn pow2_normal(m: i32) -> vec2<u32> {
    return vec2<u32>(0u, u32(m + 1023) << 20u);
}

fn bit_as_f64(k: i32) -> vec2<u32> {
    if (k < 32) { return vec2<u32>(1u << u32(k), 0u); }
    return vec2<u32>(0u, 1u << u32(k - 32));
}

fn scale_pow2(hi: vec2<u32>, lo: vec2<u32>, m: i32) -> vec2<u32> {
    let ft = fast_two_sum(hi, lo);
    var s = ft.s;
    let e = ft.e;
    var u = s;
    let biased = i32((u.y >> 20u) & 0x7ffu);
    let eff = (biased - 1023) + m;
    if (eff >= -1022) {
        if (m >= -1022 && m <= 1023) { return f64_mul(s, pow2_normal(m)); }
        let half = m / 2;
        return f64_mul(f64_mul(s, pow2_normal(half)), pow2_normal(m - half));
    }
    let shift = -1022 - eff;
    if (shift == 1) {
        if ((u.x & 1u) != 0u) {
            if (f64_lt(F64_ZERO, e) || (is_zero(e) && (u.x & 2u) != 0u)) { u = u64_add1(u); }
            else { u = u64_sub1(u); }
            s = u;
        }
    } else if (shift <= 54) {
        if (!is_zero(e) && (u.x & 1u) == 0u) {
            if (f64_lt(F64_ZERO, e)) { u = u64_add1(u); }
            else { u = u64_sub1(u); }
            s = u;
        }
    } else {
        return F64_ZERO;
    }
    if (m >= -1022) { return f64_mul(s, pow2_normal(m)); }
    if (m >= -1074) { return f64_mul(s, bit_as_f64(m + 1074)); }
    return f64_mul(f64_mul(s, pow2_normal(m + 1074)), vec2<u32>(1u, 0u));
}

fn f64_gt(a: vec2<u32>, b: vec2<u32>) -> bool {
    if (is_nan(a) || is_nan(b)) { return false; }
    return f64_lt(b, a);
}

fn f64_ge(a: vec2<u32>, b: vec2<u32>) -> bool {
    if (is_nan(a) || is_nan(b)) { return false; }
    return !f64_lt(a, b);
}

@group(0) @binding(0) var<storage, read> mem: array<u32>;
@group(0) @binding(1) var<storage, read_write> outp: array<u32>;

// @f64-split
// One call to each soft-float operation.
fn f64_apply(op: u32, a: vec2<u32>, b: vec2<u32>, c: vec2<u32>) -> vec2<u32> {
    if (op == F64_OP_ADD) { return f64_add(a, b); }
    if (op == F64_OP_SUB) { return f64_sub(a, b); }
    if (op == F64_OP_MUL) { return f64_mul(a, b); }
    if (op == F64_OP_FMA) { return f64_fma(a, b, c); }
    if (op == F64_OP_NEG) { return f64_neg(a); }
    return NEG_QNAN;
}

fn mem_f64(index: u32) -> vec2<u32> {
    let base = 2u + index * 2u;
    return vec2<u32>(mem[base], mem[base + 1u]);
}

// mode 0: sixteen workgroups, one lane each. mode 1: merge, tail, and the final add.
// The programs are two_prod_fma, two_sum, and the host merge, one soft-float op per step.
@compute @workgroup_size(1)
fn dot2_lanes(@builtin(global_invocation_id) gid: vec3<u32>) {
    let mode = outp[3];
    let k = gid.x;
    let n = mem[0];
    if (mode == 0u && k >= 16u) { return; }
    if (mode == 1u && k != 0u) { return; }
    // A lane that hit the step limit left status 1. The merge keeps it.
    if (mode == 1u && outp[2] != 0u) { return; }
    var prod_op = array<u32, 11>(
        F64_OP_MUL, F64_OP_NEG, F64_OP_FMA, F64_OP_ADD, F64_OP_SUB, F64_OP_SUB,
        F64_OP_SUB, F64_OP_SUB, F64_OP_ADD, F64_OP_ADD, F64_OP_ADD
    );
    var prod_a = array<u32, 11>(2u, 4u, 2u, 0u, 7u, 7u, 0u, 4u, 10u, 12u, 1u);
    var prod_b = array<u32, 11>(3u, 0u, 3u, 4u, 0u, 8u, 9u, 8u, 11u, 6u, 13u);
    var prod_c = array<u32, 11>(0u, 0u, 5u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
    var prod_dst = array<u32, 11>(4u, 5u, 6u, 7u, 8u, 9u, 10u, 11u, 12u, 13u, 1u);
    var merge_op = array<u32, 8>(
        F64_OP_ADD, F64_OP_SUB, F64_OP_SUB, F64_OP_SUB, F64_OP_SUB, F64_OP_ADD, F64_OP_ADD, F64_OP_ADD
    );
    var merge_a = array<u32, 8>(0u, 7u, 7u, 0u, 2u, 10u, 12u, 1u);
    var merge_b = array<u32, 8>(2u, 0u, 8u, 9u, 8u, 11u, 3u, 13u);
    var merge_c = array<u32, 8>(0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
    var merge_dst = array<u32, 8>(7u, 8u, 9u, 10u, 11u, 12u, 13u, 1u);
    var reg = array<vec2<u32>, 16>();
    var ls = array<vec2<u32>, 16>();
    var lc = array<vec2<u32>, 16>();
    var a0s = F64_ZERO;
    var a0c = F64_ZERO;
    var a1s = F64_ZERO;
    var a1c = F64_ZERO;
    let full = n - (n % 16u);
    var tail = full;
    if (full + 8u <= n) { tail = full + 8u; }
    var kind = 0u;
    if (mode == 1u) {
        kind = 3u;
        for (var lane = 0u; lane < 16u; lane = lane + 1u) {
            let base = 4u + lane * 4u;
            ls[lane] = vec2<u32>(outp[base], outp[base + 1u]);
            lc[lane] = vec2<u32>(outp[base + 2u], outp[base + 3u]);
        }
    }
    var cursor = 0u;
    var step = 0u;
    var program = 0u;
    var loaded = false;
    var dest = 0u;
    var guard = 0u;
    loop {
        // Eleven steps per product. The count does not depend on the values.
        // Sixteen lanes of 91000 products take 1001003 steps, so a dot of
        // 1456000 values finishes here. Lengths through 1456151 stay under
        // this 1001104 step guard. A dot of 1456152 values is the first
        // length that writes status 1.
        if (guard >= 1001104u) {
            outp[0] = 0u;
            outp[1] = 0u;
            outp[2] = 1u;
            return;
        }
        guard = guard + 1u;
        if (!loaded) {
            if (kind == 0u) {
                let index = k + cursor * 16u;
                if (index >= full) {
                    kind = 1u;
                    cursor = 0u;
                    continue;
                }
                reg[2] = mem_f64(index);
                reg[3] = mem_f64(n + index);
                program = 0u;
                step = 0u;
                loaded = true;
                cursor = cursor + 1u;
            } else if (kind == 1u) {
                if (k < 8u && full + 8u <= n && cursor == 0u) {
                    reg[2] = mem_f64(full + k);
                    reg[3] = mem_f64(n + full + k);
                    program = 0u;
                    step = 0u;
                    loaded = true;
                    cursor = 1u;
                } else {
                    kind = 2u;
                }
                continue;
            } else if (kind == 2u) {
                let base = 4u + k * 4u;
                outp[base] = reg[0].x;
                outp[base + 1u] = reg[0].y;
                outp[base + 2u] = reg[1].x;
                outp[base + 3u] = reg[1].y;
                return;
            } else if (kind == 3u) {
                if (n < 16u || cursor >= 8u) {
                    kind = 4u;
                    cursor = 0u;
                    continue;
                }
                reg[0] = ls[cursor];
                reg[1] = lc[cursor];
                reg[2] = ls[cursor + 8u];
                reg[3] = lc[cursor + 8u];
                dest = cursor;
                program = 1u;
                step = 0u;
                loaded = true;
                cursor = cursor + 1u;
            } else if (kind == 4u) {
                if (cursor >= 4u) {
                    kind = 5u;
                    continue;
                }
                reg[0] = ls[cursor];
                reg[1] = lc[cursor];
                reg[2] = ls[cursor + 4u];
                reg[3] = lc[cursor + 4u];
                dest = cursor;
                program = 1u;
                step = 0u;
                loaded = true;
                cursor = cursor + 1u;
            } else if (kind == 5u) {
                reg[0] = ls[0];
                reg[1] = lc[0];
                reg[2] = ls[2];
                reg[3] = lc[2];
                dest = 16u;
                program = 1u;
                step = 0u;
                loaded = true;
            } else if (kind == 6u) {
                reg[0] = ls[1];
                reg[1] = lc[1];
                reg[2] = ls[3];
                reg[3] = lc[3];
                dest = 17u;
                program = 1u;
                step = 0u;
                loaded = true;
            } else if (kind == 7u) {
                reg[0] = a0s;
                reg[1] = a0c;
                reg[2] = a1s;
                reg[3] = a1c;
                dest = 18u;
                program = 1u;
                step = 0u;
                loaded = true;
            } else if (kind == 8u) {
                if (cursor >= n) {
                    kind = 9u;
                    continue;
                }
                reg[2] = mem_f64(cursor);
                reg[3] = mem_f64(n + cursor);
                program = 0u;
                step = 0u;
                loaded = true;
                cursor = cursor + 1u;
            } else if (kind == 9u) {
                // An infinite or NaN sum has no error to add.
                if (is_nan(reg[0]) || is_inf(reg[0])) {
                    kind = 10u;
                    continue;
                }
                program = 2u;
                step = 0u;
                loaded = true;
            } else {
                outp[0] = reg[0].x;
                outp[1] = reg[0].y;
                outp[2] = 0u;
                return;
            }
        }
        var op = 0u;
        var ia = 0u;
        var ib = 0u;
        var ic = 0u;
        var idst = 0u;
        if (program == 0u) {
            op = prod_op[step];
            ia = prod_a[step];
            ib = prod_b[step];
            ic = prod_c[step];
            idst = prod_dst[step];
        } else if (program == 1u) {
            op = merge_op[step];
            ia = merge_a[step];
            ib = merge_b[step];
            ic = merge_c[step];
            idst = merge_dst[step];
        } else {
            op = 1u;
            ia = 0u;
            ib = 1u;
            idst = 0u;
        }
        reg[idst] = f64_apply(op, reg[ia], reg[ib], reg[ic]);
        step = step + 1u;
        if (program == 0u && step == 11u) {
            reg[0] = reg[7];
            step = 0u;
            loaded = false;
        } else if (program == 1u && step == 8u) {
            reg[0] = reg[7];
            if (dest < 16u) {
                ls[dest] = reg[0];
                lc[dest] = reg[1];
            } else if (dest == 16u) {
                a0s = reg[0];
                a0c = reg[1];
                kind = 6u;
            } else if (dest == 17u) {
                a1s = reg[0];
                a1c = reg[1];
                kind = 7u;
            } else {
                kind = 8u;
                cursor = tail;
            }
            step = 0u;
            loaded = false;
        } else if (program == 2u) {
            kind = 10u;
            loaded = false;
        }
    }
}

// @f64-interp
struct Regs {
    v: array<vec2<u32>, 128>,
}

fn binary64_prog() {
    let nins = mem[0];
    let data_off = mem[1];
    var regs = Regs();
    var pc = 0u;
    var steps = 0u;
    loop {
        // The chrome programs stay under this budget. Past it the status word stays 1.
        if (steps >= 1000000u || pc >= nins) { break; }
        steps = steps + 1u;
        let w0 = mem[2u + pc * 2u];
        let w1 = mem[2u + pc * 2u + 1u];
        let op = w0 & 255u;
        let rd = (w0 >> 8u) & 255u;
        let ra = (w0 >> 16u) & 255u;
        let rb = (w0 >> 24u) & 255u;
        let rc = w1 & 255u;
        let imm = w1 >> 8u;
        var next = pc + 1u;
        if (op == 0u) {
            outp[0] = regs.v[rd].x;
            outp[1] = regs.v[rd].y;
            outp[2] = 0u;
            return;
        } else if (op == 1u) {
            let base = data_off + imm * 2u;
            regs.v[rd] = vec2<u32>(mem[base], mem[base + 1u]);
        } else if (op == 2u) {
            regs.v[rd] = f64_add(regs.v[ra], regs.v[rb]);
        } else if (op == 3u) {
            regs.v[rd] = f64_sub(regs.v[ra], regs.v[rb]);
        } else if (op == 4u) {
            regs.v[rd] = f64_mul(regs.v[ra], regs.v[rb]);
        } else if (op == 5u) {
            regs.v[rd] = f64_div(regs.v[ra], regs.v[rb]);
        } else if (op == 6u) {
            regs.v[rd] = f64_fma(regs.v[ra], regs.v[rb], regs.v[rc]);
        } else if (op == 7u) {
            regs.v[rd] = f64_neg(regs.v[ra]);
        } else if (op == 8u) {
            regs.v[rd] = regs.v[ra];
        } else if (op == 9u) {
            next = imm;
        } else if (op == 10u) {
            if (f64_gt(regs.v[ra], regs.v[rb])) { next = imm; }
        } else if (op == 11u) {
            if (f64_ge(regs.v[ra], regs.v[rb])) { next = imm; }
        } else if (op == 12u) {
            if (is_nan(regs.v[ra])) { next = imm; }
        } else if (op == 13u) {
            if (is_inf(regs.v[ra])) { next = imm; }
        } else if (op == 14u) {
            if (is_zero(regs.v[ra])) { next = imm; }
        } else if (op == 15u) {
            var n = i32(imm);
            if (imm >= 0x800000u) { n = i32(imm) - 16777216; }
            regs.v[rd] = i32_to_f64(n);
        } else if (op == 16u) {
            let idx = u32(f64_to_i32(regs.v[ra]));
            let base = data_off + idx * 2u;
            regs.v[rd] = vec2<u32>(mem[base], mem[base + 1u]);
        } else if (op == 17u) {
            regs.v[rd] = scale_pow2(regs.v[ra], regs.v[rb], f64_to_i32(regs.v[rc]));
        } else if (op == 18u) {
            regs.v[rd] = i32_to_f64(f64_to_i32(regs.v[ra]) >> imm);
        } else if (op == 19u) {
            regs.v[rd] = i32_to_f64(f64_to_i32(regs.v[ra]) & i32(imm));
        } else if (op == 20u) {
            regs.v[rd] = pow2_normal(f64_to_i32(regs.v[ra]));
        }
        pc = next;
    }
    outp[0] = 0u;
    outp[1] = 0u;
    outp[2] = 1u;
}

@compute @workgroup_size(1)
fn dot2() {
    binary64_prog();
}

@compute @workgroup_size(1)
fn erfcx() {
    binary64_prog();
}

@compute @workgroup_size(1)
fn erfcx_deriv() {
    binary64_prog();
}

