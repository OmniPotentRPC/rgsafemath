// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Correctly rounded operations on slices of numbers.
//!
//! The vector kernels compute with integers, as the functions in [`super::scalar`] do. They also
//! tell in which lanes the result is right. The scalar function computes the other ones, such as
//! NaNs and subnormal numbers. So both give the same bits.

use super::Binary128;
use super::scalar::{self, BIAS, FRACTION, RoundMode, SIGN, TOP};
use super::words::{Job, Words, place_of};

/// The low and the high halves of numbers.
pub(super) type Halves<W> = (W, W);

/// Results, and the lanes in which they are right.
pub(super) type Rounded<W> = (Halves<W>, <W as Words>::Mask);

/// An operation with `N` operands.
pub(super) trait Operation<const N: usize>: Copy + Sync {
    fn scalar(x: [Binary128; N], mode: RoundMode) -> Binary128;
    /// `limit` is that of the mode.
    fn vector<W: Words>(x: [Halves<W>; N], limit: W) -> Rounded<W>;
}

/// `out[i]` becomes the result for the numbers `inputs[..][i]`.
pub(super) struct Map<'a, O, const N: usize> {
    pub(super) operation: O,
    pub(super) inputs: [&'a [Binary128]; N],
    pub(super) out: &'a mut [Binary128],
    pub(super) mode: RoundMode,
    /// Whether the results go past the caches.
    pub(super) stream: bool,
}

impl<O: Operation<N>, const N: usize> Map<'_, O, N> {
    /// Computes the numbers from `start` to `end` one by one.
    #[inline(always)]
    fn scalar(&mut self, start: usize, end: usize) {
        for i in start..end {
            let mut x = [Binary128::ZERO; N];
            for (x, input) in x.iter_mut().zip(&self.inputs) {
                *x = input[i];
            }
            self.out[i] = O::scalar(x, self.mode);
        }
    }

    /// Computes the numbers in some lanes of a vector again.
    #[cold]
    #[inline(never)]
    fn again(&mut self, start: usize, lanes: usize, mut wrong: u32) {
        while wrong != 0 {
            let at = start + place_of(wrong.trailing_zeros() as usize, lanes);
            self.scalar(at, at + 1);
            wrong &= wrong - 1;
        }
    }
}

impl<O: Operation<N>, const N: usize> Job for Map<'_, O, N> {
    type Out = ();

    #[inline(always)]
    fn plain(mut self) {
        self.scalar(0, self.out.len());
    }

    #[inline(always)]
    fn run<W: Words>(mut self) {
        let len = self.out.len();
        assert!(self.inputs.iter().all(|input| input.len() == len));
        let mut start = 0;
        if self.stream {
            // Vectors go past the caches only to an address that is a multiple of 64.
            let bytes = self.out.as_ptr().cast::<u8>().align_offset(64);
            self.stream = bytes % 16 == 0;
            if self.stream {
                start = len.min(bytes / 16);
                self.scalar(0, start);
            }
        }
        let limit = W::splat(self.mode.limit());
        while len - start >= W::LANES {
            let mut x = [(limit, limit); N];
            for (x, input) in x.iter_mut().zip(&self.inputs) {
                // Safety: each input has `len` numbers.
                *x = unsafe { W::load(input.as_ptr().add(start)) };
            }
            let ((low, high), right) = O::vector(x, limit);
            // Safety: `out` has `len` numbers, and the right address for a stream.
            unsafe {
                let out = self.out.as_mut_ptr().add(start);
                if self.stream {
                    W::stream(low, high, out);
                } else {
                    W::store(low, high, out);
                }
            }
            let wrong = !W::bits(right) & (u32::MAX >> (32 - W::LANES));
            if wrong != 0 {
                self.again(start, W::LANES, wrong);
            }
            start += W::LANES;
        }
        if self.stream {
            W::fence();
        }
        self.scalar(start, len);
    }
}

/// The exponent field minus one, and the lanes with normal numbers.
#[inline(always)]
fn normal<W: Words>(magnitude: W) -> (W, W::Mask) {
    let field = magnitude.right(48) - W::splat(1);
    (field, field.lt(W::splat(0x7ffe)))
}

/// The significand of normal numbers.
#[inline(always)]
fn significand<W: Words>(x: Halves<W>) -> Halves<W> {
    (x.0, (x.1 & W::splat(FRACTION)) | W::splat(1 << 48))
}

/// The exponent field minus one, but at least zero, and the significand of finite numbers.
#[inline(always)]
pub(super) fn split<W: Words>(low: W, magnitude: W) -> (W, Halves<W>) {
    let field = magnitude.right(48).before();
    (field, (low, magnitude - field.left(48)))
}

/// `sig * 2^(field + 1 - BIAS - 127)` with the given signs, rounded. Bit 127 of `sig` is set, and
/// bit 0 stands for all lower bits. Only normal results are right.
#[inline(always)]
pub(super) fn round<W: Words>(sign: W, field: W, (low, high): Halves<W>, limit: W) -> Rounded<W> {
    let kept = low.funnel_right(high, 15);
    let up = limit.lt((low & W::splat(0x7fff)) + (kept & W::splat(1)));
    let low = kept.plus(up);
    let carry = W::both(up, low.is_zero());
    let high = (high.right(15) + field.left(48)).plus(carry);
    ((low, high | sign), field.lt(W::splat(0x7ffe)))
}

/// [`round`] if the leading bit is bit 126 or 127. The exponent is that of bit 127.
#[inline(always)]
fn round_shifted<W: Words>(sign: W, field: W, (low, high): Halves<W>, limit: W) -> Rounded<W> {
    let short = high.lt(W::splat(SIGN));
    let high = W::select(short, high.funnel_left_by(low, W::splat(1)), high);
    let low = W::select(short, low + low, low);
    let field = W::select(short, field - W::splat(1), field);
    round(sign, field, (low, high), limit)
}

/// `low` with bit 0 set where `lost` is not zero.
#[inline(always)]
fn sticky<W: Words>(low: W, lost: W) -> W {
    W::select(lost.is_zero(), low, low | W::splat(1))
}

/// `x >> bits`, with bit 0 set if a set bit is lost. The lowest word comes first, and the highest
/// bit is not set.
#[inline(always)]
fn shift_right<W: Words, const N: usize>(mut x: [W; N], bits: W) -> [W; N] {
    let zero = W::splat(0);
    let bits = bits.min(W::splat(64 * N as u64 - 1));
    let mut lost = zero;
    let mut step = N / 2;
    while step > 0 {
        let stay = (bits & W::splat(64 * step as u64)).is_zero();
        let mut below = zero;
        for word in &x[..step] {
            below = below | *word;
        }
        lost = lost | W::select(stay, zero, below);
        for i in 0..N {
            let from = if i + step < N { x[i + step] } else { zero };
            x[i] = W::select(stay, x[i], from);
        }
        step /= 2;
    }
    let bits = bits & W::splat(63);
    lost = lost | x[0].left_by(W::splat(64) - bits);
    for i in 0..N {
        let above = if i + 1 < N { x[i + 1] } else { zero };
        x[i] = x[i].funnel_right_by(above, bits);
    }
    x[0] = sticky(x[0], lost);
    x
}

/// The highest 128 bits from the leading bit on, and how many zeros are above it. Bit 0 is also
/// set if a lower bit is. The lowest word comes first.
#[inline(always)]
pub(super) fn normalize<W: Words, const N: usize>(mut x: [W; N]) -> (Halves<W>, W) {
    let zero = W::splat(0);
    let mut zeros = zero;
    let mut step = N.next_power_of_two() / 2;
    // The highest word is rarely zero.
    while step > 0 && (N == 2 || W::bits(x[N - 1].is_zero()) != 0) {
        let mut top = zero;
        for word in &x[N - step..] {
            top = top | *word;
        }
        let empty = top.is_zero();
        for i in (0..N).rev() {
            let from = if i >= step { x[i - step] } else { zero };
            x[i] = W::select(empty, from, x[i]);
        }
        zeros = W::select(empty, zeros + W::splat(64 * step as u64), zeros);
        step /= 2;
    }
    let bits = x[N - 1].leading_zeros();
    let high = x[N - 1].funnel_left_by(x[N - 2], bits);
    let low = match x[..N - 2].split_last() {
        Some((&below, rest)) => {
            let mut lost = below.left_by(bits);
            for word in rest {
                lost = lost | *word;
            }
            sticky(x[N - 2].funnel_left_by(below, bits), lost)
        }
        None => x[N - 2].left_by(bits),
    };
    ((low, high), zeros + bits)
}

/// `x + y`, or `x - y` in the lanes where all bits of `minus` are set. Bit 0 of `x` is zero there.
#[inline(always)]
fn add_words<W: Words, const N: usize>(mut x: [W; N], y: [W; N], minus: W) -> [W; N] {
    // `x - y` is `x + !y + 1`.
    x[0] = x[0] - minus;
    let mut carry = W::splat(0).lt(W::splat(0));
    for i in 0..N {
        let y = y[i] ^ minus;
        let sum = x[i] + y;
        x[i] = sum.plus(carry);
        carry = W::either(sum.lt(y), W::both(carry, x[i].is_zero()));
    }
    x
}

/// A significand with 14 zeros below it. Its leading bit is the last but one.
#[inline(always)]
fn raised<W: Words>((low, high): Halves<W>) -> [W; 2] {
    let bits = W::splat(14);
    [low.left_by(bits), high.funnel_left_by(low, bits)]
}

#[inline(always)]
fn add<W: Words>(a: Halves<W>, b: Halves<W>, limit: W) -> Rounded<W> {
    let sign = W::splat(SIGN);
    let (a_high, b_high) = (a.1 & W::splat(!SIGN), b.1 & W::splat(!SIGN));
    // The larger magnitude is `x`.
    let same = W::both(a_high.eq(b_high), a.0.lt(b.0));
    let less = W::either(a_high.lt(b_high), same);
    let x_high = W::select(less, b_high, a_high);
    let (x_field, x) = split(W::select(less, b.0, a.0), x_high);
    let y_high = W::select(less, a_high, b_high);
    let (y_field, y) = split(W::select(less, a.0, b.0), y_high);
    // Bits can only get lost if the exponents differ so much that at most one leading bit cancels.
    let y = shift_right(raised(y), x_field - y_field);
    let differ = (a.1 ^ b.1).signed_right(63);
    let (sig, zeros) = normalize(add_words(raised(x), y, differ));
    let field = x_field + W::splat(1) - zeros;
    let ((low, high), normal) = round(W::select(less, b.1, a.1) & sign, field, sig, limit);
    // Zeros keep the sign that they share.
    let none = sig.1.is_zero();
    let high = W::select(none, a.1 & b.1 & sign, high);
    let right = W::both(x_high.lt(W::splat(TOP)), W::either(none, normal));
    ((low, high), right)
}

#[inline(always)]
fn sub<W: Words>(a: Halves<W>, b: Halves<W>, limit: W) -> Rounded<W> {
    add(a, (b.0, b.1 ^ W::splat(SIGN)), limit)
}

/// `2^shift x` in words of 52 bits, for a significand `x` and a shift up to 40. The words have
/// more bits than that, which do not count in products.
#[inline(always)]
fn limbs<W: Words>(x: Halves<W>, shift: u32) -> [W; 3] {
    [
        x.0.left(shift),
        x.0.funnel_right(x.1, 52 - shift),
        x.1.right(40 - shift),
    ]
}

/// The product in words of 52 bits. Each word has passed its carry on, but still contains it, and
/// the last but one has kept it. The product has less than 260 bits.
#[inline(always)]
fn product<W: Words>(a: [W; 3], b: [W; 3]) -> [W; 5] {
    let zero = W::splat(0);
    let c0 = zero.add_low(a[0], b[0]);
    let c1 = zero
        .add_high(a[0], b[0])
        .add_low(a[0], b[1])
        .add_low(a[1], b[0]);
    let c2 = zero
        .add_high(a[0], b[1])
        .add_high(a[1], b[0])
        .add_low(a[0], b[2])
        .add_low(a[1], b[1])
        .add_low(a[2], b[0]);
    let c3 = zero
        .add_high(a[0], b[2])
        .add_high(a[1], b[1])
        .add_high(a[2], b[0])
        .add_low(a[1], b[2])
        .add_low(a[2], b[1]);
    let c4 = zero
        .add_high(a[1], b[2])
        .add_high(a[2], b[1])
        .add_low(a[2], b[2]);
    let c1 = c1 + c0.right(52);
    let c2 = c2 + c1.right(52);
    [c0, c1, c2, c3 + c2.right(52), c4]
}

/// The lowest 52 bits of a word.
const WORD: u64 = (1 << 52) - 1;

#[inline(always)]
fn mul<W: Words>(a: Halves<W>, b: Halves<W>, limit: W) -> Rounded<W> {
    let (a_field, a_normal) = normal(a.1 & W::splat(!SIGN));
    let (b_field, b_normal) = normal(b.1 & W::splat(!SIGN));
    // The leading bit is bit 230 or 231, and the last two words start at bits 156 and 208.
    let [c0, c1, c2, c3, c4] = product(limbs(significand(a), 6), limbs(significand(b), 0));
    let word = W::splat(WORD);
    let low = sticky((c2 & word) | c3.left(52), (c0 | c1) & word);
    let high = c3.right(12) + c4.left(40);
    let field = a_field + b_field + W::splat(2) - W::splat(BIAS as u64);
    let sign = (a.1 ^ b.1) & W::splat(SIGN);
    let (numbers, right) = round_shifted(sign, field, (low, high), limit);
    (numbers, W::both(right, W::both(a_normal, b_normal)))
}

#[inline(always)]
fn fma<W: Words>(a: Halves<W>, b: Halves<W>, c: Halves<W>, limit: W) -> Rounded<W> {
    let (a_high, b_high) = (a.1 & W::splat(!SIGN), b.1 & W::splat(!SIGN));
    let ((a_field, x), (b_field, y)) = (split(a.0, a_high), split(b.0, b_high));
    let product = product(limbs(x, 29), limbs(y, 0));
    let (numbers, right) = add_product(a.1 ^ b.1, a_field + b_field, product, c, limit);
    let top = W::splat(TOP);
    let finite = W::both(a_high.lt(top), b_high.lt(top));
    (numbers, W::both(right, finite))
}

/// Adds a product and `c`. The highest bit of `sign` is the sign of the product, and `field` is
/// the sum of the fields of its factors from [`split`]. The leading bit is bit 253 or 254, or a
/// lower one if a factor is zero or subnormal.
#[inline(always)]
fn add_product<W: Words>(
    sign: W,
    field: W,
    [c0, c1, c2, c3, c4]: [W; 5],
    c: Halves<W>,
    limit: W,
) -> Rounded<W> {
    // Both terms are below `2^255`, and their exponents are those of bit 254.
    let product = [
        c0.left(12).funnel_right(c1, 12),
        c1.left(12).funnel_right(c2, 24),
        c2.left(12).funnel_right(c3, 36),
        c3.right(36) + c4.left(16),
    ];
    let zero = W::splat(0);
    let c_high = c.1 & W::splat(!SIGN);
    let (c_field, sig) = split(c.0, c_high);
    let c_field = c_field + W::splat(BIAS as u64 - 2);
    let [low, high] = raised(sig);
    let addend = [zero, zero, low, high];

    // `x` has the larger exponent. Its lowest bit is zero.
    let less = field.lt(c_field);
    let (mut x, mut y) = (product, addend);
    for i in 0..4 {
        x[i] = W::select(less, addend[i], product[i]);
        y[i] = W::select(less, product[i], addend[i]);
    }
    let x_field = W::select(less, c_field, field);
    let y_field = W::select(less, field, c_field);
    y = shift_right(y, x_field - y_field);
    // Unless `y` is zero, the next steps need bit 254 as the leading bit of `x` if that is `c`, and
    // bit 253 or 254 if it is the product. So `c` must not be subnormal then.
    let alone = (y[0] | y[1] | y[2] | y[3]).is_zero();
    let most = W::select(less, W::splat((1 << 62) - 1), W::splat((1 << 61) - 1));
    let sure = W::either(alone, most.lt(x[3]));

    // `y` can only be larger if it is `c`, shifted by one bit or not at all. Then its lowest words
    // are zero.
    let same = W::both(x[3].eq(y[3]), x[2].lt(y[2]));
    let larger = W::either(x[3].lt(y[3]), same);
    let differ = (sign ^ c.1).signed_right(63);
    for i in 0..4 {
        (x[i], y[i]) = (W::select(larger, y[i], x[i]), W::select(larger, x[i], y[i]));
    }
    let (sig, zeros) = normalize(add_words(x, y, differ));
    let field = x_field - W::splat(BIAS as u64 - 3) - zeros;
    let result_sign = W::select(W::either(less, larger), c.1, sign) & W::splat(SIGN);
    let ((low, high), normal) = round(result_sign, field, sig, limit);
    // Zeros keep the sign that they share.
    let none = sig.1.is_zero();
    let high = W::select(none, sign & c.1 & W::splat(SIGN), high);
    let right = W::both(
        W::either(none, normal),
        W::both(sure, c_high.lt(W::splat(TOP))),
    );
    ((low, high), right)
}

/// A binary64 number in all lanes.
#[inline(always)]
fn number<W: Words>(x: f64) -> W {
    W::splat(x.to_bits())
}

/// The next digit of `2^52 rest / (2^shift b)`. `rest` holds minus the remainder in words with the
/// weights 1, `2^52` and `2^104`, and `inverse` is the binary64 number `2^54 / (b / 2^52)`.
#[inline(always)]
fn digit<W: Words>(rest: [W; 3], shift: u32, offset: f64, inverse: W) -> W {
    let top = rest[2].left(50 - shift) + rest[1].signed_right(2 + shift);
    let digit = number::<W>(offset).minus_product(top.float(), inverse);
    digit.integer()
}

/// `2^52 rest + digit d`, modulo `2^156`.
#[inline(always)]
fn remove<W: Words>(rest: [W; 3], digit: W, d: [W; 3]) -> [W; 3] {
    [
        W::splat(0).add_low(digit, d[0]),
        rest[0].add_high(digit, d[0]).add_low(digit, d[1]),
        rest[1].add_high(digit, d[1]).add_low(digit, d[2]),
    ]
}

/// A long division with three digits, whose weights are `2^79`, `2^31` and `2^-15` in units of the
/// last bit of the unrounded result.
#[inline(always)]
fn div<W: Words>(a: Halves<W>, b: Halves<W>, limit: W) -> Rounded<W> {
    let (a_field, a_normal) = normal(a.1 & W::splat(!SIGN));
    let (b_field, b_normal) = normal(b.1 & W::splat(!SIGN));
    let (x, y) = (significand(a), significand(b));
    let (zero, word) = (W::splat(0), W::splat(WORD));
    let top = y.0.funnel_right(y.1, 52).float();
    let inverse = number::<W>((1_u64 << 54) as f64).over(top);

    // The first two digits are below `2^49`, and at most 2 too small because of the offset. So the
    // remainder never changes its sign, and it is below twice the divisor. The last digit is the
    // nearest one. It has less than 48 bits, and its error is below 1.
    let rest = [zero - (x.0 & word), zero - x.0.funnel_right(x.1, 52), zero];
    let q1 = digit(rest, 4, -0.5, inverse);
    let rest = remove(rest, q1, limbs(y, 4));
    let q2 = digit(rest, 8, -0.5, inverse);
    let rest = remove(rest, q2, limbs(y, 8));
    let q3 = digit(rest, 14, 0.5, inverse);
    let tail = q3.right(15);
    let low = q2.left(31) + tail;
    let high = (q1.left(15) + q2.right(33)).plus(low.lt(tail));

    // The last bits of `q3` tell that lower bits of the quotient are set. If they are zero, the
    // quotient is right only if it is exact.
    let below = q3 & W::splat(0x7fff);
    let mut right = W::both(a_normal, b_normal);
    if W::bits(below.is_zero()) != 0 {
        let rest = remove(rest, q3, limbs(y, 14));
        let rest = rest[0] | rest[1] | (rest[2] + rest[1].right(52));
        let exact = (rest & word).is_zero();
        right = W::both(right, W::either(zero.lt(below), exact));
    }
    let sign = (a.1 ^ b.1) & W::splat(SIGN);
    let field = a_field - b_field + W::splat(BIAS as u64 - 1);
    let (numbers, normal) = round_shifted(sign, field, (sticky(low, below), high), limit);
    (numbers, W::both(right, normal))
}

/// The root also gets three digits. Their weights are `2^78`, `2^30` and `2^-15`.
#[inline(always)]
fn sqrt<W: Words>(a: Halves<W>, limit: W) -> Rounded<W> {
    // Negative numbers do not count as normal ones here.
    let (field, normal) = normal(a.1);
    let (low, high) = significand(a);
    let (zero, word) = (W::splat(0), W::splat(WORD));
    // The number is `m` times a power of 4, with `1 <= m < 4`, and this is `2^112 m`.
    let odd = field & W::splat(1);
    let (low, high) = (low.left_by(odd), high.funnel_left_by(low, odd));
    let root = low.funnel_right(high, 52).float().root();
    let inverse = number::<W>(-((1_u64 << 28) as f64)).over(root);

    // The first digit is `2^49 sqrt(m)`. Both that one and the next one have at most 50 bits, and
    // they are up to 2 and 4 too small. So the squares never exceed `m`. What they lack gives the
    // next digit, and the error of the last one is below 1.
    let scale = number::<W>(-((1_u64 << 19) as f64));
    let s1 = number::<W>(-0.5).minus_product(root, scale).integer();
    let lacking = low.funnel_right(high, 14) - zero.add_low(s1, s1);
    let top = (lacking & word).float();
    let s2 = number::<W>(-0.5).minus_product(top, inverse).integer();
    let (x, y) = (s1.left(2), s2.left(3));
    let lacking = (lacking - zero.add_high(x, y)).left(52) + low.left(50).right(12)
        - zero.add_low(x, y)
        - zero.add_high(y, y).left(2);
    let top = lacking.signed_right(7).float();
    let s3 = number::<W>(0.5).minus_product(top, inverse).integer();
    let tail = s3.right(15);
    let low = s2.left(30) + tail;
    let high = (s1.left(14) + s2.right(34)).plus(low.lt(tail));

    // The last bits of `s3` tell that lower bits of the root are set. If they are zero, the root
    // may also be exact or slightly smaller.
    let sure = zero.lt(s3 & W::splat(0x7fff));
    let field = field.right(1) + W::splat(BIAS as u64 / 2);
    let (numbers, _) = round(zero, field, (low | W::splat(1), high), limit);
    (numbers, W::both(normal, sure))
}

macro_rules! operations {
    ($($name:ident $n:literal $function:ident $operands:tt)*) => {
        $(
            #[derive(Clone, Copy)]
            pub(super) struct $name;

            impl Operation<$n> for $name {
                #[inline(always)]
                fn scalar($operands: [Binary128; $n], mode: RoundMode) -> Binary128 {
                    operations!(scalar::$function, $operands, mode)
                }
                #[inline(always)]
                fn vector<W: Words>($operands: [Halves<W>; $n], limit: W) -> Rounded<W> {
                    operations!($function, $operands, limit)
                }
            }
        )*
    };
    ($function:path, [$($x:ident),*], $last:ident) => { $function($($x,)* $last) };
}

operations! {
    Add 2 add [a, b]
    Sub 2 sub [a, b]
    Mul 2 mul [a, b]
    Div 2 div [a, b]
    Sqrt 1 sqrt [a]
    Fma 3 fma [a, b, c]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binary128::reference::{MODES, Numbers, cases};
    use crate::binary128::words::Isa;
    use crate::lanes::packed::testing::Bits;
    use alloc::{vec, vec::Vec};

    /// Numbers `a`, `b` and `c`. It is often hard to round `a + c`, `a b + c`, `c / b` and
    /// `sqrt(c)`.
    fn operands(numbers: &mut Numbers) -> [Binary128; 3] {
        let a = numbers.any();
        let b = match numbers.below(4) {
            0 => a,
            _ => numbers.any(),
        };
        let c = match numbers.below(4) {
            0 => numbers.any(),
            1 => numbers.close_to(a),
            _ => numbers.close_to(a * b),
        };
        [a, b, c]
    }

    /// All kinds of vectors give the bits of the scalar function. `which` are the operands.
    fn check<O: Operation<N>, const N: usize>(operation: O, which: [usize; N]) {
        let mut numbers = Numbers(Bits(5));
        for _ in 0..cases(20_000) {
            let len = numbers.below(30) as usize;
            let offset = numbers.below(4) as usize;
            let rows: Vec<_> = (0..len).map(|_| operands(&mut numbers)).collect();
            let inputs = which.map(|i| rows.iter().map(|row| row[i]).collect::<Vec<_>>());
            for (mode, stream) in MODES.into_iter().flat_map(|m| [(m, false), (m, true)]) {
                for isa in Isa::all() {
                    let mut out = vec![Binary128::TWO; len + 4];
                    isa.run(Map {
                        operation,
                        inputs: inputs.each_ref().map(|input| &input[..]),
                        out: &mut out[offset..][..len],
                        mode,
                        stream,
                    });
                    for (row, found) in rows.iter().zip(&out[offset..]) {
                        let expected = O::scalar(which.map(|i| row[i]), mode);
                        assert_eq!(*found, expected, "{row:x?} {mode:?} {isa:?}");
                    }
                    let others = [&out[..offset], &out[offset + len..]].concat();
                    assert_eq!(others, [Binary128::TWO; 4], "{isa:?}");
                }
            }
        }
    }

    #[test]
    fn vectors_give_the_bits_of_the_scalar_functions() {
        check(Add, [0, 2]);
        check(Sub, [0, 2]);
        check(Mul, [0, 1]);
        check(Div, [2, 1]);
        check(Sqrt, [2]);
        check(Fma, [0, 1, 2]);
    }

    #[test]
    fn a_product_can_be_just_larger_than_a_subnormal_addend() {
        let a = Binary128::from_bits(0x7fff_ffff_ffff_ffff, 0x1fff_ffff_ffff_ffff);
        let c = Binary128::from_bits(0x8000_0000_0000_0fff, 0x8000_ffff_ffff_ffff);
        for isa in Isa::all() {
            let mut out = [Binary128::ONE; 8];
            isa.run(Map {
                operation: Fma,
                inputs: [&[a; 8], &[a; 8], &[c; 8]],
                out: &mut out,
                mode: RoundMode::NearestEven,
                stream: false,
            });
            assert_eq!(out, [Binary128::ZERO; 8], "{isa:?}");
        }
    }

    /// Counts the lanes in which the vector kernels are right.
    struct Right<O, const N: usize>(O, [Vec<Binary128>; N]);

    impl<O: Operation<N>, const N: usize> Job for Right<O, N> {
        type Out = usize;
        fn plain(self) -> usize {
            self.1[0].len()
        }
        #[inline(always)]
        fn run<W: Words>(self) -> usize {
            let limit = W::splat(RoundMode::NearestEven.limit());
            let mut count = 0;
            for start in (0..self.1[0].len()).step_by(W::LANES) {
                let mut x = [(limit, limit); N];
                for (x, input) in x.iter_mut().zip(&self.1) {
                    let input = &input[start..start + W::LANES];
                    // Safety: the slice has the right length.
                    *x = unsafe { W::load(input.as_ptr()) };
                }
                count += W::bits(O::vector(x, limit).1).count_ones() as usize;
            }
            count
        }
    }

    #[test]
    fn ordinary_numbers_do_not_need_the_scalar_functions() {
        fn check<O: Operation<N>, const N: usize>(operation: O) {
            const COUNT: usize = 1 << 12;
            let mut bits = Bits(6);
            let mut number = || {
                let hi = (0x3ff8 + bits.next() % 16) << 48 | bits.next() >> 16;
                Binary128::from_bits(bits.next(), hi)
            };
            let mut inputs = [0; N].map(|_| (0..COUNT).map(|_| number()).collect::<Vec<_>>());
            if N > 1 {
                // Sums of numbers with different signs, and zeros.
                for x in inputs[N - 1].iter_mut().step_by(3) {
                    *x = -*x;
                }
            }
            for isa in Isa::all() {
                let right = isa.run(Right(operation, inputs.clone()));
                assert!(COUNT - right <= COUNT / 1000, "{right} {isa:?}");
            }
        }
        check(Add);
        check(Sub);
        check(Mul);
        check(Div);
        check(Sqrt);
        check(Fma);
    }
}
