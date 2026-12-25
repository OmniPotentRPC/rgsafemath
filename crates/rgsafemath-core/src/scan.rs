// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Statistics of the operands of an exact product, four columns or rows at a time.
//!
//! The exact engine needs for each column of `A` and for each row of `B` the largest and the
//! smallest entry, the lowest bit that is set in any of them, and the number of nonzero entries.
//! These functions find them without a branch on an entry. Every step but one is an integer
//! operation on the bit patterns, which are in the order of the magnitudes.
//!
//! A SIMD instruction for the smaller one of two 64-bit integers is rare, but for 16 bits every
//! CPU has one. The 16 highest bits hold the exponent field, and more is not needed.

use alloc::vec::Vec;

const SIGN: u64 = 1 << 63;
const EXPONENT: u64 = 0x7ff << 52;

/// Four lanes of 64 bits.
trait Four: Copy {
    fn splat(bits: u64) -> Self;
    fn load(from: &[u64; 4]) -> Self;
    fn store(self, to: &mut [u64; 4]);
    fn store_numbers(self, to: &mut [f64; 4]);
    /// # Safety
    /// Four numbers can be read from `from` on.
    unsafe fn read(from: *const f64) -> Self;
    /// The first `count` numbers, and zeros.
    ///
    /// # Safety
    /// `count` is 1, 2 or 3, and as many numbers can be read from `from` on.
    unsafe fn read_start(from: *const f64, count: usize) -> Self;
    /// # Safety
    /// A number can be read from each address.
    unsafe fn read_each(from: [*const f64; 4]) -> Self;

    fn and(self, b: Self) -> Self;
    /// `self & !b`
    fn and_not(self, b: Self) -> Self;
    fn or(self, b: Self) -> Self;
    fn add(self, b: Self) -> Self;
    fn sub(self, b: Self) -> Self;
    fn shr<const N: i32>(self) -> Self;
    fn shl<const N: i32>(self) -> Self;
    /// The product of the lower halves of the lanes.
    fn mul(self, b: Self) -> Self;
    /// The difference of the lanes as binary64 numbers.
    fn sub_numbers(self, b: Self) -> Self;
    /// The smaller one of two signed integers. Unless both of them fit into 16 bits, only the
    /// 16 highest bits of the result are sure.
    fn min(self, b: Self) -> Self;
    /// The larger one, as in [`Four::min`].
    fn max(self, b: Self) -> Self;
    /// The sign bit of lane `i` as bit `i`.
    fn signs(self) -> u64;
}

/// Statistics of four sets of numbers: neighbouring columns of `A` or rows of `B`.
///
/// `max`, `min` and `low` have an exponent field in their highest bits, which all comparisons
/// use. Their lower bits have no meaning.
#[derive(Clone, Copy)]
pub(crate) struct Group {
    /// Largest magnitude.
    max: [u64; 4],
    /// Smallest [`order`] of an entry.
    min: [u64; 4],
    /// Smallest [`order`] of the lowest bit that is set in the fraction of an entry. A power of
    /// two has no such bit.
    low: [u64; 4],
    /// Number of nonzero entries.
    count: [u64; 4],
}

/// A magnitude `x` becomes `x - 1` with the sign bit, except for a zero, which becomes the
/// largest signed integer. In this order a zero never is the smallest.
#[inline(always)]
fn order<V: Four>(x: V) -> V {
    x.add(V::splat(!SIGN))
}

/// [`Group`] in registers.
#[derive(Clone, Copy)]
struct Stats<V> {
    max: V,
    min: V,
    low: V,
    count: V,
}

impl Group {
    /// Sets without a nonzero entry.
    pub(crate) const EMPTY: Self = Self {
        max: [0; 4],
        min: [!SIGN; 4],
        low: [!SIGN; 4],
        count: [0; 4],
    };

    /// Adds the entries of other sets.
    pub(crate) fn add(&mut self, other: &Self) {
        let (min, max) = (i64::min, i64::max);
        for i in 0..4 {
            self.max[i] = max(self.max[i] as i64, other.max[i] as i64) as u64;
            self.min[i] = min(self.min[i] as i64, other.min[i] as i64) as u64;
            self.low[i] = min(self.low[i] as i64, other.low[i] as i64) as u64;
            self.count[i] += other.count[i];
        }
    }

    /// All four sets as the first one. The others are empty.
    fn united(self) -> Self {
        let mut all = Self::EMPTY;
        for i in 0..4 {
            let mut one = Self::EMPTY;
            one.max[0] = self.max[i];
            one.min[0] = self.min[i];
            one.low[0] = self.low[i];
            one.count[0] = self.count[i];
            all.add(&one);
        }
        all
    }
}

impl<V: Four> Stats<V> {
    #[inline(always)]
    fn load(from: &Group) -> Self {
        Self {
            max: V::load(&from.max),
            min: V::load(&from.min),
            low: V::load(&from.low),
            count: V::load(&from.count),
        }
    }

    #[inline(always)]
    fn store(self, to: &mut Group) {
        self.max.store(&mut to.max);
        self.min.store(&mut to.min);
        self.low.store(&mut to.low);
        self.count.store(&mut to.count);
    }

    /// Adds one entry to each set.
    #[inline(always)]
    fn add(&mut self, entries: V) {
        let x = entries.and(V::splat(!SIGN));
        let ordered = order(x);
        self.max = self.max.max(x);
        self.min = self.min.min(ordered);
        // `x & (x - 1)` is `x` without its lowest set bit. As long as the exponent stays, it is
        // smaller by exactly that bit. For a power of two the difference is zero.
        let others = x.and(ordered.or(V::splat(EXPONENT)));
        self.low = self.low.min(order(x.sub_numbers(others)));
        self.count = self.count.add(ordered.shr::<63>());
    }

    /// Exponent fields of the largest entries.
    #[inline(always)]
    fn top(self) -> V {
        self.max.shr::<52>()
    }

    /// Exponent fields of the lowest bits. They are right if [`Bounds::tiny`] says no.
    #[inline(always)]
    fn bottom(self) -> V {
        // The smallest entry is above all bits in its own fraction. So it counts only if it is a
        // power of two, and then it is the smallest one of these as well. The field of a power
        // of two is by one larger than that of the number before it.
        let low = self.low.min(self.min);
        low.add(V::splat(SIGN + (1 << 48))).shr::<52>()
    }

    /// Zero if both sets have a nonzero entry, else all bits.
    #[inline(always)]
    fn never_meets(self, other: Self) -> V {
        let both = self.min.and(other.min).shr::<63>();
        both.sub(V::splat(1))
    }
}

/// Exponent fields of one set.
#[derive(Clone, Copy)]
pub(crate) struct Fields {
    /// All entries are below `2^(top - 1022)`.
    pub(crate) top: i32,
    /// All nonzero entries have this field or a larger one.
    pub(crate) least: i32,
    /// All entries are multiples of `2^(bottom - 1023)`.
    pub(crate) bottom: i32,
}

impl Fields {
    /// Whether an entry has a bit at `bottom`. Otherwise that is the last bit that a number can
    /// have.
    pub(crate) fn has_exact_bottom(self) -> bool {
        self.least >= TINY
    }
}

/// The sets of all `groups`, in order. Those without a nonzero entry are `None`.
pub(crate) fn fields(groups: &[Group]) -> impl Iterator<Item = Option<Fields>> {
    let field = |x: u64| (x >> 52) as i32 & 0x7ff;
    let of_set = move |group: &Group, i: usize| {
        let least = field(group.min[i]);
        (group.count[i] != 0).then(|| Fields {
            top: field(group.max[i]),
            least,
            // The lowest bit of a smaller number can be below the normal numbers, where some
            // CPUs are set to round to zero.
            bottom: if least < TINY {
                1023 - 1074
            } else {
                // As in `Stats::bottom`.
                let low = i64::min(group.low[i] as i64, group.min[i] as i64);
                field(low as u64 + (1 << 48))
            },
        })
    };
    groups
        .iter()
        .flat_map(move |group| (0..4).map(move |i| of_set(group, i)))
}

/// All bits of a number with this field or a larger one are normal numbers.
const TINY: i32 = 54;

/// Start of each of `count` sets in a list of all nonzero entries, and the end of the list.
pub(crate) fn starts(groups: &[Group], count: usize) -> Vec<usize> {
    let mut starts = Vec::with_capacity(4 * groups.len() + 1);
    let mut end = 0;
    for group in groups {
        for count in group.count {
            starts.push(end);
            end += count as usize;
        }
    }
    starts.push(end);
    starts.truncate(count + 1);
    starts
}

/// Adds the rows of `a` to the statistics of its `k` columns.
#[inline(always)]
fn columns_with<V: Four>(a: &[f64], k: usize, groups: &mut [Group]) {
    assert!(groups.len() == k.div_ceil(4) && k != 0);
    let mut rows = a;
    while !rows.is_empty() {
        // The statistics of four columns stay in registers for eight rows. A longer way down
        // the columns could need more lines in one set of the cache than it has.
        let (block, rest) = rows.split_at(rows.len().min(8 * k));
        rows = rest;
        for (g, group) in groups.iter_mut().enumerate() {
            let mut stats = Stats::<V>::load(group);
            let width = k - 4 * g;
            let mut at = block[4 * g..].as_ptr();
            while at < block.as_ptr_range().end {
                // Safety: `at` is an entry of column `4 * g`, and `width` counts the entries
                // from there to the end of its row.
                stats.add(unsafe {
                    if width >= 4 {
                        V::read(at)
                    } else {
                        V::read_start(at, width)
                    }
                });
                at = at.wrapping_add(k);
            }
            stats.store(group);
        }
    }
}

/// Statistics of the rows of `b` with `n` entries each. The last row also stands in the sets
/// for which there is no row.
#[inline(always)]
fn rows_with<V: Four>(b: &[f64], n: usize, groups: &mut [Group]) {
    assert!(!b.is_empty() && b.len() <= 4 * n * groups.len());
    for (g, group) in groups.iter_mut().enumerate() {
        let row = |i: usize| b[((4 * g + i) * n).min(b.len() - n)..][..n].as_ptr();
        let (r0, r1, r2, r3) = (row(0), row(1), row(2), row(3));
        let mut stats = Stats::<V>::load(&Group::EMPTY);
        for j in 0..n {
            // Safety: each row has `n` entries.
            stats.add(unsafe { V::read_each([r0.add(j), r1.add(j), r2.add(j), r3.add(j)]) });
        }
        stats.store(group);
    }
}

/// Statistics of all `entries` as the first set.
#[inline(always)]
fn whole_with<V: Four>(entries: &[f64]) -> Group {
    let mut stats = Stats::<V>::load(&Group::EMPTY);
    let (fours, rest) = entries.as_chunks::<4>();
    for four in fours {
        // Safety: there are four entries.
        stats.add(unsafe { V::read(four.as_ptr()) });
    }
    if !rest.is_empty() {
        // Safety: there are one to three entries.
        stats.add(unsafe { V::read_start(rest.as_ptr(), rest.len()) });
    }
    let mut group = Group::EMPTY;
    stats.store(&mut group);
    group.united()
}

/// What the statistics say about the products of the columns of `A` with the rows of `B`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Bounds {
    pub(crate) finite: bool,
    /// An entry has bits below the normal numbers, or is close to that.
    pub(crate) tiny: bool,
    /// Inner indices with a nonzero entry in both operands.
    pub(crate) pairs: u64,
    /// Nonzero products. This is only an estimate if an operand has `2^32` rows or columns.
    pub(crate) products: u64,
    /// Nonzero entries of `A` that meet a nonzero entry of `B`.
    pub(crate) entries: u64,
    /// All products are multiples of `2^(bottom - 2046)`.
    pub(crate) bottom: i32,
    /// All products are below `2^(top - 2044)`.
    pub(crate) top: i32,
}

// A closure does not have the instructions of the function around it, and vector operations inside
// it would become calls. So these are functions.
#[inline(always)]
fn lanes<V: Four>(x: V) -> [u64; 4] {
    let mut lanes = [0; 4];
    x.store(&mut lanes);
    lanes
}

#[inline(always)]
fn most<V: Four>(x: V) -> u64 {
    lanes(x).into_iter().fold(0, u64::max)
}

#[inline(always)]
fn sum<V: Four>(x: V) -> u64 {
    lanes(x).into_iter().fold(0, u64::wrapping_add)
}

/// `true` if no lane is above `limit` as a signed integer.
#[inline(always)]
fn within<V: Four>(x: V, limit: i64) -> bool {
    lanes(x).into_iter().all(|x| x as i64 <= limit)
}

/// [`Bounds`] of the products of the sets `a` with the sets `b`.
#[inline(always)]
fn bounds_with<V: Four>(a: &[Group], b: &[Group]) -> Bounds {
    let zero = V::splat(0);
    let (mut largest, mut least) = (zero, V::splat(!SIGN));
    let (mut bottom, mut top) = (V::splat(0x7fff), zero);
    let (mut pairs, mut products, mut entries) = (zero, zero, zero);
    for (a, b) in a.iter().zip(b) {
        let (a, b) = (Stats::<V>::load(a), Stats::<V>::load(b));
        largest = largest.max(a.max).max(b.max);
        least = least.min(a.min).min(b.min);
        let apart = a.never_meets(b);
        pairs = pairs.add(V::splat(1).and_not(apart));
        products = products.add(a.count.mul(b.count));
        entries = entries.add(a.count.and_not(apart));
        let far = apart.and(V::splat(0x7fff));
        bottom = bottom.min(a.bottom().add(b.bottom()).or(far));
        top = top.max(a.top().add(b.top()).and_not(apart));
    }
    // Only a nonzero entry makes this a negative number.
    let least = lanes(least)
        .into_iter()
        .fold(0, |least, x| i64::min(least, x as i64)) as u64;
    let tiny = least != 0 && (least & !SIGN) >> 52 < TINY as u64;
    Bounds {
        finite: most(largest) >> 52 < 0x7ff,
        tiny,
        pairs: sum(pairs),
        products: sum(products),
        entries: sum(entries),
        bottom: if tiny {
            tiny_bottom(a, b)
        } else {
            lanes(bottom).into_iter().fold(0x7fff, u64::min) as i32
        },
        top: most(top) as i32,
    }
}

/// [`Bounds::bottom`] if there are tiny numbers.
#[cold]
fn tiny_bottom(a: &[Group], b: &[Group]) -> i32 {
    fields(a)
        .zip(fields(b))
        .filter_map(|(a, b)| Some(a?.bottom + b?.bottom))
        .fold(0x7fff, i32::min)
}

/// Factors for each column of `A` and each row of `B` that turn every entry into an integer
/// below `2^63`. The product of a pair of factors is one over the unit of all products, which
/// comes from [`Bounds::bottom`]. Sets that meet nothing but zeros get a zero.
///
/// Returns `false` if there are no such factors. The numbers in `to_a` and `to_b` then have no
/// meaning. They have none either if [`Bounds::tiny`] is set.
#[inline(always)]
fn scales_with<V: Four>(
    a: &[Group],
    b: &[Group],
    bottom: i32,
    to_a: &mut [[f64; 4]],
    to_b: &mut [[f64; 4]],
) -> bool {
    // `unit` is by 1023 larger than the exponent of the unit of a set.
    let both = V::splat(i64::from(bottom) as u64);
    let (zero, one) = (V::splat(0), V::splat(2046));
    let (mut length, mut smallest, mut largest) = (zero, zero, zero);
    for (((a, b), to_a), to_b) in a.iter().zip(b).zip(to_a).zip(to_b) {
        let (a, b) = (Stats::<V>::load(a), Stats::<V>::load(b));
        let apart = a.never_meets(b);
        let unit = a.top().sub(V::splat(62)).max(both.sub(b.bottom()));
        let unit_a = unit.min(a.bottom()).and_not(apart);
        let unit_b = both.sub(unit_a).and_not(apart);
        let length_a = a.top().sub(unit_a).and_not(apart);
        let length_b = b.top().sub(unit_b).and_not(apart);
        length = length.max(length_a).max(length_b);
        smallest = smallest.min(unit_a).min(unit_b);
        largest = largest.max(unit_a).max(unit_b);
        let (scale_a, scale_b) = (one.sub(unit_a), one.sub(unit_b));
        scale_a.shl::<52>().and_not(apart).store_numbers(to_a);
        scale_b.shl::<52>().and_not(apart).store_numbers(to_b);
    }
    within(length, 62) && within(zero.sub(smallest), 0) && within(largest, 2045)
}

/// A bit for each number that is not zero.
#[inline(always)]
fn nonzero<V: Four>(x: V) -> u64 {
    order(x.and(V::splat(!SIGN))).signs()
}

/// One word for every `width` of the `entries`, with a bit for each that is not zero.
#[inline(always)]
fn marks_with<V: Four>(entries: &[f64], width: usize, words: &mut Vec<u64>) {
    assert!((1..=64).contains(&width));
    words.clear();
    let mut rest = entries;
    while !rest.is_empty() {
        let (part, after) = rest.split_at(rest.len().min(width));
        rest = after;
        let mut word = 0;
        let (fours, last) = part.as_chunks::<4>();
        for (i, four) in fours.iter().enumerate() {
            // Safety: there are four entries.
            let four = unsafe { V::read(four.as_ptr()) };
            word |= nonzero(four) << (4 * i);
        }
        if !last.is_empty() {
            // Safety: there are one to three entries.
            let last = unsafe { V::read_start(last.as_ptr(), last.len()) };
            word |= nonzero(last) << (4 * fours.len());
        }
        words.push(word);
    }
}

/// Calls `f` with the position of each bit that is set, counted from the first word on.
#[inline(always)]
pub(crate) fn for_each_mark(words: &[u64], mut f: impl FnMut(usize)) {
    for (i, &word) in words.iter().enumerate() {
        let mut word = word;
        while word != 0 {
            f(64 * i + word.trailing_zeros() as usize);
            word &= word - 1;
        }
    }
}

/// Defines a function that runs a kernel with the widest vectors of this CPU.
macro_rules! on_this_cpu {
    ($(#[$doc:meta])* $name:ident = $kernel:ident($($arg:ident: $type:ty),*) $(-> $out:ty)?) => {
        $(#[$doc])*
        pub(crate) fn $name($($arg: $type),*) $(-> $out)? {
            #[cfg(all(feature = "std", target_arch = "x86_64"))]
            {
                #[target_feature(enable = "avx2")]
                fn with_avx2($($arg: $type),*) $(-> $out)? {
                    $kernel::<x86::Avx2>($($arg),*)
                }
                if std::is_x86_feature_detected!("avx2") {
                    // Safety: the CPU has AVX2.
                    return unsafe { with_avx2($($arg),*) };
                }
            }
            $kernel::<Baseline>($($arg),*)
        }
    };
}

on_this_cpu! {
    /// See [`columns_with`].
    columns = columns_with(a: &[f64], k: usize, groups: &mut [Group])
}
on_this_cpu! {
    /// See [`rows_with`].
    rows = rows_with(b: &[f64], n: usize, groups: &mut [Group])
}
on_this_cpu! {
    /// See [`whole_with`].
    whole = whole_with(entries: &[f64]) -> Group
}
on_this_cpu! {
    /// See [`bounds_with`].
    bounds = bounds_with(a: &[Group], b: &[Group]) -> Bounds
}
on_this_cpu! {
    /// See [`scales_with`].
    scales = scales_with(
        a: &[Group], b: &[Group], bottom: i32, to_a: &mut [[f64; 4]], to_b: &mut [[f64; 4]]
    ) -> bool
}
on_this_cpu! {
    /// See [`marks_with`].
    marks = marks_with(entries: &[f64], width: usize, words: &mut Vec<u64>)
}

#[cfg(target_arch = "x86_64")]
type Baseline = x86::Sse2;
#[cfg(target_arch = "aarch64")]
type Baseline = neon::Neon;
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
type Baseline = Plain;

/// Lanes without SIMD instructions.
#[cfg(any(test, not(any(target_arch = "x86_64", target_arch = "aarch64"))))]
#[derive(Clone, Copy)]
struct Plain([u64; 4]);

#[cfg(any(test, not(any(target_arch = "x86_64", target_arch = "aarch64"))))]
impl Plain {
    #[inline(always)]
    fn zip(self, b: Self, f: impl Fn(u64, u64) -> u64) -> Self {
        let ([a0, a1, a2, a3], [b0, b1, b2, b3]) = (self.0, b.0);
        Self([f(a0, b0), f(a1, b1), f(a2, b2), f(a3, b3)])
    }
}

#[cfg(any(test, not(any(target_arch = "x86_64", target_arch = "aarch64"))))]
impl Four for Plain {
    #[inline(always)]
    fn splat(bits: u64) -> Self {
        Self([bits; 4])
    }
    #[inline(always)]
    fn load(from: &[u64; 4]) -> Self {
        Self(*from)
    }
    #[inline(always)]
    fn store(self, to: &mut [u64; 4]) {
        *to = self.0;
    }
    #[inline(always)]
    fn store_numbers(self, to: &mut [f64; 4]) {
        *to = self.0.map(f64::from_bits);
    }
    #[inline(always)]
    unsafe fn read(from: *const f64) -> Self {
        unsafe { Self(from.cast::<[u64; 4]>().read_unaligned()) }
    }
    #[inline(always)]
    unsafe fn read_start(from: *const f64, count: usize) -> Self {
        let mut lanes = [0; 4];
        for (i, lane) in lanes.iter_mut().enumerate().take(count) {
            *lane = unsafe { from.add(i).read() }.to_bits();
        }
        Self(lanes)
    }
    #[inline(always)]
    unsafe fn read_each(from: [*const f64; 4]) -> Self {
        Self(from.map(|from| unsafe { from.read() }.to_bits()))
    }
    #[inline(always)]
    fn and(self, b: Self) -> Self {
        self.zip(b, |a, b| a & b)
    }
    #[inline(always)]
    fn and_not(self, b: Self) -> Self {
        self.zip(b, |a, b| a & !b)
    }
    #[inline(always)]
    fn or(self, b: Self) -> Self {
        self.zip(b, |a, b| a | b)
    }
    #[inline(always)]
    fn add(self, b: Self) -> Self {
        self.zip(b, u64::wrapping_add)
    }
    #[inline(always)]
    fn sub(self, b: Self) -> Self {
        self.zip(b, u64::wrapping_sub)
    }
    #[inline(always)]
    fn shr<const N: i32>(self) -> Self {
        Self(self.0.map(|x| x >> N))
    }
    #[inline(always)]
    fn shl<const N: i32>(self) -> Self {
        Self(self.0.map(|x| x << N))
    }
    #[inline(always)]
    fn mul(self, b: Self) -> Self {
        self.zip(b, |a, b| u64::from(a as u32) * u64::from(b as u32))
    }
    #[inline(always)]
    fn sub_numbers(self, b: Self) -> Self {
        self.zip(b, |a, b| (f64::from_bits(a) - f64::from_bits(b)).to_bits())
    }
    #[inline(always)]
    fn min(self, b: Self) -> Self {
        self.zip(b, |a, b| (a as i64).min(b as i64) as u64)
    }
    #[inline(always)]
    fn max(self, b: Self) -> Self {
        self.zip(b, |a, b| (a as i64).max(b as i64) as u64)
    }
    #[inline(always)]
    fn signs(self) -> u64 {
        let [a, b, c, d] = self.0;
        a >> 63 | b >> 63 << 1 | c >> 63 << 2 | d >> 63 << 3
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::Four;
    use core::arch::x86_64::*;

    /// Two lanes in each of two registers. Every CPU has SSE2.
    #[derive(Clone, Copy)]
    pub(super) struct Sse2(__m128i, __m128i);

    macro_rules! sse2 {
        ($($name:ident $intrinsic:ident),*) => {
            $(#[inline(always)]
            fn $name(self, b: Self) -> Self {
                unsafe { Self($intrinsic(self.0, b.0), $intrinsic(self.1, b.1)) }
            })*
        };
    }

    // Safety of the intrinsics: SSE2 is part of the architecture.
    impl Four for Sse2 {
        sse2!(and _mm_and_si128, or _mm_or_si128, add _mm_add_epi64, sub _mm_sub_epi64,
            mul _mm_mul_epu32, min _mm_min_epi16, max _mm_max_epi16);

        #[inline(always)]
        fn splat(bits: u64) -> Self {
            unsafe { Self(_mm_set1_epi64x(bits as i64), _mm_set1_epi64x(bits as i64)) }
        }
        #[inline(always)]
        fn load(from: &[u64; 4]) -> Self {
            let from = from.as_ptr().cast::<__m128i>();
            unsafe { Self(_mm_loadu_si128(from), _mm_loadu_si128(from.add(1))) }
        }
        #[inline(always)]
        fn store(self, to: &mut [u64; 4]) {
            let to = to.as_mut_ptr().cast::<__m128i>();
            unsafe {
                _mm_storeu_si128(to, self.0);
                _mm_storeu_si128(to.add(1), self.1);
            }
        }
        #[inline(always)]
        fn store_numbers(self, to: &mut [f64; 4]) {
            let to = to.as_mut_ptr().cast::<__m128i>();
            unsafe {
                _mm_storeu_si128(to, self.0);
                _mm_storeu_si128(to.add(1), self.1);
            }
        }
        #[inline(always)]
        unsafe fn read(from: *const f64) -> Self {
            let from = from.cast::<__m128i>();
            unsafe { Self(_mm_loadu_si128(from), _mm_loadu_si128(from.add(1))) }
        }
        #[inline(always)]
        unsafe fn read_start(from: *const f64, count: usize) -> Self {
            unsafe {
                let zero = _mm_setzero_si128();
                match count {
                    1 => Self(_mm_loadl_epi64(from.cast()), zero),
                    2 => Self(_mm_loadu_si128(from.cast()), zero),
                    _ => Self(
                        _mm_loadu_si128(from.cast()),
                        _mm_loadl_epi64(from.add(2).cast()),
                    ),
                }
            }
        }
        #[inline(always)]
        unsafe fn read_each([a, b, c, d]: [*const f64; 4]) -> Self {
            unsafe {
                Self(
                    _mm_castpd_si128(_mm_loadh_pd(_mm_load_sd(a), b)),
                    _mm_castpd_si128(_mm_loadh_pd(_mm_load_sd(c), d)),
                )
            }
        }
        #[inline(always)]
        fn and_not(self, b: Self) -> Self {
            unsafe { Self(_mm_andnot_si128(b.0, self.0), _mm_andnot_si128(b.1, self.1)) }
        }
        #[inline(always)]
        fn shr<const N: i32>(self) -> Self {
            unsafe { Self(_mm_srli_epi64::<N>(self.0), _mm_srli_epi64::<N>(self.1)) }
        }
        #[inline(always)]
        fn shl<const N: i32>(self) -> Self {
            unsafe { Self(_mm_slli_epi64::<N>(self.0), _mm_slli_epi64::<N>(self.1)) }
        }
        #[inline(always)]
        fn sub_numbers(self, b: Self) -> Self {
            let sub = |a, b| unsafe {
                _mm_castpd_si128(_mm_sub_pd(_mm_castsi128_pd(a), _mm_castsi128_pd(b)))
            };
            Self(sub(self.0, b.0), sub(self.1, b.1))
        }
        #[inline(always)]
        fn signs(self) -> u64 {
            let signs = |x| unsafe { _mm_movemask_pd(_mm_castsi128_pd(x)) } as u64;
            signs(self.0) | signs(self.1) << 2
        }
    }

    /// Needs AVX2.
    #[cfg(feature = "std")]
    #[derive(Clone, Copy)]
    pub(super) struct Avx2(__m256i);

    #[cfg(feature = "std")]
    macro_rules! avx2 {
        ($($name:ident $intrinsic:ident),*) => {
            $(#[inline(always)]
            fn $name(self, b: Self) -> Self {
                unsafe { Self($intrinsic(self.0, b.0)) }
            })*
        };
    }

    // Safety of the intrinsics: only the functions that `on_this_cpu` compiles for AVX2 use this
    // type, and they run on a CPU that has it.
    #[cfg(feature = "std")]
    impl Four for Avx2 {
        avx2!(and _mm256_and_si256, or _mm256_or_si256, add _mm256_add_epi64,
            sub _mm256_sub_epi64, mul _mm256_mul_epu32, min _mm256_min_epi16,
            max _mm256_max_epi16);

        #[inline(always)]
        fn splat(bits: u64) -> Self {
            unsafe { Self(_mm256_set1_epi64x(bits as i64)) }
        }
        #[inline(always)]
        fn load(from: &[u64; 4]) -> Self {
            unsafe { Self(_mm256_loadu_si256(from.as_ptr().cast())) }
        }
        #[inline(always)]
        fn store(self, to: &mut [u64; 4]) {
            unsafe { _mm256_storeu_si256(to.as_mut_ptr().cast(), self.0) }
        }
        #[inline(always)]
        fn store_numbers(self, to: &mut [f64; 4]) {
            unsafe { _mm256_storeu_si256(to.as_mut_ptr().cast(), self.0) }
        }
        #[inline(always)]
        unsafe fn read(from: *const f64) -> Self {
            unsafe { Self(_mm256_loadu_si256(from.cast())) }
        }
        /// Plain loads: some emulators read all four entries for a masked load.
        #[inline(always)]
        unsafe fn read_start(from: *const f64, count: usize) -> Self {
            unsafe {
                let Sse2(low, high) = Sse2::read_start(from, count);
                Self(_mm256_set_m128i(high, low))
            }
        }
        #[inline(always)]
        unsafe fn read_each([a, b, c, d]: [*const f64; 4]) -> Self {
            unsafe {
                let low = _mm_loadh_pd(_mm_load_sd(a), b);
                let high = _mm_loadh_pd(_mm_load_sd(c), d);
                Self(_mm256_castpd_si256(_mm256_set_m128d(high, low)))
            }
        }
        #[inline(always)]
        fn and_not(self, b: Self) -> Self {
            unsafe { Self(_mm256_andnot_si256(b.0, self.0)) }
        }
        #[inline(always)]
        fn shr<const N: i32>(self) -> Self {
            unsafe { Self(_mm256_srli_epi64::<N>(self.0)) }
        }
        #[inline(always)]
        fn shl<const N: i32>(self) -> Self {
            unsafe { Self(_mm256_slli_epi64::<N>(self.0)) }
        }
        #[inline(always)]
        fn sub_numbers(self, b: Self) -> Self {
            unsafe {
                let (a, b) = (_mm256_castsi256_pd(self.0), _mm256_castsi256_pd(b.0));
                Self(_mm256_castpd_si256(_mm256_sub_pd(a, b)))
            }
        }
        #[inline(always)]
        fn signs(self) -> u64 {
            unsafe { _mm256_movemask_pd(_mm256_castsi256_pd(self.0)) as u64 }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::Four;
    use core::arch::aarch64::*;

    /// Two lanes in each of two registers. Every CPU has NEON.
    #[derive(Clone, Copy)]
    pub(super) struct Neon(uint64x2_t, uint64x2_t);

    #[inline(always)]
    fn min(a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
        unsafe {
            let (a, b) = (vreinterpretq_s16_u64(a), vreinterpretq_s16_u64(b));
            vreinterpretq_u64_s16(vminq_s16(a, b))
        }
    }

    #[inline(always)]
    fn max(a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
        unsafe {
            let (a, b) = (vreinterpretq_s16_u64(a), vreinterpretq_s16_u64(b));
            vreinterpretq_u64_s16(vmaxq_s16(a, b))
        }
    }

    #[inline(always)]
    fn mul(a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
        unsafe { vmull_u32(vmovn_u64(a), vmovn_u64(b)) }
    }

    #[inline(always)]
    fn sub_numbers(a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
        unsafe {
            let (a, b) = (vreinterpretq_f64_u64(a), vreinterpretq_f64_u64(b));
            vreinterpretq_u64_f64(vsubq_f64(a, b))
        }
    }

    macro_rules! neon {
        ($($name:ident $function:ident),*) => {
            $(#[inline(always)]
            fn $name(self, b: Self) -> Self {
                #[allow(unused_unsafe)]
                unsafe { Self($function(self.0, b.0), $function(self.1, b.1)) }
            })*
        };
    }

    // Safety of the intrinsics: NEON is part of the architecture.
    impl Four for Neon {
        neon!(and vandq_u64, and_not vbicq_u64, or vorrq_u64, add vaddq_u64, sub vsubq_u64,
            mul mul, sub_numbers sub_numbers, min min, max max);

        #[inline(always)]
        fn splat(bits: u64) -> Self {
            unsafe { Self(vdupq_n_u64(bits), vdupq_n_u64(bits)) }
        }
        #[inline(always)]
        fn load(from: &[u64; 4]) -> Self {
            let from = from.as_ptr();
            unsafe { Self(vld1q_u64(from), vld1q_u64(from.add(2))) }
        }
        #[inline(always)]
        fn store(self, to: &mut [u64; 4]) {
            let to = to.as_mut_ptr();
            unsafe {
                vst1q_u64(to, self.0);
                vst1q_u64(to.add(2), self.1);
            }
        }
        #[inline(always)]
        fn store_numbers(self, to: &mut [f64; 4]) {
            let to = to.as_mut_ptr().cast::<u64>();
            unsafe {
                vst1q_u64(to, self.0);
                vst1q_u64(to.add(2), self.1);
            }
        }
        #[inline(always)]
        unsafe fn read(from: *const f64) -> Self {
            let from = from.cast::<u64>();
            unsafe { Self(vld1q_u64(from), vld1q_u64(from.add(2))) }
        }
        #[inline(always)]
        unsafe fn read_start(from: *const f64, count: usize) -> Self {
            let from = from.cast::<u64>();
            unsafe {
                let zero = vdupq_n_u64(0);
                match count {
                    1 => Self(vld1q_lane_u64::<0>(from, zero), zero),
                    2 => Self(vld1q_u64(from), zero),
                    _ => Self(vld1q_u64(from), vld1q_lane_u64::<0>(from.add(2), zero)),
                }
            }
        }
        #[inline(always)]
        unsafe fn read_each(from: [*const f64; 4]) -> Self {
            let [a, b, c, d] = from.map(|from| from.cast::<u64>());
            unsafe {
                Self(
                    vld1q_lane_u64::<1>(b, vld1q_dup_u64(a)),
                    vld1q_lane_u64::<1>(d, vld1q_dup_u64(c)),
                )
            }
        }
        #[inline(always)]
        fn shr<const N: i32>(self) -> Self {
            unsafe { Self(vshrq_n_u64::<N>(self.0), vshrq_n_u64::<N>(self.1)) }
        }
        #[inline(always)]
        fn shl<const N: i32>(self) -> Self {
            unsafe { Self(vshlq_n_u64::<N>(self.0), vshlq_n_u64::<N>(self.1)) }
        }
        #[inline(always)]
        fn signs(self) -> u64 {
            unsafe {
                // The sign of each lane is bit 31 of its upper half. It moves to bit 0 to 3.
                let halves = vcombine_u32(vshrn_n_u64::<32>(self.0), vshrn_n_u64::<32>(self.1));
                let place = vld1q_s32([-31, -30, -29, -28].as_ptr());
                u64::from(vaddvq_u32(vshlq_u32(
                    vandq_u32(halves, vdupq_n_u32(1 << 31)),
                    place,
                )))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::siam::ldexp_f64;
    use alloc::vec;

    /// The exponent field of the lowest bit of `x`, or that of all numbers for a tiny one.
    fn lowest(x: f64) -> i32 {
        let field = (x.to_bits() >> 52) as i32 & 0x7ff;
        let fraction = x.to_bits() & ((1 << 52) - 1);
        let bit = if fraction == 0 {
            52
        } else {
            fraction.trailing_zeros() as i32
        };
        if field < TINY { -51 } else { field - 52 + bit }
    }

    /// Zeros, tiny and huge numbers, and numbers with few and with many bits.
    fn numbers(len: usize, seed: u64) -> Vec<f64> {
        let mut state = seed | 1;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        (0..len)
            .map(|_| {
                let bits = next();
                let sign = bits & SIGN;
                let fraction = next() & ((1 << 52) - 1) & (u64::MAX << (next() % 53));
                let field = match bits % 16 {
                    0..5 => return f64::from_bits(sign),
                    5 => 0,
                    6 => 1 + bits / 16 % 60,
                    7 => 2000 + bits / 16 % 47,
                    _ => 990 + bits / 16 % 40,
                };
                f64::from_bits(sign | field << 52 | fraction)
            })
            .collect()
    }

    /// What [`Fields`] has to say about `entries`, and their number.
    fn expected(entries: &[f64]) -> Option<(Fields, usize)> {
        let nonzero: Vec<f64> = entries.iter().copied().filter(|x| *x != 0.0).collect();
        let field = |x: &f64| (x.to_bits() >> 52) as i32 & 0x7ff;
        let least = nonzero.iter().map(field).min()?;
        let top = nonzero.iter().map(field).max()?;
        let bottom = nonzero.iter().copied().map(lowest).min()?;
        Some((Fields { top, least, bottom }, nonzero.len()))
    }

    fn assert_sets(groups: &[Group], sets: &[Vec<f64>], what: &str) {
        let counts = groups.iter().flat_map(|group| group.count);
        for (i, ((got, count), set)) in fields(groups).zip(counts).zip(sets).enumerate() {
            let want = expected(set);
            assert_eq!(count as usize, want.map_or(0, |(_, n)| n), "{what}, {i}");
            assert_eq!(got.is_some(), want.is_some(), "{what}, set {i}");
            let (Some(got), Some((want, _))) = (got, want) else {
                continue;
            };
            assert_eq!(got.top, want.top, "{what}, set {i}");
            // The field of a power of two may be given as the one before.
            assert!((want.least - 1..=want.least).contains(&got.least), "{what}");
            if got.has_exact_bottom() {
                assert_eq!(got.bottom, want.bottom, "{what}, set {i}");
            } else {
                assert_eq!(got.bottom, -51, "{what}, set {i}");
            }
        }
    }

    /// Results of a kernel on every instruction set.
    macro_rules! each {
        ($name:ident, $kernel:ident, $($arg:expr),*) => {
            [
                ("this CPU", $name($($arg),*)),
                ("baseline", $kernel::<Baseline>($($arg),*)),
                ("plain", $kernel::<Plain>($($arg),*)),
            ]
        };
    }

    #[test]
    fn statistics_of_columns_and_rows() {
        for m in (1..=9).chain([16, 17, 33]) {
            for k in (1..=9).chain([31, 64]) {
                let a = numbers(m * k, (m * 100 + k) as u64);
                let columns_of_a: Vec<Vec<f64>> = (0..k)
                    .map(|t| a.iter().skip(t).step_by(k).copied().collect())
                    .collect();
                let rows_of_a: Vec<Vec<f64>> = a.chunks(k).map(<[f64]>::to_vec).collect();
                let of_columns = |f: fn(&[f64], usize, &mut [Group])| {
                    let mut groups = vec![Group::EMPTY; k.div_ceil(4)];
                    f(&a, k, &mut groups);
                    groups
                };
                let of_rows = |f: fn(&[f64], usize, &mut [Group])| {
                    let mut groups = vec![Group::EMPTY; m.div_ceil(4)];
                    f(&a, k, &mut groups);
                    groups
                };
                assert_sets(&of_columns(columns), &columns_of_a, "columns");
                assert_sets(
                    &of_columns(columns_with::<Baseline>),
                    &columns_of_a,
                    "baseline",
                );
                assert_sets(&of_columns(columns_with::<Plain>), &columns_of_a, "plain");
                assert_sets(&of_rows(rows), &rows_of_a, "rows");
                assert_sets(&of_rows(rows_with::<Baseline>), &rows_of_a, "baseline");
                assert_sets(&of_rows(rows_with::<Plain>), &rows_of_a, "plain");
                for (isa, group) in each!(whole, whole_with, &a) {
                    assert_sets(&[group], core::slice::from_ref(&a), isa);
                }
            }
        }
    }

    #[test]
    fn statistics_of_parts_add_up() {
        let (m, k) = (23, 7);
        let a = numbers(m * k, 5);
        let mut groups = vec![Group::EMPTY; 2];
        for part in a.chunks(5 * k) {
            let mut more = vec![Group::EMPTY; 2];
            columns(part, k, &mut more);
            groups
                .iter_mut()
                .zip(&more)
                .for_each(|(all, part)| all.add(part));
        }
        let sets: Vec<Vec<f64>> = (0..k)
            .map(|t| a.iter().skip(t).step_by(k).copied().collect())
            .collect();
        assert_sets(&groups, &sets, "parts");
        let starts = starts(&groups, k);
        assert_eq!(starts.len(), k + 1);
        for (t, set) in sets.iter().enumerate() {
            let count = set.iter().filter(|x| **x != 0.0).count();
            assert_eq!(starts[t + 1] - starts[t], count);
        }
    }

    #[test]
    fn bounds_and_scales_of_products() {
        for seed in 0..400 {
            let (m, k, n) = (1 + seed % 5, 1 + seed % 13, 1 + seed % 3);
            let mut a = numbers(m * k, 2 * seed as u64 + 1);
            let mut b = numbers(k * n, 3 * seed as u64 + 7);
            if seed % 2 == 0 {
                // Numbers of similar size have scales.
                let near = |x: &mut f64| {
                    let fraction = x.to_bits() & (SIGN | ((1 << 52) - (1 << 32)));
                    *x = if *x == 0.0 {
                        0.0
                    } else {
                        f64::from_bits(fraction | 1023 << 52)
                    };
                };
                a.iter_mut().for_each(near);
                b.iter_mut().for_each(near);
            }
            let mut groups_a = vec![Group::EMPTY; k.div_ceil(4)];
            let mut groups_b = groups_a.clone();
            columns(&a, k, &mut groups_a);
            rows(&b, n, &mut groups_b);

            let is_tiny = |x: &f64| *x != 0.0 && x.abs() <= ldexp_f64(1.0, TINY - 1023);
            let mut want = Bounds {
                finite: true,
                tiny: a.iter().chain(&b).any(is_tiny),
                bottom: 0x7fff,
                ..Bounds::default()
            };
            for t in 0..k {
                let column: Vec<f64> = a.iter().skip(t).step_by(k).copied().collect();
                let (x, y) = (expected(&column), expected(&b[t * n..][..n]));
                if let (Some((x, count_x)), Some((y, count_y))) = (x, y) {
                    want.pairs += 1;
                    want.products += (count_x * count_y) as u64;
                    want.entries += count_x as u64;
                    want.top = want.top.max(x.top + y.top);
                    want.bottom = want.bottom.min(x.bottom + y.bottom);
                }
            }
            for (isa, got) in each!(bounds, bounds_with, &groups_a, &groups_b) {
                assert!(got.bottom <= want.bottom, "{isa}");
                assert!(got.bottom == want.bottom || want.tiny, "{isa}");
                want.bottom = got.bottom;
                assert_eq!(got, want, "{isa}");
            }
            if want.pairs == 0 || want.tiny {
                continue;
            }

            let mut to_a = vec![[f64::NAN; 4]; groups_a.len()];
            let mut to_b = to_a.clone();
            let (x, y, low) = (&groups_a, &groups_b, want.bottom);
            let short = each!(scales, scales_with, x, y, low, &mut to_a, &mut to_b);
            assert!(short.iter().all(|(_, is_short)| *is_short == short[0].1));
            assert!(short[0].1 || seed % 2 == 1);
            if !short[0].1 {
                continue;
            }
            for t in 0..k {
                let (scale_a, scale_b) = (to_a[t / 4][t % 4], to_b[t / 4][t % 4]);
                let limit = ldexp_f64(1.0, 63);
                let integer = |x: f64| x.abs() < limit && x == x as i64 as f64;
                assert!((0..m).all(|i| integer(a[i * k + t] * scale_a)));
                assert!((0..n).all(|j| integer(b[t * n + j] * scale_b)));
                let meets =
                    expected(&b[t * n..][..n]).is_some() && (0..m).any(|i| a[i * k + t] != 0.0);
                let field = |x: f64| (x.to_bits() >> 52) as i32;
                if meets {
                    assert_eq!(field(scale_a) + field(scale_b), 2 * 2046 - low);
                } else {
                    assert_eq!((scale_a, scale_b), (0.0, 0.0));
                }
            }
        }
    }

    #[test]
    fn numbers_that_are_not_finite() {
        for x in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN, -f64::NAN] {
            for at in 0..11 {
                let mut a = [1.0; 11];
                a[at] = x;
                let zeros = [0.0; 11];
                for (a, b) in [(&a, &zeros), (&zeros, &a)] {
                    let mut groups = [[Group::EMPTY; 3]; 2];
                    columns(a, 11, &mut groups[0]);
                    rows(b, 1, &mut groups[1]);
                    let [columns, rows] = &groups;
                    for (isa, got) in each!(bounds, bounds_with, columns, rows) {
                        assert!(!got.finite, "{isa}");
                    }
                    let (a, b) = ([whole(a)], [whole(b)]);
                    assert!(!bounds(&a, &b).finite);
                }
            }
        }
    }

    #[test]
    fn marks_of_nonzero_entries() {
        let entries = numbers(200, 11);
        for len in 0..200 {
            for width in [1, 3, 4, 5, 42, 63, 64] {
                let entries = &entries[..len];
                let words: Vec<u64> = entries
                    .chunks(width)
                    .map(|part| {
                        let bit = |(i, x): (usize, &f64)| u64::from(*x != 0.0) << i;
                        part.iter().enumerate().map(bit).sum()
                    })
                    .collect();
                for f in [marks, marks_with::<Baseline>, marks_with::<Plain>] {
                    let mut got = vec![7; 3];
                    f(entries, width, &mut got);
                    assert_eq!(got, words, "length {len}, width {width}");
                }
                let mut positions = Vec::new();
                for_each_mark(&words, |at| positions.push(at));
                let nonzero = (0..len).filter(|&i| entries[i] != 0.0);
                let want: Vec<usize> = nonzero.map(|i| i / width * 64 + i % width).collect();
                assert_eq!(positions, want);
            }
        }
    }
}
