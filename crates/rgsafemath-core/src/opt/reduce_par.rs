// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Optional schedules for the certified float64 norm and dot.
//!
//! [`crate::blue_norm2`] and [`crate::dot2`] stay on the calling thread.
//! [`ReduceShare::Lanes`] gives each worker lanes of the 16-lane topology and
//! keeps those bits.
//! [`ReduceLaneSplit::Auto`] is the default lane split.
//! One or two workers use 8-lane groups when AVX-512F is present.
//! A larger request uses 4-lane groups, and at most four of those workers run.
//! [`ReduceLaneSplit::Requested`] runs up to 16 lane workers.
//! [`ReduceShare::Blocks`] gives each worker a contiguous block.
//! Merging blocks can change the low bits.
//! Without feature `par` every schedule runs the default kernel.

pub use crate::eft::ProductFloor;
use crate::eft::{Sum2, dot_block, dot2, finish_dot, reduce_lanes16, two_prod_fma, two_sum};
use crate::siam::{blue_norm2, norm_block, norm_finish};

/// How workers share a certified reduction.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum ReduceShare {
    /// The calling thread runs the default kernel.
    Serial = 0,
    /// Each worker owns lanes of the 16-lane topology.
    /// The result keeps the bits of the default kernel.
    /// [`ReduceLaneSplit`] chooses how many workers share those lanes.
    Lanes = 1,
    /// Each worker owns a contiguous block.
    /// The merge of those blocks can change the low bits.
    Blocks = 2,
}

/// Arithmetic of a reduction.
/// The dot block uses Knuth's two-sum for [`ReduceProof::Proved`] and
/// [`ReduceProof::Knuth`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum ReduceProof {
    /// The block uses the pass of the default kernel.
    Proved = 0,
    /// The block uses Knuth's two-sum on every lane step.
    /// The serial dot keeps the previous two-sum tail.
    Knuth = 1,
    /// The dot runs the dominating product-step kernel on the calling thread.
    /// That kernel keeps the bits of [`dot2`].
    /// The norm keeps the pass of [`blue_norm2`].
    Dominating = 2,
}

/// How lane workers share the 16-lane topology.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum ReduceLaneSplit {
    /// Each worker keeps an AVX-512 or AVX2 group.
    /// At most four lane workers run on a SIMD build.
    Auto = 0,
    /// The requested worker count runs, up to 16.
    /// A share narrower than a SIMD group uses the scalar loop.
    Requested = 1,
}

/// Order in which block accumulators are merged.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum ReduceMerge {
    /// Merge blocks in increasing index order.
    Index = 0,
    /// Merge neighboring blocks in a binary tree.
    Pairwise = 1,
}

/// Cache level filled by a software prefetch.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum ReducePrefetch {
    /// Keep the line in every cache level.
    T0 = 0,
    /// Keep the line in L2 and above.
    T1 = 1,
    /// Keep the line in L3.
    T2 = 2,
    /// Non-temporal prefetch.
    Nta = 3,
}

/// How many 16-element steps one turn of the AVX-512 norm tail loads.
/// Both forms add each lane's squares in the same order.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum ReduceNormTail {
    /// One 16-element step per turn.
    OneStep = 0,
    /// Two 16-element steps per turn.
    TwoStep = 1,
}

/// Default aligned entries on Knuth's two-sum before a proved tail.
pub const DEFAULT_TWOSUM_PREFIX: usize = 256;
/// The earlier two-sum prefix, still selectable.
pub const LONG_TWOSUM_PREFIX: usize = 2048;

/// Choices for [`blue_norm2_with`] and [`dot2_with`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReduceOptions {
    /// Worker schedule.
    pub share: ReduceShare,
    /// Arithmetic of a block worker or of the dominating dot.
    pub proof: ReduceProof,
    /// Split of the lane workers.
    pub lane_split: ReduceLaneSplit,
    /// Merge order of block accumulators.
    pub merge: ReduceMerge,
    /// Worker count. Zero uses the pool.
    pub workers: u32,
    /// Length below which the default serial kernel runs.
    pub parallel_from: usize,
    /// Elements in one block. Zero splits the vector evenly.
    pub block_elems: usize,
    /// Bytes ahead to prefetch. Zero disables prefetch.
    /// The serial AVX-512 and AVX2 kernels use it when [`ReduceShare::Serial`] runs.
    pub prefetch_bytes: u32,
    /// Cache level of that prefetch.
    pub prefetch: ReducePrefetch,
    /// Aligned entries that stay on Knuth's two-sum before a proved tail.
    /// The value is rounded down to a multiple of 16 and is at least 16.
    /// [`DEFAULT_TWOSUM_PREFIX`] is 256 and [`LONG_TWOSUM_PREFIX`] is 2048.
    /// A later chunk that fails the proof still returns to two-sum.
    pub twosum_prefix: usize,
    /// Steps in one turn of the AVX-512 norm tail.
    pub norm_tail: ReduceNormTail,
    /// Product-floor choice of the serial AVX-512 dominating dot.
    /// [`ProductFloor::DEFAULT`] is the choice used by [`dot2`].
    /// The serial dot honors another choice.
    /// A lane share and a block share stay on Knuth's two-sum.
    pub product_floor: ProductFloor,
}

impl Default for ReduceOptions {
    fn default() -> Self {
        Self {
            share: ReduceShare::Serial,
            proof: ReduceProof::Proved,
            lane_split: ReduceLaneSplit::Auto,
            merge: ReduceMerge::Index,
            workers: 0,
            parallel_from: 16_384,
            block_elems: 0,
            prefetch_bytes: 0,
            prefetch: ReducePrefetch::T0,
            twosum_prefix: DEFAULT_TWOSUM_PREFIX,
            norm_tail: ReduceNormTail::TwoStep,
            product_floor: ProductFloor::DEFAULT,
        }
    }
}

impl ReduceOptions {
    /// Options for one schedule, with the other fields at their defaults.
    #[must_use]
    pub fn new(share: ReduceShare) -> Self {
        Self {
            share,
            ..Self::default()
        }
    }
}

/// Certified Euclidean norm under [`ReduceOptions`].
///
/// [`ReduceShare::Serial`] and [`ReduceShare::Lanes`] keep the bits of
/// [`blue_norm2`].
#[must_use]
pub fn blue_norm2_with(x: &[f64], opts: ReduceOptions) -> f64 {
    if !shared(x.len(), opts) {
        return serial_norm(x, opts);
    }
    match opts.share {
        ReduceShare::Serial => serial_norm(x, opts),
        ReduceShare::Lanes => lane_norm(x, opts),
        ReduceShare::Blocks => block_norm(x, opts),
    }
}

/// Certified dot product under [`ReduceOptions`].
///
/// [`ReduceShare::Serial`] and [`ReduceShare::Lanes`] keep the bits of
/// [`dot2`].
///
/// # Panics
/// If the slices differ in length.
#[must_use]
pub fn dot2_with(x: &[f64], y: &[f64], opts: ReduceOptions) -> f64 {
    assert_eq!(x.len(), y.len(), "dot2_with: slice lengths differ");
    if opts.proof == ReduceProof::Dominating {
        return serial_dot(x, y, opts);
    }
    if !shared(x.len(), opts) {
        return serial_dot(x, y, opts);
    }
    match opts.share {
        ReduceShare::Serial => serial_dot(x, y, opts),
        ReduceShare::Lanes => lane_dot(x, y, opts),
        ReduceShare::Blocks => block_dot(x, y, opts),
    }
}

/// The calling thread's norm, with an optional prefetch.
fn serial_norm(x: &[f64], opts: ReduceOptions) -> f64 {
    let ahead = (opts.prefetch_bytes / 8) as usize;
    let two_step = opts.norm_tail == ReduceNormTail::TwoStep;
    if ahead == 0 && two_step && opts.twosum_prefix == DEFAULT_TWOSUM_PREFIX {
        return blue_norm2(x);
    }
    crate::siam::blue_norm2_tuned(x, ahead, opts.prefetch as u32, opts.twosum_prefix, two_step)
}

/// The calling thread's dot, with the chosen proof and an optional prefetch.
/// [`ReduceProof::Knuth`] keeps the previous two-sum tail.
/// [`ReduceProof::Proved`] runs [`dot2`] when the prefix is the default.
/// A prefetch on that proof stays on the proved tail.
/// [`ReduceProof::Dominating`] runs the proved tail with `twosum_prefix`.
fn serial_dot(x: &[f64], y: &[f64], opts: ReduceOptions) -> f64 {
    let ahead = (opts.prefetch_bytes / 8) as usize;
    let hint = opts.prefetch as u32;
    if opts.proof == ReduceProof::Knuth {
        return crate::eft::dot2_serial(
            x,
            y,
            false,
            ahead,
            hint,
            opts.twosum_prefix,
            opts.product_floor,
        );
    }
    if ahead == 0
        && opts.proof != ReduceProof::Dominating
        && opts.twosum_prefix == DEFAULT_TWOSUM_PREFIX
        && opts.product_floor == ProductFloor::DEFAULT
    {
        return dot2(x, y);
    }
    crate::eft::dot2_serial(
        x,
        y,
        true,
        ahead,
        hint,
        opts.twosum_prefix,
        opts.product_floor,
    )
}

fn shared(n: usize, opts: ReduceOptions) -> bool {
    cfg!(all(feature = "par", not(target_arch = "wasm32")))
        && opts.share != ReduceShare::Serial
        && n >= 16
        && n >= opts.parallel_from
}

fn worker_count(opts: ReduceOptions) -> usize {
    #[cfg(all(feature = "par", not(target_arch = "wasm32")))]
    {
        let pool = rayon::current_num_threads().max(1);
        let asked = if opts.workers == 0 {
            pool
        } else {
            opts.workers as usize
        };
        asked.clamp(1, pool)
    }
    #[cfg(any(not(feature = "par"), target_arch = "wasm32"))]
    {
        let _ = opts;
        1
    }
}

#[inline(always)]
fn prefetch_at(x: &[f64], index: usize, hint: ReducePrefetch) {
    if index >= x.len() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use core::arch::x86_64::{
            _MM_HINT_NTA, _MM_HINT_T0, _MM_HINT_T1, _MM_HINT_T2, _mm_prefetch,
        };
        let p = x.as_ptr().add(index) as *const i8;
        match hint {
            ReducePrefetch::T0 => _mm_prefetch::<_MM_HINT_T0>(p),
            ReducePrefetch::T1 => _mm_prefetch::<_MM_HINT_T1>(p),
            ReducePrefetch::T2 => _mm_prefetch::<_MM_HINT_T2>(p),
            ReducePrefetch::Nta => _mm_prefetch::<_MM_HINT_NTA>(p),
        }
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let ptr = x.as_ptr().add(index);
        match hint {
            ReducePrefetch::T0 => {
                core::arch::asm!(
                    "prfm pldl1keep, [{ptr}]",
                    ptr = in(reg) ptr,
                    options(readonly, nostack, preserves_flags)
                );
            }
            ReducePrefetch::T1 => {
                core::arch::asm!(
                    "prfm pldl2keep, [{ptr}]",
                    ptr = in(reg) ptr,
                    options(readonly, nostack, preserves_flags)
                );
            }
            ReducePrefetch::T2 => {
                core::arch::asm!(
                    "prfm pldl3keep, [{ptr}]",
                    ptr = in(reg) ptr,
                    options(readonly, nostack, preserves_flags)
                );
            }
            ReducePrefetch::Nta => {
                core::arch::asm!(
                    "prfm pldl1strm, [{ptr}]",
                    ptr = in(reg) ptr,
                    options(readonly, nostack, preserves_flags)
                );
            }
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = (x, hint);
    }
}

/// Call `visit` on the first element of each cache line covering
/// `[start + ahead, end + ahead)`.
/// A span that crosses a line, such as lanes 5..10, names both lines.
#[cfg(test)]
fn for_each_span_line(start: usize, end: usize, ahead: usize, mut visit: impl FnMut(usize)) {
    if ahead == 0 || start >= end {
        return;
    }
    let first = start.saturating_add(ahead);
    let last = (end - 1).saturating_add(ahead);
    let mut j = first - (first % 8);
    loop {
        visit(j);
        if last - j < 8 {
            break;
        }
        j += 8;
    }
}

#[inline(always)]
fn prefetch_span(x: &[f64], start: usize, end: usize, ahead: usize, hint: ReducePrefetch) {
    if ahead == 0 || start >= end {
        return;
    }
    let first = start.saturating_add(ahead);
    let last = (end - 1).saturating_add(ahead);
    let mut j = first & !7;
    loop {
        prefetch_at(x, j, hint);
        if last.wrapping_sub(j) < 8 {
            break;
        }
        j += 8;
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[inline(always)]
fn prefetch_ahead(x: &[f64], index: usize, ahead: usize, hint: ReducePrefetch) {
    if ahead == 0 {
        return;
    }
    prefetch_at(x, index.saturating_add(ahead), hint);
}

/// Warm one cache line at a time.
/// A block that fits in one stream's half of L1 is warmed through.
/// A longer block gets that lead-in, and the sequential kernel takes the rest.
fn prefetch_lead(x: &[f64], ahead: usize, hint: ReducePrefetch) {
    let limit = x.len().min(crate::l1_stream_elems().max(ahead));
    let mut j = 0usize;
    while j < limit {
        prefetch_at(x, j, hint);
        j += 8;
    }
}

#[derive(Clone, Copy)]
struct Lanes {
    p: [f64; 16],
    c: [f64; 16],
    maxv: f64,
}

impl Lanes {
    fn new() -> Self {
        Self {
            p: [0.0; 16],
            c: [0.0; 16],
            maxv: 0.0,
        }
    }
}

/// Width of one SIMD lane group for this request.
/// AVX-512F keeps 8-lane groups while two of them cover the request.
/// AVX2 keeps 4-lane groups. A scalar build keeps one lane.
fn atom_width(workers: usize) -> usize {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        let isa = crate::eft::isa_flags();
        if isa.avx512f && workers <= 2 {
            return 8;
        }
        if (isa.avx2 && isa.fma) || isa.avx512f {
            return 4;
        }
    }
    let _ = workers;
    1
}

/// Contiguous lane spans covering `0..16`.
/// Each span is a whole number of SIMD groups, so the worker stays on that kernel.
fn lane_spans(workers: usize, split: ReduceLaneSplit) -> alloc::vec::Vec<(usize, usize)> {
    if split == ReduceLaneSplit::Requested {
        let workers = workers.clamp(1, 16);
        return (0..workers)
            .map(|w| (w * 16 / workers, (w + 1) * 16 / workers))
            .collect();
    }
    let atom = atom_width(workers);
    let atoms = 16 / atom;
    let workers = workers.max(1).min(atoms);
    let base = atoms / workers;
    let extra = atoms % workers;
    let mut spans = alloc::vec::Vec::with_capacity(workers);
    let mut at = 0usize;
    for w in 0..workers {
        let count = base + usize::from(w < extra);
        let lo = at * atom;
        at += count;
        spans.push((lo, at * atom));
    }
    spans
}

/// Step that splits a span the SIMD kernels do not own as one group.
/// Zero means `lo..hi` is already one kernel, or it is scalar.
fn piece_step(lo: usize, hi: usize) -> usize {
    let (avx512f, avx2_fma) = simd_pair();
    piece_step_isa(lo, hi, avx512f, avx2_fma)
}

fn simd_pair() -> (bool, bool) {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        let isa = crate::eft::isa_flags();
        (isa.avx512f, isa.avx2 && isa.fma)
    }
    #[cfg(not(all(feature = "std", target_arch = "x86_64")))]
    {
        (false, false)
    }
}

/// `8` keeps a wider AVX-512 span in 8-lane groups.
/// An 8-lane span is one AVX-512 group, and two AVX2 groups when AVX-512 is absent.
fn piece_step_isa(lo: usize, hi: usize, avx512f: bool, avx2_fma: bool) -> usize {
    let width = hi.saturating_sub(lo);
    if avx512f && width > 8 && lo.is_multiple_of(8) && hi.is_multiple_of(8) {
        return 8;
    }
    if avx2_fma
        && width > 4
        && !(width == 8 && avx512f)
        && lo.is_multiple_of(4)
        && hi.is_multiple_of(4)
    {
        return 4;
    }
    0
}

fn fold_pieces(lo: usize, hi: usize, mut one: impl FnMut(usize, usize) -> Lanes) -> Lanes {
    let step = piece_step(lo, hi);
    if step == 0 {
        return one(lo, hi);
    }
    let mut acc = Lanes::new();
    let mut k = lo;
    while k < hi {
        let end = (k + step).min(hi);
        let part = one(k, end);
        acc.p[k..end].copy_from_slice(&part.p[k..end]);
        acc.c[k..end].copy_from_slice(&part.c[k..end]);
        if part.maxv > acc.maxv {
            acc.maxv = part.maxv;
        }
        k = end;
    }
    acc
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn lanes8_avx512(
    x: &[f64],
    y: Option<&[f64]>,
    base: usize,
    ahead: usize,
    hint: ReducePrefetch,
) -> Lanes {
    use core::arch::x86_64::{
        _mm512_add_pd, _mm512_andnot_pd, _mm512_fmsub_pd, _mm512_loadu_pd, _mm512_max_pd,
        _mm512_mul_pd, _mm512_set1_pd, _mm512_setzero_pd, _mm512_storeu_pd, _mm512_sub_pd,
    };
    let n = x.len();
    let mut p = _mm512_setzero_pd();
    let mut c = _mm512_setzero_pd();
    let mut m = _mm512_setzero_pd();
    let sign = _mm512_set1_pd(-0.0);
    let mut i = 0usize;
    while i + 16 <= n {
        prefetch_ahead(x, i + base, ahead, hint);
        unsafe {
            let a = _mm512_loadu_pd(x.as_ptr().add(i + base));
            let b = match y {
                Some(yy) => {
                    prefetch_ahead(yy, i + base, ahead, hint);
                    _mm512_loadu_pd(yy.as_ptr().add(i + base))
                }
                None => a,
            };
            m = _mm512_max_pd(m, _mm512_andnot_pd(sign, a));
            let h = _mm512_mul_pd(a, b);
            let r = _mm512_fmsub_pd(a, b, h);
            let t = _mm512_add_pd(p, h);
            let z = _mm512_sub_pd(t, p);
            let q = _mm512_add_pd(_mm512_sub_pd(p, _mm512_sub_pd(t, z)), _mm512_sub_pd(h, z));
            c = _mm512_add_pd(c, _mm512_add_pd(q, r));
            p = t;
        }
        i += 16;
    }
    if i + 8 <= n && base == 0 {
        prefetch_ahead(x, i, ahead, hint);
        if let Some(yy) = y {
            prefetch_ahead(yy, i, ahead, hint);
        }
        unsafe {
            let a = _mm512_loadu_pd(x.as_ptr().add(i));
            let b = match y {
                Some(yy) => _mm512_loadu_pd(yy.as_ptr().add(i)),
                None => a,
            };
            m = _mm512_max_pd(m, _mm512_andnot_pd(sign, a));
            let h = _mm512_mul_pd(a, b);
            let r = _mm512_fmsub_pd(a, b, h);
            let t = _mm512_add_pd(p, h);
            let z = _mm512_sub_pd(t, p);
            let q = _mm512_add_pd(_mm512_sub_pd(p, _mm512_sub_pd(t, z)), _mm512_sub_pd(h, z));
            c = _mm512_add_pd(c, _mm512_add_pd(q, r));
            p = t;
        }
    }
    let mut out = Lanes::new();
    let mut mv = [0.0_f64; 8];
    unsafe {
        _mm512_storeu_pd(out.p.as_mut_ptr().add(base), p);
        _mm512_storeu_pd(out.c.as_mut_ptr().add(base), c);
        _mm512_storeu_pd(mv.as_mut_ptr(), m);
    }
    for &v in &mv {
        if v > out.maxv {
            out.maxv = v;
        }
    }
    out
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn lanes4_avx2(
    x: &[f64],
    y: Option<&[f64]>,
    base: usize,
    ahead: usize,
    hint: ReducePrefetch,
) -> Lanes {
    use core::arch::x86_64::{
        _mm256_add_pd, _mm256_andnot_pd, _mm256_fmsub_pd, _mm256_loadu_pd, _mm256_max_pd,
        _mm256_mul_pd, _mm256_set1_pd, _mm256_setzero_pd, _mm256_storeu_pd, _mm256_sub_pd,
    };
    let n = x.len();
    let mut p = _mm256_setzero_pd();
    let mut c = _mm256_setzero_pd();
    let mut m = _mm256_setzero_pd();
    let sign = _mm256_set1_pd(-0.0);
    let mut i = 0usize;
    while i + 16 <= n {
        prefetch_ahead(x, i + base, ahead, hint);
        unsafe {
            let a = _mm256_loadu_pd(x.as_ptr().add(i + base));
            let b = match y {
                Some(yy) => {
                    prefetch_ahead(yy, i + base, ahead, hint);
                    _mm256_loadu_pd(yy.as_ptr().add(i + base))
                }
                None => a,
            };
            m = _mm256_max_pd(m, _mm256_andnot_pd(sign, a));
            let h = _mm256_mul_pd(a, b);
            let r = _mm256_fmsub_pd(a, b, h);
            let t = _mm256_add_pd(p, h);
            let z = _mm256_sub_pd(t, p);
            let q = _mm256_add_pd(_mm256_sub_pd(p, _mm256_sub_pd(t, z)), _mm256_sub_pd(h, z));
            c = _mm256_add_pd(c, _mm256_add_pd(q, r));
            p = t;
        }
        i += 16;
    }
    if i + 8 <= n && base < 8 {
        prefetch_ahead(x, i + base, ahead, hint);
        if let Some(yy) = y {
            prefetch_ahead(yy, i + base, ahead, hint);
        }
        unsafe {
            let a = _mm256_loadu_pd(x.as_ptr().add(i + base));
            let b = match y {
                Some(yy) => _mm256_loadu_pd(yy.as_ptr().add(i + base)),
                None => a,
            };
            m = _mm256_max_pd(m, _mm256_andnot_pd(sign, a));
            let h = _mm256_mul_pd(a, b);
            let r = _mm256_fmsub_pd(a, b, h);
            let t = _mm256_add_pd(p, h);
            let z = _mm256_sub_pd(t, p);
            let q = _mm256_add_pd(_mm256_sub_pd(p, _mm256_sub_pd(t, z)), _mm256_sub_pd(h, z));
            c = _mm256_add_pd(c, _mm256_add_pd(q, r));
            p = t;
        }
    }
    let mut out = Lanes::new();
    let mut mv = [0.0_f64; 4];
    unsafe {
        _mm256_storeu_pd(out.p.as_mut_ptr().add(base), p);
        _mm256_storeu_pd(out.c.as_mut_ptr().add(base), c);
        _mm256_storeu_pd(mv.as_mut_ptr(), m);
    }
    for &v in &mv {
        if v > out.maxv {
            out.maxv = v;
        }
    }
    out
}

fn norm_lanes(x: &[f64], lo: usize, hi: usize, ahead: usize, hint: ReducePrefetch) -> Lanes {
    if piece_step(lo, hi) != 0 {
        return fold_pieces(lo, hi, |a, b| norm_one(x, a, b, ahead, hint));
    }
    norm_one(x, lo, hi, ahead, hint)
}

fn norm_one(x: &[f64], lo: usize, hi: usize, ahead: usize, hint: ReducePrefetch) -> Lanes {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        let isa = crate::eft::isa_flags();
        if hi - lo == 8 && isa.avx512f {
            // Safety: the cached check confirmed AVX-512F.
            return unsafe { lanes8_avx512(x, None, lo, ahead, hint) };
        }
        if hi - lo == 4 && isa.avx2 && isa.fma {
            // Safety: the cached check confirmed AVX2 + FMA.
            return unsafe { lanes4_avx2(x, None, lo, ahead, hint) };
        }
    }
    let n = x.len();
    let mut out = Lanes::new();
    let mut i = 0usize;
    while i + 16 <= n {
        prefetch_span(x, i + lo, i + hi, ahead, hint);
        for k in lo..hi {
            let v = x[i + k];
            let av = v.abs();
            if av > out.maxv {
                out.maxv = av;
            }
            let (h, r) = two_prod_fma(v, v);
            let (t, q) = two_sum(out.p[k], h);
            out.p[k] = t;
            out.c[k] += q + r;
        }
        i += 16;
    }
    if i + 8 <= n {
        for k in lo..hi.min(8) {
            let v = x[i + k];
            let av = v.abs();
            if av > out.maxv {
                out.maxv = av;
            }
            let (h, r) = two_prod_fma(v, v);
            let (t, q) = two_sum(out.p[k], h);
            out.p[k] = t;
            out.c[k] += q + r;
        }
    }
    out
}

fn dot_lanes(
    x: &[f64],
    y: &[f64],
    lo: usize,
    hi: usize,
    ahead: usize,
    hint: ReducePrefetch,
) -> Lanes {
    if piece_step(lo, hi) != 0 {
        return fold_pieces(lo, hi, |a, b| dot_one(x, y, a, b, ahead, hint));
    }
    dot_one(x, y, lo, hi, ahead, hint)
}

fn dot_one(
    x: &[f64],
    y: &[f64],
    lo: usize,
    hi: usize,
    ahead: usize,
    hint: ReducePrefetch,
) -> Lanes {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        let isa = crate::eft::isa_flags();
        if hi - lo == 8 && isa.avx512f {
            // Safety: the cached check confirmed AVX-512F.
            return unsafe { lanes8_avx512(x, Some(y), lo, ahead, hint) };
        }
        if hi - lo == 4 && isa.avx2 && isa.fma {
            // Safety: the cached check confirmed AVX2 + FMA.
            return unsafe { lanes4_avx2(x, Some(y), lo, ahead, hint) };
        }
    }
    let n = x.len();
    let mut out = Lanes::new();
    let mut i = 0usize;
    while i + 16 <= n {
        prefetch_span(x, i + lo, i + hi, ahead, hint);
        prefetch_span(y, i + lo, i + hi, ahead, hint);
        for k in lo..hi {
            let (h, r) = two_prod_fma(x[i + k], y[i + k]);
            let (t, q) = two_sum(out.p[k], h);
            out.p[k] = t;
            out.c[k] += q + r;
        }
        i += 16;
    }
    if i + 8 <= n {
        for k in lo..hi.min(8) {
            let (h, r) = two_prod_fma(x[i + k], y[i + k]);
            let (t, q) = two_sum(out.p[k], h);
            out.p[k] = t;
            out.c[k] += q + r;
        }
    }
    out
}

fn join_lanes(parts: &[Lanes], spans: &[(usize, usize)]) -> Lanes {
    let mut all = Lanes::new();
    for (part, &(lo, hi)) in parts.iter().zip(spans) {
        all.p[lo..hi].copy_from_slice(&part.p[lo..hi]);
        all.c[lo..hi].copy_from_slice(&part.c[lo..hi]);
        if part.maxv > all.maxv {
            all.maxv = part.maxv;
        }
    }
    all
}

fn run_lane_workers(
    spans: &[(usize, usize)],
    work: impl Fn(usize, usize) -> Lanes + Sync,
) -> alloc::vec::Vec<Lanes> {
    #[cfg(all(feature = "par", not(target_arch = "wasm32")))]
    {
        use rayon::prelude::*;
        spans.par_iter().map(|&(lo, hi)| work(lo, hi)).collect()
    }
    #[cfg(any(not(feature = "par"), target_arch = "wasm32"))]
    {
        spans.iter().map(|&(lo, hi)| work(lo, hi)).collect()
    }
}

fn lane_norm(x: &[f64], opts: ReduceOptions) -> f64 {
    let n = x.len();
    let spans = lane_spans(worker_count(opts), opts.lane_split);
    let ahead = (opts.prefetch_bytes / 8) as usize;
    let hint = opts.prefetch;
    let parts = run_lane_workers(&spans, |lo, hi| norm_lanes(x, lo, hi, ahead, hint));
    let all = join_lanes(&parts, &spans);
    let mut maxv = all.maxv;
    let mut acc = reduce_lanes16(all.p, all.c);
    let mut i = n - (n % 16);
    if i + 8 <= n {
        i += 8;
    }
    while i < n {
        let v = x[i];
        let av = v.abs();
        if av > maxv {
            maxv = av;
        }
        acc.add_prod(v, v);
        i += 1;
    }
    norm_finish(x, maxv, acc)
}

fn lane_dot(x: &[f64], y: &[f64], opts: ReduceOptions) -> f64 {
    let n = x.len();
    let spans = lane_spans(worker_count(opts), opts.lane_split);
    let ahead = (opts.prefetch_bytes / 8) as usize;
    let hint = opts.prefetch;
    let parts = run_lane_workers(&spans, |lo, hi| dot_lanes(x, y, lo, hi, ahead, hint));
    let all = join_lanes(&parts, &spans);
    let mut acc = reduce_lanes16(all.p, all.c);
    let mut i = n - (n % 16);
    if i + 8 <= n {
        i += 8;
    }
    while i < n {
        acc.add_prod(x[i], y[i]);
        i += 1;
    }
    finish_dot(acc.raw_sum(), acc.raw_comp(), x, y)
}

/// Contiguous task ranges covering `0..n`.
/// At most `workers` ranges, so a tile list does not wake the rest of the pool.
fn task_groups(n: usize, workers: usize) -> alloc::vec::Vec<(usize, usize)> {
    if n == 0 {
        return alloc::vec::Vec::new();
    }
    let workers = workers.max(1).min(n);
    let base = n / workers;
    let extra = n % workers;
    let mut out = alloc::vec::Vec::with_capacity(workers);
    let mut at = 0usize;
    for w in 0..workers {
        let count = base + usize::from(w < extra);
        let end = at + count;
        out.push((at, end));
        at = end;
    }
    out
}

/// Run one task per worker.
/// Tiles stay in index order, so the merge does not depend on which thread ran them.
fn map_tiles<T: Send>(
    bounds: &[(usize, usize)],
    workers: usize,
    work: impl Fn(&(usize, usize)) -> T + Sync,
) -> alloc::vec::Vec<T> {
    let groups = task_groups(bounds.len(), workers);
    #[cfg(all(feature = "par", not(target_arch = "wasm32")))]
    {
        use rayon::prelude::*;
        let nested: alloc::vec::Vec<alloc::vec::Vec<T>> = groups
            .par_iter()
            .map(|&(lo, hi)| bounds[lo..hi].iter().map(&work).collect())
            .collect();
        nested.into_iter().flatten().collect()
    }
    #[cfg(any(not(feature = "par"), target_arch = "wasm32"))]
    {
        let _ = groups;
        bounds.iter().map(work).collect()
    }
}

/// Block bounds. Every block but the last starts and ends on a multiple of 16.
fn block_bounds(n: usize, opts: ReduceOptions) -> alloc::vec::Vec<(usize, usize)> {
    let workers = worker_count(opts);
    let mut size = if opts.block_elems == 0 {
        n.div_ceil(workers)
    } else {
        opts.block_elems
    };
    size = size.max(16);
    size -= size % 16;
    let mut bounds = alloc::vec::Vec::new();
    let mut at = 0usize;
    while at < n {
        let end = (at + size).min(n);
        bounds.push((at, end));
        at = end;
    }
    bounds
}

fn merge_blocks(mut parts: alloc::vec::Vec<Sum2>, order: ReduceMerge) -> Sum2 {
    if parts.is_empty() {
        return Sum2::new();
    }
    match order {
        ReduceMerge::Index => {
            let mut acc = parts[0];
            for part in parts.into_iter().skip(1) {
                acc.merge(part);
            }
            acc
        }
        ReduceMerge::Pairwise => {
            while parts.len() > 1 {
                let mut next = alloc::vec::Vec::with_capacity(parts.len().div_ceil(2));
                let mut k = 0usize;
                while k + 1 < parts.len() {
                    let mut a = parts[k];
                    a.merge(parts[k + 1]);
                    next.push(a);
                    k += 2;
                }
                if k < parts.len() {
                    next.push(parts[k]);
                }
                parts = next;
            }
            parts[0]
        }
    }
}

fn block_norm(x: &[f64], opts: ReduceOptions) -> f64 {
    let bounds = block_bounds(x.len(), opts);
    let knuth = opts.proof == ReduceProof::Knuth;
    let ahead = (opts.prefetch_bytes / 8) as usize;
    let hint = opts.prefetch;
    let parts = map_tiles(&bounds, worker_count(opts), |&(a, b)| {
        let block = &x[a..b];
        if ahead != 0 {
            prefetch_lead(block, ahead, hint);
        }
        norm_block(
            block,
            knuth,
            opts.twosum_prefix,
            opts.norm_tail == ReduceNormTail::TwoStep,
        )
    });
    let mut maxv = 0.0_f64;
    for &(m, _) in &parts {
        if m > maxv {
            maxv = m;
        }
    }
    let acc = merge_blocks(parts.into_iter().map(|(_, s)| s).collect(), opts.merge);
    norm_finish(x, maxv, acc)
}

fn block_dot(x: &[f64], y: &[f64], opts: ReduceOptions) -> f64 {
    let bounds = block_bounds(x.len(), opts);
    let ahead = (opts.prefetch_bytes / 8) as usize;
    let hint = opts.prefetch;
    let parts = map_tiles(&bounds, worker_count(opts), |&(a, b)| {
        if ahead != 0 {
            prefetch_lead(&x[a..b], ahead, hint);
            prefetch_lead(&y[a..b], ahead, hint);
        }
        dot_block(&x[a..b], &y[a..b])
    });
    let acc = merge_blocks(parts, opts.merge);
    finish_dot(acc.raw_sum(), acc.raw_comp(), x, y)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fill(n: usize, zeros: bool) -> (alloc::vec::Vec<f64>, alloc::vec::Vec<f64>) {
        let mut x = alloc::vec![0.0; n];
        let mut y = alloc::vec![0.0; n];
        for i in 0..n {
            let a = 0.1 + (i % 97) as f64 * 0.01;
            x[i] = if zeros && i % 3 == 0 { 0.0 } else { a };
            y[i] = 0.2 + (i % 89) as f64 * 0.01;
        }
        (x, y)
    }

    #[test]
    fn serial_and_lane_schedules_keep_certified_bits() {
        for &n in &[16usize, 1000, 16_384, 20_011] {
            for zeros in [false, true] {
                let (x, y) = fill(n, zeros);
                let norm = blue_norm2(&x);
                let dot = dot2(&x, &y);
                for share in [ReduceShare::Serial, ReduceShare::Lanes] {
                    for workers in [0u32, 1, 2, 3, 4, 8, 16] {
                        let opts = ReduceOptions {
                            share,
                            workers,
                            parallel_from: 0,
                            prefetch_bytes: 256,
                            ..ReduceOptions::default()
                        };
                        assert_eq!(blue_norm2_with(&x, opts).to_bits(), norm.to_bits());
                        assert_eq!(dot2_with(&x, &y, opts).to_bits(), dot.to_bits());
                    }
                }
            }
        }
    }

    #[test]
    fn block_schedules_stay_close_to_the_certified_bits() {
        let (x, y) = fill(30_000, false);
        let norm = blue_norm2(&x);
        let dot = dot2(&x, &y);
        for proof in [ReduceProof::Proved, ReduceProof::Knuth] {
            for merge in [ReduceMerge::Index, ReduceMerge::Pairwise] {
                let opts = ReduceOptions {
                    share: ReduceShare::Blocks,
                    proof,
                    merge,
                    workers: 4,
                    parallel_from: 0,
                    block_elems: 4096,
                    prefetch_bytes: 128,
                    prefetch: ReducePrefetch::T1,
                    lane_split: ReduceLaneSplit::Auto,
                    ..ReduceOptions::default()
                };
                let got_n = blue_norm2_with(&x, opts);
                let got_d = dot2_with(&x, &y, opts);
                assert!((got_n - norm).abs() <= 4.0 * f64::EPSILON * norm.abs());
                assert!((got_d - dot).abs() <= 4.0 * f64::EPSILON * dot.abs());
            }
        }
    }

    #[test]
    fn requested_lane_split_keeps_certified_bits() {
        let (x, y) = fill(20_011, true);
        let norm = blue_norm2(&x);
        let dot = dot2(&x, &y);
        for workers in [0u32, 2, 5, 8, 16] {
            let opts = ReduceOptions {
                share: ReduceShare::Lanes,
                lane_split: ReduceLaneSplit::Requested,
                workers,
                parallel_from: 0,
                ..ReduceOptions::default()
            };
            assert_eq!(blue_norm2_with(&x, opts).to_bits(), norm.to_bits());
            assert_eq!(dot2_with(&x, &y, opts).to_bits(), dot.to_bits());
        }
        let spans = lane_spans(8, ReduceLaneSplit::Requested);
        assert_eq!(spans.len(), 8);
        assert_eq!(spans[7], (14, 16));
    }

    #[test]
    fn a_crossing_lane_span_prefetches_every_cache_line() {
        let lines = |start: usize, end: usize, ahead: usize| {
            let mut out = alloc::vec::Vec::new();
            for_each_span_line(start, end, ahead, |index| out.push(index));
            out
        };
        assert_eq!(lines(5, 10, 64), alloc::vec![64, 72]);
        assert_eq!(lines(0, 8, 64), alloc::vec![64]);
        assert_eq!(lines(4, 8, 4), alloc::vec![8]);
        assert!(lines(0, 8, 0).is_empty());
    }

    #[test]
    fn an_eight_lane_span_stays_on_avx2_without_avx512() {
        assert_eq!(piece_step_isa(0, 8, false, true), 4);
        assert_eq!(piece_step_isa(8, 16, false, true), 4);
        assert_eq!(piece_step_isa(0, 16, false, true), 4);
        assert_eq!(piece_step_isa(0, 4, false, true), 0);
        assert_eq!(piece_step_isa(0, 8, true, true), 0);
        assert_eq!(piece_step_isa(8, 16, true, true), 0);
        assert_eq!(piece_step_isa(0, 16, true, true), 8);
        assert_eq!(piece_step_isa(0, 8, false, false), 0);
    }

    #[test]
    fn dominating_dot_and_serial_prefetch_keep_certified_bits() {
        for &n in &[7usize, 16, 4103, 20_011, 100_000] {
            for zeros in [false, true] {
                let (x, y) = fill(n, zeros);
                let norm = blue_norm2(&x);
                let dot = dot2(&x, &y);
                for proof in [ReduceProof::Proved, ReduceProof::Dominating] {
                    for prefetch_bytes in [0u32, 512] {
                        let opts = ReduceOptions {
                            share: ReduceShare::Serial,
                            proof,
                            prefetch_bytes,
                            prefetch: ReducePrefetch::T1,
                            ..ReduceOptions::default()
                        };
                        assert_eq!(blue_norm2_with(&x, opts).to_bits(), norm.to_bits());
                        assert_eq!(dot2_with(&x, &y, opts).to_bits(), dot.to_bits());
                    }
                }
            }
        }
    }

    #[test]
    fn prefix_and_tail_choices_keep_certified_bits() {
        assert_eq!(ReduceOptions::default().twosum_prefix, 256);
        assert_eq!(ReduceOptions::default().norm_tail, ReduceNormTail::TwoStep);
        assert_eq!(ReduceOptions::default().prefetch_bytes, 0);
        assert_eq!(
            ReduceOptions::default().product_floor,
            ProductFloor::DEFAULT
        );
        for &n in &[16usize, 255, 256, 300, 2048, 4103, 20_011] {
            for zeros in [false, true] {
                let (x, y) = fill(n, zeros);
                let norm = blue_norm2(&x);
                let dot = dot2(&x, &y);
                for twosum_prefix in [0usize, 16, DEFAULT_TWOSUM_PREFIX, LONG_TWOSUM_PREFIX] {
                    for norm_tail in [ReduceNormTail::OneStep, ReduceNormTail::TwoStep] {
                        for share in [ReduceShare::Serial, ReduceShare::Blocks] {
                            let opts = ReduceOptions {
                                share,
                                proof: ReduceProof::Dominating,
                                parallel_from: 0,
                                block_elems: 1024,
                                twosum_prefix,
                                norm_tail,
                                ..ReduceOptions::default()
                            };
                            let got = blue_norm2_with(&x, opts);
                            if share == ReduceShare::Serial {
                                assert_eq!(got.to_bits(), norm.to_bits());
                            } else {
                                assert!((got - norm).abs() <= 4.0 * f64::EPSILON * norm.abs());
                            }
                            assert_eq!(dot2_with(&x, &y, opts).to_bits(), dot.to_bits());
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn lane_and_block_shares_stay_on_twosum() {
        let (x, y) = fill(4096, true);
        let want = dot2(&x, &y);
        for share in [ReduceShare::Lanes, ReduceShare::Blocks] {
            let opts = ReduceOptions {
                share,
                parallel_from: 0,
                product_floor: ProductFloor::Dropped,
                ..ReduceOptions::default()
            };
            assert_eq!(
                dot2_with(&x, &y, opts).to_bits(),
                want.to_bits(),
                "share={share:?}"
            );
        }
    }

    #[test]
    fn product_floor_choices_keep_certified_bits() {
        for &n in &[16usize, 300, 2048, 4103] {
            for zeros in [false, true] {
                let (x, y) = fill(n, zeros);
                let want = dot2(&x, &y);
                for floor in [
                    ProductFloor::Magnitude,
                    ProductFloor::Mask,
                    ProductFloor::Rescan,
                    ProductFloor::Repair,
                    ProductFloor::Dropped,
                    ProductFloor::Bits,
                ] {
                    let opts = ReduceOptions {
                        product_floor: floor,
                        ..ReduceOptions::default()
                    };
                    assert_eq!(
                        dot2_with(&x, &y, opts).to_bits(),
                        want.to_bits(),
                        "n={n} zeros={zeros} floor={floor:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn tile_groups_follow_the_requested_worker_count() {
        assert!(task_groups(0, 4).is_empty());
        assert_eq!(task_groups(5, 1), alloc::vec![(0, 5)]);
        assert_eq!(
            task_groups(10, 4),
            alloc::vec![(0, 3), (3, 6), (6, 8), (8, 10)]
        );
        assert_eq!(task_groups(3, 8).len(), 3);
        let (x, y) = fill(64 * 1024, false);
        let norm = blue_norm2(&x);
        let dot = dot2(&x, &y);
        for workers in [1u32, 2, 4] {
            let opts = ReduceOptions {
                share: ReduceShare::Blocks,
                workers,
                parallel_from: 0,
                block_elems: 1024,
                ..ReduceOptions::default()
            };
            let got_n = blue_norm2_with(&x, opts);
            let got_d = dot2_with(&x, &y, opts);
            assert!((got_n - norm).abs() <= 4.0 * f64::EPSILON * norm.abs());
            assert!((got_d - dot).abs() <= 4.0 * f64::EPSILON * dot.abs());
            let one = ReduceOptions { workers: 1, ..opts };
            assert_eq!(got_n.to_bits(), blue_norm2_with(&x, one).to_bits());
            assert_eq!(got_d.to_bits(), dot2_with(&x, &y, one).to_bits());
        }
    }

    #[test]
    fn integrator_fill_keeps_recorded_bits() {
        let (x, y) = fill(100_000, false);
        let (z, _) = fill(100_000, true);
        assert_eq!(blue_norm2(&x).to_bits(), 0x4069_74f8_151d_9abb);
        assert_eq!(blue_norm2(&z).to_bits(), 0x4064_c903_bf23_2729);
        assert_eq!(dot2(&x, &y).to_bits(), 0x40e2_1e60_a090_2de0);
        assert_eq!(dot2(&z, &y).to_bits(), 0x40d8_283a_0aa6_4c30);
    }

    #[test]
    fn mixed_sign_lane_and_block_schedules_keep_the_serial_relation() {
        let (x, y) = fill(20_011, true);
        let mut mixed = x.clone();
        for (i, v) in mixed.iter_mut().enumerate() {
            if i % 2 == 0 {
                *v = -*v;
            }
            if i % 5 == 0 {
                *v = -0.0;
            }
            if i % 11 == 0 {
                *v = f64::from_bits(0x0000_0000_0000_0007);
            }
        }
        let norm = blue_norm2(&mixed);
        let dot = dot2(&mixed, &y);
        for share in [ReduceShare::Serial, ReduceShare::Lanes, ReduceShare::Blocks] {
            for workers in [0u32, 1, 2, 3, 5, 8] {
                for lane_split in [ReduceLaneSplit::Auto, ReduceLaneSplit::Requested] {
                    let opts = ReduceOptions {
                        share,
                        lane_split,
                        workers,
                        parallel_from: 0,
                        block_elems: if share == ReduceShare::Blocks {
                            1024
                        } else {
                            0
                        },
                        prefetch_bytes: 64,
                        prefetch: ReducePrefetch::T2,
                        ..ReduceOptions::default()
                    };
                    let got_n = blue_norm2_with(&mixed, opts);
                    let got_d = dot2_with(&mixed, &y, opts);
                    if share == ReduceShare::Blocks {
                        assert!((got_n - norm).abs() <= 4.0 * f64::EPSILON * norm.abs());
                        assert!((got_d - dot).abs() <= 4.0 * f64::EPSILON * dot.abs());
                    } else {
                        assert_eq!(got_n.to_bits(), norm.to_bits());
                        assert_eq!(got_d.to_bits(), dot.to_bits());
                    }
                }
            }
        }
    }

    #[test]
    fn mixed_sign_serial_dot_keeps_the_certified_bits() {
        let (x, y) = fill(100_000, false);
        let mut mixed = x.clone();
        for (i, v) in mixed.iter_mut().enumerate() {
            if i % 3 == 0 {
                *v = -*v;
            }
        }
        let knuth = ReduceOptions {
            proof: ReduceProof::Knuth,
            ..ReduceOptions::default()
        };
        let prefetch = ReduceOptions {
            prefetch_bytes: 512,
            ..ReduceOptions::default()
        };
        let dominating = ReduceOptions {
            proof: ReduceProof::Dominating,
            ..ReduceOptions::default()
        };
        let want = dot2(&mixed, &y).to_bits();
        assert_eq!(dot2_with(&mixed, &y, knuth).to_bits(), want);
        assert_eq!(dot2_with(&mixed, &y, prefetch).to_bits(), want);
        assert_eq!(dot2_with(&mixed, &y, dominating).to_bits(), want);
        assert_eq!(
            dot2_with(&mixed, &y, ReduceOptions::default()).to_bits(),
            want
        );
    }

    #[test]
    fn knuth_serial_dot_keeps_the_two_sum_bits() {
        let (x, y) = fill(100_000, false);
        let (z, w) = fill(100_000, true);
        let knuth = ReduceOptions {
            proof: ReduceProof::Knuth,
            ..ReduceOptions::default()
        };
        let proved = ReduceOptions::default();
        assert_eq!(dot2_with(&x, &y, proved).to_bits(), dot2(&x, &y).to_bits());
        assert_eq!(dot2_with(&x, &y, knuth).to_bits(), dot2(&x, &y).to_bits());
        assert_eq!(dot2_with(&z, &w, knuth).to_bits(), dot2(&z, &w).to_bits());
        let long = ReduceOptions {
            twosum_prefix: LONG_TWOSUM_PREFIX,
            ..ReduceOptions::default()
        };
        assert_eq!(dot2_with(&x, &y, long).to_bits(), dot2(&x, &y).to_bits());
    }

    #[test]
    fn a_nonfinite_dot_matches_plain_arithmetic_on_every_share() {
        const INF: f64 = f64::INFINITY;
        let same = |got: f64, want: f64| {
            got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan())
        };
        let check = |x: &[f64], y: &[f64], want: f64, n: usize, i: usize, a: f64, b: f64| {
            for share in [ReduceShare::Serial, ReduceShare::Lanes, ReduceShare::Blocks] {
                for merge in [ReduceMerge::Index, ReduceMerge::Pairwise] {
                    let opts = ReduceOptions {
                        share,
                        merge,
                        workers: 4,
                        parallel_from: 0,
                        block_elems: 16,
                        ..ReduceOptions::default()
                    };
                    let got = dot2_with(x, y, opts);
                    assert!(
                        same(got, want),
                        "n={n} i={i} {a}*{b} {share:?} {merge:?}: got {got} want {want}"
                    );
                }
            }
        };
        for &n in &[16usize, 32, 48] {
            for &i in &[0usize, 7, 15] {
                let mut x = alloc::vec![1.0; n];
                let mut y = alloc::vec![0.5; n];
                for (a, b) in [
                    (INF, 1.0),
                    (INF, -2.0),
                    (-3.0, INF),
                    (INF, 0.0),
                    (INF, f64::NAN),
                ] {
                    x[i] = a;
                    y[i] = b;
                    let want = crate::eft::dot_plain(&x, &y);
                    check(&x, &y, want, n, i, a, b);
                    x[i] = 1.0;
                    y[i] = 0.5;
                }
            }
            let mut x = alloc::vec![0.0; n];
            let mut y = alloc::vec![0.0; n];
            x[0] = 1.0e308;
            y[0] = 1.0;
            x[1] = 1.0e308;
            y[1] = 1.0;
            x[8] = -1.0e308;
            y[8] = 1.0;
            x[9] = -1.0e308;
            y[9] = 1.0;
            x[4] = 1.0;
            y[4] = 3.5;
            check(&x, &y, 3.5, n, 0, 0.0, 0.0);
            if n >= 32 {
                let mut lx = alloc::vec![0.0; n];
                let mut ly = alloc::vec![0.0; n];
                lx[0] = 1.0e308;
                ly[0] = 1.0;
                lx[16] = 1.0e308;
                ly[16] = 1.0;
                lx[1] = -1.0e308;
                ly[1] = 1.0;
                lx[17] = -1.0e308;
                ly[17] = 1.0;
                lx[2] = 1.0;
                ly[2] = 3.5;
                let mut bx = alloc::vec![0.0; n];
                let mut by = alloc::vec![0.0; n];
                bx[0] = 1.0e308;
                by[0] = 1.0;
                bx[1] = 1.0e308;
                by[1] = 1.0;
                bx[16] = -1.0e308;
                by[16] = 1.0;
                bx[17] = -1.0e308;
                by[17] = 1.0;
                bx[2] = 1.0;
                by[2] = 3.5;
                for (cx, cy) in [(&lx, &ly), (&bx, &by)] {
                    check(cx, cy, 3.5, n, 0, 0.0, 0.0);
                    for merge in [ReduceMerge::Index, ReduceMerge::Pairwise] {
                        let opts = ReduceOptions {
                            share: ReduceShare::Lanes,
                            merge,
                            workers: 4,
                            parallel_from: 0,
                            block_elems: 16,
                            ..ReduceOptions::default()
                        };
                        let lane = lane_dot(cx, cy, opts);
                        let block = block_dot(cx, cy, opts);
                        assert!(same(lane, 3.5), "lane n={n} {merge:?}: got {lane} want 3.5");
                        assert!(
                            same(block, 3.5),
                            "block n={n} {merge:?}: got {block} want 3.5"
                        );
                    }
                }
            }
            let mut huge = alloc::vec![1.0; n];
            huge[0] = INF;
            for share in [ReduceShare::Serial, ReduceShare::Lanes, ReduceShare::Blocks] {
                let opts = ReduceOptions {
                    share,
                    workers: 4,
                    parallel_from: 0,
                    block_elems: 16,
                    ..ReduceOptions::default()
                };
                assert_eq!(
                    blue_norm2_with(&huge, opts).to_bits(),
                    INF.to_bits(),
                    "norm {share:?} n={n}"
                );
            }
        }
    }
}
