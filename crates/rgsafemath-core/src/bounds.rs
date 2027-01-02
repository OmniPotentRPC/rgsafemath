// MIT License
// Copyright (c) 2027 Rohit Goswami <rgoswami@ieee.org>

//! What each precision tier offers, and error bounds that a budget can judge.
//!
//! Precision, exponent range, order independence and verification are separate properties of a
//! tier. [`TierProfile`] lists them, and [`next_sound_rung`] moves only to a tier that improves
//! the property that fell short.
//!
//! An [`ErrorBound`] is a computed value with a radius in the same unit. [`ErrorBudget::admits`]
//! derives the relative error and the error in units in the last place from that pair.

use crate::cert::Interval;
use crate::precision::{
    ErrorBudget, FLAG_ALLOW_EMULATION, FLAG_REQUIRE_CERTIFIED_ENCLOSURE,
    FLAG_REQUIRE_RANK_INVARIANT, FLAG_RETURN_BEST_ON_EXHAUSTED, PrecisionTier, SIGNAL_NAN_DETECTED,
    SIGNAL_OVERFLOW,
};

const U64: f64 = f64::EPSILON / 2.0;
const ETA: f64 = f64::from_bits(1);
const KNOWN_FLAGS: u32 = FLAG_REQUIRE_RANK_INVARIANT
    | FLAG_REQUIRE_CERTIFIED_ENCLOSURE
    | FLAG_ALLOW_EMULATION
    | FLAG_RETURN_BEST_ON_EXHAUSTED;

/// [`TierProfile::bits`] of arithmetic without rounding before the result.
pub const EXACT_BITS: u16 = u16::MAX;

/// The properties of one precision tier.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct TierProfile {
    /// Bits of working precision, or [`EXACT_BITS`].
    pub bits: u16,
    /// Exponent of the largest binade of the working format.
    pub max_exp: i16,
    /// Exponent of the smallest normal binade of the working format.
    pub min_exp: i16,
    /// The result does not depend on the order or the partition of the terms.
    pub invariant: bool,
    /// The result comes with a proved enclosure.
    pub encloses: bool,
    /// The arithmetic is emulated with narrower integer or floating-point units.
    pub emulated: bool,
}

impl TierProfile {
    const fn new(bits: u16, max_exp: i16, min_exp: i16) -> Self {
        Self {
            bits,
            max_exp,
            min_exp,
            invariant: false,
            encloses: false,
            emulated: false,
        }
    }

    /// Unit roundoff `2^-bits`, and 0 for [`EXACT_BITS`].
    #[must_use]
    pub fn unit_roundoff(&self) -> f64 {
        if self.bits == EXACT_BITS {
            0.0
        } else {
            crate::siam::ldexp_f64(1.0, -i32::from(self.bits))
        }
    }

    /// Position on the ladder: more bits first, then more range.
    #[must_use]
    pub const fn rank(&self) -> (u16, i16) {
        (self.bits, self.max_exp)
    }

    fn wider_than(&self, other: &Self) -> bool {
        self.max_exp > other.max_exp && self.min_exp <= other.min_exp
    }
}

impl PrecisionTier {
    /// The properties of this tier.
    ///
    /// [`PrecisionTier::OzakiII`] stands for 64 bits; a caller with a modulus plan replaces
    /// `bits` through [`Ladder::with_profile`]. [`PrecisionTier::IntervalCertified`] stands for
    /// an enclosure computed in extended precision.
    #[must_use]
    pub const fn profile(self) -> TierProfile {
        match self {
            Self::Fp8E4M3 => TierProfile::new(4, 8, -6),
            Self::Fp8E5M2 => TierProfile::new(3, 15, -14),
            Self::Bf16 => TierProfile::new(8, 127, -126),
            Self::F16 => TierProfile::new(11, 15, -14),
            Self::Tf32 => TierProfile::new(11, 127, -126),
            Self::F32 => TierProfile::new(24, 127, -126),
            Self::F64 => TierProfile::new(53, 1023, -1022),
            Self::EftSum2Dot2 => TierProfile::new(106, 1023, -1022),
            Self::OzakiII => TierProfile {
                emulated: true,
                ..TierProfile::new(64, 1023, -1022)
            },
            Self::ReproAcc => TierProfile {
                invariant: true,
                ..TierProfile::new(EXACT_BITS, 1023, -1022)
            },
            Self::Binary128 => TierProfile::new(113, 16383, -16382),
            Self::IntervalCertified => TierProfile {
                encloses: true,
                ..TierProfile::new(113, 16383, -16382)
            },
        }
    }
}

/// What a failed evaluation lacked.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Need {
    /// More precision. `bits` is the working precision expected to suffice, 0 if unknown.
    Accuracy {
        /// Expected working precision.
        bits: u16,
    },
    /// A wider exponent range.
    Range,
    /// Any later tier, for a failure without a known cause.
    Any,
}

impl Need {
    /// The need that follows from a bound that `budget` refused at `tier`.
    ///
    /// The working precision grows by the number of bits between the radius and the allowed
    /// error, and by one more.
    #[must_use]
    pub fn after(bound: &ErrorBound, budget: &ErrorBudget, profile: TierProfile) -> Self {
        if bound.flags & (SIGNAL_OVERFLOW | crate::precision::SIGNAL_UNDERFLOW_SUBNORMAL) != 0
            || bound.value.is_infinite()
        {
            return Self::Range;
        }
        if bound.flags != 0 || bound.value.is_nan() {
            return Self::Any;
        }
        let allowed = budget.allowed(bound.value);
        if bound.kind == BoundKind::Unknown || profile.bits == EXACT_BITS {
            return Self::Accuracy { bits: 0 };
        }
        if allowed.is_nan() || allowed <= 0.0 || !bound.radius.is_finite() {
            return Self::Accuracy { bits: EXACT_BITS };
        }
        let mut missing = 1_u16;
        let mut ratio = bound.radius / allowed;
        if !ratio.is_finite() {
            return Self::Accuracy { bits: EXACT_BITS };
        }
        while ratio > 1.0 {
            ratio *= 0.5;
            missing += 1;
        }
        Self::Accuracy {
            bits: profile.bits.saturating_add(missing),
        }
    }
}

/// The tiers that one kernel implements, with their profiles.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Ladder {
    supported: u32,
    profiles: [TierProfile; 12],
}

impl Ladder {
    /// The tiers in `supported` with their default profiles.
    #[must_use]
    pub fn new(supported: u32) -> Self {
        Self {
            supported: supported & PrecisionTier::ALL_MASK,
            profiles: PrecisionTier::ALL.map(PrecisionTier::profile),
        }
    }

    /// Replaces the profile of `tier` for this kernel.
    #[must_use]
    pub fn with_profile(mut self, tier: PrecisionTier, profile: TierProfile) -> Self {
        self.profiles[tier as usize] = profile;
        self
    }

    /// The profile of `tier` for this kernel.
    #[must_use]
    pub const fn profile(&self, tier: PrecisionTier) -> TierProfile {
        self.profiles[tier as usize]
    }

    fn key(&self, tier: PrecisionTier) -> (u16, i16, u8) {
        let (bits, exp) = self.profile(tier).rank();
        (bits, exp, tier as u8)
    }

    /// Whether `budget` permits `tier` on this ladder.
    ///
    /// `min_tier` and `max_tier` bound the position on the ladder. A tier with a replaced
    /// profile is compared with their default profiles by [`TierProfile::rank`] alone.
    #[must_use]
    pub fn permits(&self, tier: PrecisionTier, budget: &ErrorBudget) -> bool {
        let p = self.profile(tier);
        let inside = if p == tier.profile() {
            let key = |t: PrecisionTier| {
                let (bits, exp) = t.profile().rank();
                (bits, exp, t as u8)
            };
            key(budget.min_tier) <= key(tier) && key(tier) <= key(budget.max_tier)
        } else {
            budget.min_tier.profile().rank() <= p.rank()
                && p.rank() <= budget.max_tier.profile().rank()
        };
        self.supported & tier.mask_bit() != 0
            && inside
            && (budget.allows_emulation() || !p.emulated)
            && (!budget.requires_rank_invariant() || p.invariant)
            && (!budget.requires_certified_enclosure() || p.encloses)
    }

    /// Mask of the tiers that `budget` permits.
    #[must_use]
    pub fn permitted(&self, budget: &ErrorBudget) -> u32 {
        PrecisionTier::ALL
            .into_iter()
            .filter(|&t| self.permits(t, budget))
            .fold(0, |mask, t| mask | t.mask_bit())
    }

    /// The first permitted tier.
    #[must_use]
    pub fn first(&self, budget: &ErrorBudget) -> Option<PrecisionTier> {
        PrecisionTier::ALL
            .into_iter()
            .filter(|&t| self.permits(t, budget))
            .min_by_key(|&t| self.key(t))
    }

    /// The last permitted tier.
    #[must_use]
    pub fn last(&self, budget: &ErrorBudget) -> Option<PrecisionTier> {
        PrecisionTier::ALL
            .into_iter()
            .filter(|&t| self.permits(t, budget))
            .max_by_key(|&t| self.key(t))
    }

    /// The tier to try after `current`.
    ///
    /// Every step moves forward on the ladder, so a chain of steps ends. For
    /// [`Need::Accuracy`] the result has more bits: the first tier with the expected bits, or
    /// else the last one with more bits. For [`Need::Range`] it has a wider range.
    #[must_use]
    pub fn next(
        &self,
        current: PrecisionTier,
        budget: &ErrorBudget,
        need: Need,
    ) -> Option<PrecisionTier> {
        let now = self.profile(current);
        let here = self.key(current);
        let mut best: Option<PrecisionTier> = None;
        let mut fallback: Option<PrecisionTier> = None;
        for tier in PrecisionTier::ALL {
            let key = self.key(tier);
            if key <= here || !self.permits(tier, budget) {
                continue;
            }
            let p = self.profile(tier);
            let fits = match need {
                Need::Any => true,
                Need::Range => p.wider_than(&now),
                Need::Accuracy { bits } => {
                    if p.bits <= now.bits {
                        continue;
                    }
                    if fallback.is_none_or(|f| key > self.key(f)) {
                        fallback = Some(tier);
                    }
                    p.bits >= bits
                }
            };
            if fits && best.is_none_or(|b| key < self.key(b)) {
                best = Some(tier);
            }
        }
        best.or(fallback)
    }
}

/// [`Ladder::next`] with the default profiles.
#[must_use]
pub fn next_sound_rung(
    current: PrecisionTier,
    supported: u32,
    budget: &ErrorBudget,
    need: Need,
) -> Option<PrecisionTier> {
    Ladder::new(supported).next(current, budget, need)
}

/// How much trust a radius deserves.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum BoundKind {
    /// The exact result lies within the radius.
    Rigorous = 0,
    /// The radius is an estimate, for example from an estimated condition number.
    Estimate = 1,
    /// Nothing is known about the error.
    Unknown = 2,
}

/// A computed `value` whose exact counterpart lies in `[value - radius, value + radius]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ErrorBound {
    /// The computed value.
    pub value: f64,
    /// Absolute error bound in the unit of `value`.
    pub radius: f64,
    /// The standing of `radius`.
    pub kind: BoundKind,
    /// `SIGNAL_*` flags of [`crate::precision`].
    pub flags: u32,
}

/// Upper bound of a nonnegative result of a few rounded operations.
#[inline]
fn inflate(x: f64) -> f64 {
    if x == 0.0 {
        0.0
    } else {
        (x * (1.0 + 16.0 * f64::EPSILON)).next_up()
    }
}

/// `n u / (1 - n u)`, rounded up, for any unit roundoff `u`.
#[must_use]
pub fn gamma_for(n: usize, u: f64) -> f64 {
    if n == 0 || u == 0.0 {
        return 0.0;
    }
    let nu = inflate(n as f64 * u);
    if nu.is_nan() || nu >= 0.5 {
        return f64::INFINITY;
    }
    inflate(nu / (1.0 - nu))
}

/// Upper bound of a sum of `n` nonnegative terms that was computed in binary64 in any order.
#[must_use]
pub fn magnitude_upper(computed: f64, n: usize) -> f64 {
    let g = gamma_for(n, U64);
    if g.is_infinite() {
        return f64::INFINITY;
    }
    inflate(computed / (1.0 - g))
}

/// Distance from `|x|` to the next larger binary64 number.
#[must_use]
pub fn ulp(x: f64) -> f64 {
    let a = x.abs();
    if !a.is_finite() {
        return f64::NAN;
    }
    if a == f64::MAX {
        return a - a.next_down();
    }
    a.next_up() - a
}

fn value_flags(value: f64) -> u32 {
    if value.is_nan() {
        SIGNAL_NAN_DETECTED
    } else if value.is_infinite() {
        SIGNAL_OVERFLOW
    } else {
        0
    }
}

impl ErrorBound {
    /// A bound of the given kind. A NaN or infinite value sets its flag, and a NaN or negative
    /// radius becomes infinite.
    #[must_use]
    pub fn new(value: f64, radius: f64, kind: BoundKind) -> Self {
        Self {
            value,
            radius: if radius >= 0.0 { radius } else { f64::INFINITY },
            kind,
            flags: value_flags(value),
        }
    }

    /// A value that is exact.
    #[must_use]
    pub fn exact(value: f64) -> Self {
        Self::new(value, 0.0, BoundKind::Rigorous)
    }

    /// A value without information about its error.
    #[must_use]
    pub fn unknown(value: f64) -> Self {
        Self::new(value, f64::INFINITY, BoundKind::Unknown)
    }

    /// A value with an estimated radius.
    #[must_use]
    pub fn estimate(value: f64, radius: f64) -> Self {
        Self::new(value, radius, BoundKind::Estimate)
    }

    /// The result of one rounding to nearest in binary64.
    #[must_use]
    pub fn rounded(value: f64) -> Self {
        let half = (0.5 * ulp(value)).max(ETA);
        Self::new(value, half, BoundKind::Rigorous)
    }

    /// A sum of `n` terms, or a dot product of `n` pairs, accumulated in any order with unit
    /// roundoff `u`. `magnitude` bounds the sum of the absolute terms from above.
    ///
    /// The radius is `gamma_{n+1} * magnitude` (Higham, Accuracy and Stability of Numerical
    /// Algorithms, sections 3.1 and 4.2) and covers gradual underflow down to `eta`.
    #[must_use]
    pub fn recursive(value: f64, magnitude: f64, n: usize, u: f64, eta: f64) -> Self {
        let g = gamma_for(n.saturating_add(1), u);
        let under = inflate(2.0 * (n as f64 + 1.0) * eta);
        Self::new(value, inflate(g * magnitude + under), BoundKind::Rigorous)
    }

    /// The result of `Sum2` or `Dot2` over `n` terms in binary64.
    ///
    /// Ogita, Rump and Oishi (2005) prove `u |s| + gamma_n^2 magnitude`. The radius uses
    /// `gamma_{2n}`, which also covers blocked variants, and allows for underflow in products.
    #[must_use]
    pub fn compensated(value: f64, magnitude: f64, n: usize) -> Self {
        let g = gamma_for(n.saturating_mul(2).saturating_add(2), U64);
        let second = inflate(g * g * magnitude);
        let under = inflate(4.0 * (n as f64 + 1.0) * ETA);
        let radius = inflate(U64 * (value.abs() + second) + second + under);
        Self::new(value, radius, BoundKind::Rigorous)
    }

    /// The bound of `value` that follows from an enclosure of the exact result.
    #[must_use]
    pub fn enclosing(value: f64, interval: Interval) -> Self {
        if !interval.is_finite() || !value.is_finite() {
            return Self::new(value, f64::INFINITY, BoundKind::Rigorous);
        }
        let below = crate::outward::sub_up(value, interval.lo);
        let above = crate::outward::sub_up(interval.hi, value);
        Self::new(value, below.max(above).max(0.0), BoundKind::Rigorous)
    }

    /// The same bound with more flags.
    #[must_use]
    pub const fn with_flags(mut self, flags: u32) -> Self {
        self.flags |= flags;
        self
    }

    /// The radius relative to `|value|`.
    #[must_use]
    pub fn relative(&self) -> f64 {
        if self.radius == 0.0 {
            0.0
        } else {
            inflate(self.radius / self.value.abs())
        }
    }

    /// The enclosure `[value - radius, value + radius]`.
    #[must_use]
    pub fn interval(&self) -> Interval {
        if self.value.is_nan() {
            return Interval::point(f64::NAN);
        }
        Interval::new(
            crate::outward::sub_down(self.value, self.radius),
            crate::outward::add_up(self.value, self.radius),
        )
    }
}

/// Why an [`ErrorBudget`] is malformed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BudgetError {
    /// A limit is negative or infinite.
    Limit,
    /// Unknown flag bits are set.
    Flags,
    /// `min_tier` lies above `max_tier` on the default ladder.
    Range,
}

impl core::fmt::Display for BudgetError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::Limit => "an error limit must be finite and nonnegative, or NaN for none",
            Self::Flags => "unknown bits in the flags of an error budget",
            Self::Range => "min_tier lies above max_tier",
        })
    }
}

impl core::error::Error for BudgetError {}

impl ErrorBudget {
    /// No limit on the error, over all tiers.
    #[must_use]
    pub const fn unconstrained() -> Self {
        Self {
            max_rel_err: f64::NAN,
            max_abs_err: f64::NAN,
            max_ulp: f64::NAN,
            min_tier: PrecisionTier::Fp8E5M2,
            max_tier: PrecisionTier::ReproAcc,
            max_rungs: 0,
            flags: FLAG_ALLOW_EMULATION,
        }
    }

    /// A relative error of at most `tol`, reached in up to four further passes.
    #[must_use]
    pub const fn relative(tol: f64) -> Self {
        Self {
            max_rel_err: tol,
            max_rungs: 4,
            ..Self::unconstrained()
        }
    }

    /// A result that does not depend on order or partition.
    #[must_use]
    pub const fn invariant() -> Self {
        Self {
            flags: FLAG_REQUIRE_RANK_INVARIANT,
            ..Self::unconstrained()
        }
    }

    /// A proved enclosure with a relative radius of at most `tol`.
    #[must_use]
    pub const fn verified(tol: f64) -> Self {
        Self {
            flags: FLAG_REQUIRE_CERTIFIED_ENCLOSURE,
            ..Self::relative(tol)
        }
    }

    /// Checks limits, flags and the tier range.
    ///
    /// # Errors
    /// Names the first malformed part.
    pub fn validate(&self) -> Result<(), BudgetError> {
        for limit in [self.max_rel_err, self.max_abs_err, self.max_ulp] {
            if !limit.is_nan() && !(limit.is_finite() && limit >= 0.0) {
                return Err(BudgetError::Limit);
            }
        }
        if self.flags & !KNOWN_FLAGS != 0 {
            return Err(BudgetError::Flags);
        }
        let ladder = Ladder::new(PrecisionTier::ALL_MASK);
        if ladder.key(self.min_tier) > ladder.key(self.max_tier) {
            return Err(BudgetError::Range);
        }
        Ok(())
    }

    /// Whether any limit on the error is set.
    #[must_use]
    pub fn is_constrained(&self) -> bool {
        !(self.max_rel_err.is_nan() && self.max_abs_err.is_nan() && self.max_ulp.is_nan())
    }

    /// The largest absolute error allowed at `value`, rounded down.
    ///
    /// It is the larger of `max_abs_err` and `max_rel_err * |value|`, and at most `max_ulp`
    /// units in the last place of binary64. Without limits it is infinite.
    #[must_use]
    pub fn allowed(&self, value: f64) -> f64 {
        let down = |a: f64, b: f64| {
            if a == 0.0 || b == 0.0 {
                0.0
            } else {
                (a * b).next_down().max(0.0)
            }
        };
        let mut allowed = f64::INFINITY;
        let rel = !self.max_rel_err.is_nan();
        let abs = !self.max_abs_err.is_nan();
        if rel || abs {
            let r = if rel {
                down(self.max_rel_err, value.abs())
            } else {
                0.0
            };
            let a = if abs { self.max_abs_err } else { 0.0 };
            allowed = r.max(a);
        }
        if !self.max_ulp.is_nan() {
            allowed = allowed.min(down(self.max_ulp, ulp(value)));
        }
        allowed
    }

    /// Whether `bound` satisfies this budget.
    ///
    /// Flags, non-finite values and malformed radii are refused. A budget with a limit refuses
    /// an unknown bound, and a budget that requires an enclosure refuses estimates.
    #[must_use]
    pub fn admits(&self, bound: &ErrorBound) -> bool {
        if bound.flags != 0 || !bound.value.is_finite() {
            return false;
        }
        let verified = self.requires_certified_enclosure();
        if !self.is_constrained() && !verified {
            return true;
        }
        match bound.kind {
            BoundKind::Unknown => return false,
            BoundKind::Estimate if verified => return false,
            _ => {}
        }
        bound.radius >= 0.0 && bound.radius.is_finite() && bound.radius <= self.allowed(bound.value)
    }
}

/// Writes NaN as an absent value, which text formats such as JSON can carry.
#[cfg(feature = "serde")]
pub(crate) mod nan_as_none {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub(crate) fn serialize<S: Serializer>(x: &f64, s: S) -> Result<S::Ok, S::Error> {
        (!x.is_nan()).then_some(*x).serialize(s)
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<f64, D::Error> {
        Ok(Option::<f64>::deserialize(d)?.unwrap_or(f64::NAN))
    }
}
