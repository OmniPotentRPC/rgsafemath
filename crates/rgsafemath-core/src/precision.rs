// MIT License
// Copyright (c) 2027 Rohit Goswami <rgoswami@ieee.org>

//! Device-independent precision ladder, error budgets, and certified escalation transitions.
//!
//! The order of [`PrecisionTier`] fixes identifiers. [`crate::bounds`] describes what each tier
//! offers and judges error bounds with a fixed unit.
//!
//! These `no_std` value types define the shared accuracy vocabulary between `rgsafemath-core`
//! kernels and adaptive batch planners such as `rgweave`. Hardware realization (native GPU FP64,
//! INT8 Tensor Core Ozaki Scheme II CRT, CPU AVX-512 VNNI/AMX CRT, or SIMD EFT) is chosen
//! separately from [`PrecisionTier`] so escalation strictly advances numerical accuracy rather
//! than oscillating across hardware backends.

/// Ordered, device-independent numerical accuracy rungs.
///
/// Bitmask encoding for supported-tier sets uses `1u32 << (tier as u8)` via [`Self::mask_bit`].
#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum PrecisionTier {
    /// 8-bit floating point (E4M3, 3-bit mantissa, narrow exponent).
    Fp8E4M3 = 0,
    /// 8-bit floating point (E5M2, 2-bit mantissa, IEEE binary16 exponent).
    Fp8E5M2 = 1,
    /// Brain floating point (16-bit, 7-bit mantissa, binary32 exponent).
    Bf16 = 2,
    /// IEEE 754 binary16 (10-bit mantissa, 5-bit exponent).
    F16 = 3,
    /// TensorFloat-32 (10-bit mantissa, binary32 exponent).
    Tf32 = 4,
    /// IEEE 754 binary32 (23-bit mantissa, 8-bit exponent).
    F32 = 5,
    /// IEEE 754 binary64 (52-bit mantissa, 11-bit exponent).
    F64 = 6,
    /// Error-free transformation compensated arithmetic (`Sum2` / `Dot2`, ~106-bit effective).
    EftSum2Dot2 = 7,
    /// Ozaki Scheme II modular CRT emulation (modulus count chosen via `ozaki_moduli_for_error`).
    OzakiII = 8,
    /// Rank-invariant 552-byte wire superaccumulator (`ReproAcc`, exact binary64 rounding).
    ReproAcc = 9,
    /// IEEE 754 binary128 quadruple precision (113-bit significand).
    Binary128 = 10,
    /// Directed-rounding certified interval enclosure.
    IntervalCertified = 11,
}

impl PrecisionTier {
    /// All twelve rungs in ascending [`Ord`] order.
    pub const ALL: [Self; 12] = [
        Self::Fp8E4M3,
        Self::Fp8E5M2,
        Self::Bf16,
        Self::F16,
        Self::Tf32,
        Self::F32,
        Self::F64,
        Self::EftSum2Dot2,
        Self::OzakiII,
        Self::ReproAcc,
        Self::Binary128,
        Self::IntervalCertified,
    ];

    /// Bitmask holding all twelve precision rungs.
    pub const ALL_MASK: u32 = (1u32 << 12) - 1;

    /// Single-bit mask `1u32 << (self as u8)` for capability bitmasks.
    #[must_use]
    pub const fn mask_bit(self) -> u32 {
        1u32 << (self as u8)
    }

    /// Decode a `repr(u8)` discriminant into a [`PrecisionTier`].
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Fp8E4M3),
            1 => Some(Self::Fp8E5M2),
            2 => Some(Self::Bf16),
            3 => Some(Self::F16),
            4 => Some(Self::Tf32),
            5 => Some(Self::F32),
            6 => Some(Self::F64),
            7 => Some(Self::EftSum2Dot2),
            8 => Some(Self::OzakiII),
            9 => Some(Self::ReproAcc),
            10 => Some(Self::Binary128),
            11 => Some(Self::IntervalCertified),
            _ => None,
        }
    }

    /// Exponent-bit rank used by [`next_rung`] to skip narrower-exponent peers after overflow or
    /// subnormal underflow.
    #[must_use]
    pub const fn exponent_bits(self) -> u8 {
        match self {
            Self::Fp8E4M3 => 4,
            Self::Fp8E5M2 | Self::F16 => 5,
            Self::Bf16 | Self::Tf32 | Self::F32 => 8,
            Self::F64 | Self::EftSum2Dot2 | Self::OzakiII | Self::ReproAcc => 11,
            Self::Binary128 | Self::IntervalCertified => 15,
        }
    }

    /// Nominal unit roundoff `u = 2^-p` associated with this rung.
    #[must_use]
    pub const fn nominal_unit_roundoff(self) -> f64 {
        const fn pow2_neg(p: u64) -> f64 {
            f64::from_bits((1023 - p) << 52)
        }
        match self {
            Self::Fp8E4M3 => pow2_neg(4),
            Self::Fp8E5M2 => pow2_neg(3),
            Self::Bf16 => pow2_neg(8),
            Self::F16 | Self::Tf32 => pow2_neg(11),
            Self::F32 => pow2_neg(24),
            Self::F64 => pow2_neg(53),
            Self::EftSum2Dot2 | Self::OzakiII | Self::ReproAcc => pow2_neg(106),
            Self::Binary128 | Self::IntervalCertified => pow2_neg(113),
        }
    }
}

/// Bit 0 of [`ErrorBudget::flags`]: require bit-exact rank/thread-invariant reduction.
pub const FLAG_REQUIRE_RANK_INVARIANT: u32 = 1 << 0;
/// Bit 1 of [`ErrorBudget::flags`]: require directed-rounding certified interval enclosure.
pub const FLAG_REQUIRE_CERTIFIED_ENCLOSURE: u32 = 1 << 1;
/// Bit 2 of [`ErrorBudget::flags`]: allow hardware-emulated extended precision (e.g. Ozaki-II).
pub const FLAG_ALLOW_EMULATION: u32 = 1 << 2;
/// Bit 3 of [`ErrorBudget::flags`]: return best outputs plus flags on exhaustion instead of failing.
pub const FLAG_RETURN_BEST_ON_EXHAUSTED: u32 = 1 << 3;

/// Caller-specified accuracy contract governing lowering and certified escalation.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ErrorBudget {
    /// Maximum acceptable relative error (`NaN` means unconstrained).
    #[cfg_attr(feature = "serde", serde(with = "crate::bounds::nan_as_none"))]
    pub max_rel_err: f64,
    /// Maximum acceptable absolute error (`NaN` means unconstrained).
    #[cfg_attr(feature = "serde", serde(with = "crate::bounds::nan_as_none"))]
    pub max_abs_err: f64,
    /// Maximum acceptable error in ULPs (`NaN` means unconstrained).
    #[cfg_attr(feature = "serde", serde(with = "crate::bounds::nan_as_none"))]
    pub max_ulp: f64,
    /// Lowest acceptable starting rung.
    pub min_tier: PrecisionTier,
    /// Highest permissible escalation rung.
    pub max_tier: PrecisionTier,
    /// Maximum number of escalation retries (`0` means single-pass lowering only).
    pub max_rungs: u8,
    /// Bitflags (`FLAG_REQUIRE_*`, `FLAG_ALLOW_EMULATION`, `FLAG_RETURN_BEST_ON_EXHAUSTED`).
    pub flags: u32,
}

impl ErrorBudget {
    /// Throughput-first screening contract (`Bf16` through `F32`, up to 1 escalation pass).
    #[must_use]
    pub const fn screening() -> Self {
        Self {
            max_rel_err: 1e-3,
            max_abs_err: f64::NAN,
            max_ulp: f64::NAN,
            min_tier: PrecisionTier::Bf16,
            max_tier: PrecisionTier::F32,
            max_rungs: 1,
            flags: FLAG_ALLOW_EMULATION | FLAG_RETURN_BEST_ON_EXHAUSTED,
        }
    }

    /// IEEE-754 binary64 accuracy contract, allowing Ozaki-II hardware emulation and escalation up
    /// to `OzakiII`.
    #[must_use]
    pub const fn ieee64() -> Self {
        Self {
            max_rel_err: 1e-14,
            max_abs_err: f64::NAN,
            max_ulp: f64::NAN,
            min_tier: PrecisionTier::F64,
            max_tier: PrecisionTier::OzakiII,
            max_rungs: 2,
            flags: FLAG_ALLOW_EMULATION,
        }
    }

    /// Compensated accuracy contract (`EftSum2Dot2` through `Binary128`).
    #[must_use]
    pub const fn compensated() -> Self {
        Self {
            max_rel_err: 1e-15,
            max_abs_err: f64::NAN,
            max_ulp: 1.0,
            min_tier: PrecisionTier::EftSum2Dot2,
            max_tier: PrecisionTier::Binary128,
            max_rungs: 3,
            flags: FLAG_ALLOW_EMULATION,
        }
    }

    /// Bit-exact rank- and thread-invariant reduction contract via `ReproAcc`.
    #[must_use]
    pub const fn bit_exact() -> Self {
        Self {
            max_rel_err: PrecisionTier::F64.nominal_unit_roundoff(),
            max_abs_err: f64::NAN,
            max_ulp: 0.5,
            min_tier: PrecisionTier::ReproAcc,
            max_tier: PrecisionTier::ReproAcc,
            max_rungs: 0,
            flags: FLAG_REQUIRE_RANK_INVARIANT | FLAG_ALLOW_EMULATION,
        }
    }

    /// Certified directed-rounding interval contract.
    #[must_use]
    pub const fn certified_interval() -> Self {
        Self {
            max_rel_err: 1e-15,
            max_abs_err: f64::NAN,
            max_ulp: f64::NAN,
            min_tier: PrecisionTier::IntervalCertified,
            max_tier: PrecisionTier::IntervalCertified,
            max_rungs: 0,
            flags: FLAG_REQUIRE_CERTIFIED_ENCLOSURE | FLAG_ALLOW_EMULATION,
        }
    }

    /// Whether hardware-emulated rungs such as `OzakiII` are allowed.
    #[must_use]
    pub const fn allows_emulation(&self) -> bool {
        (self.flags & FLAG_ALLOW_EMULATION) != 0
    }

    /// Whether rank-invariant reduction semantics are required.
    #[must_use]
    pub const fn requires_rank_invariant(&self) -> bool {
        (self.flags & FLAG_REQUIRE_RANK_INVARIANT) != 0
    }

    /// Whether certified interval enclosures are required.
    #[must_use]
    pub const fn requires_certified_enclosure(&self) -> bool {
        (self.flags & FLAG_REQUIRE_CERTIFIED_ENCLOSURE) != 0
    }

    /// Whether exhausting `max_rungs` returns best-effort outputs instead of failing.
    #[must_use]
    pub const fn returns_best_on_exhausted(&self) -> bool {
        (self.flags & FLAG_RETURN_BEST_ON_EXHAUSTED) != 0
    }

    /// Effective relative tolerance derived from `max_rel_err`, `max_ulp`, and `min_tier`.
    #[must_use]
    pub fn effective_rel_tol(&self) -> f64 {
        let mut tol = self.min_tier.nominal_unit_roundoff();
        if self.max_rel_err.is_finite() && self.max_rel_err > 0.0 {
            tol = self.max_rel_err;
        }
        if self.max_ulp.is_finite() && self.max_ulp > 0.0 {
            let ulp_tol = self.max_ulp * PrecisionTier::F64.nominal_unit_roundoff();
            if !(self.max_rel_err.is_finite() && self.max_rel_err > 0.0) || ulp_tol < tol {
                tol = ulp_tol;
            }
        }
        tol
    }
}

/// Bit 0 of [`EscalationSignal::flags`]: overflow detected during kernel execution.
pub const SIGNAL_OVERFLOW: u32 = 1 << 0;
/// Bit 1 of [`EscalationSignal::flags`]: subnormal flush or underflow detected.
pub const SIGNAL_UNDERFLOW_SUBNORMAL: u32 = 1 << 1;
/// Bit 2 of [`EscalationSignal::flags`]: NaN detected in kernel output or intermediate.
pub const SIGNAL_NAN_DETECTED: u32 = 1 << 2;
/// Bit 3 of [`EscalationSignal::flags`]: caller convergence/residual gate rejected this item.
pub const SIGNAL_CALLER_REJECTED: u32 = 1 << 3;

/// Per-item telemetry returned by an error-probing kernel stage.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EscalationSignal {
    /// Stable item index in the batch.
    pub item_index: u64,
    /// Relative or absolute residual norm (`NaN` if not reported).
    #[cfg_attr(feature = "serde", serde(with = "crate::bounds::nan_as_none"))]
    pub residual_norm: f64,
    /// Condition-number estimate (`NaN` if not reported).
    #[cfg_attr(feature = "serde", serde(with = "crate::bounds::nan_as_none"))]
    pub cond_est: f64,
    /// Certified interval width (`NaN` if not reported).
    #[cfg_attr(feature = "serde", serde(with = "crate::bounds::nan_as_none"))]
    pub interval_width: f64,
    /// Bitflags (`SIGNAL_OVERFLOW`, `SIGNAL_UNDERFLOW_SUBNORMAL`, `SIGNAL_NAN_DETECTED`,
    /// `SIGNAL_CALLER_REJECTED`).
    pub flags: u32,
}

impl EscalationSignal {
    /// Construct a clean passing signal for `item_index`.
    #[must_use]
    pub const fn ok(item_index: u64) -> Self {
        Self {
            item_index,
            residual_norm: f64::NAN,
            cond_est: f64::NAN,
            interval_width: f64::NAN,
            flags: 0,
        }
    }

    /// Whether this item breaches `budget` at `current` precision and must escalate.
    ///
    /// An infinite or negative report breaches every budget. `max_ulp` counts units in the last
    /// place of binary64 and limits `cond_est` times the unit roundoff of `current`.
    /// `residual_norm` and `interval_width` have no unit of their own, so a kernel that reports
    /// them has to use the unit of the limit that the budget sets.
    /// [`ErrorBudget::admits`] judges an [`ErrorBound`](crate::ErrorBound), whose unit is fixed.
    #[must_use]
    pub fn breaches(&self, budget: &ErrorBudget, current: PrecisionTier) -> bool {
        if self.flags != 0 {
            return true;
        }
        let invalid = |x: f64| !x.is_nan() && !(x.is_finite() && x >= 0.0);
        if invalid(self.residual_norm) || invalid(self.cond_est) || invalid(self.interval_width) {
            return true;
        }
        if self.cond_est > 0.0 && budget.max_ulp.is_finite() {
            let est_rel = self.cond_est * current.nominal_unit_roundoff();
            if est_rel > budget.max_ulp * PrecisionTier::F64.nominal_unit_roundoff() {
                return true;
            }
        }
        if self.residual_norm.is_finite() {
            if budget.max_abs_err.is_finite() && self.residual_norm > budget.max_abs_err {
                return true;
            }
            if budget.max_rel_err.is_finite() && self.residual_norm > budget.max_rel_err {
                return true;
            }
        }
        if self.interval_width.is_finite() {
            if budget.max_abs_err.is_finite() && self.interval_width > budget.max_abs_err {
                return true;
            }
            if budget.max_rel_err.is_finite() && self.interval_width > budget.max_rel_err {
                return true;
            }
        }
        if self.cond_est.is_finite() && self.cond_est > 0.0 {
            let est_rel = self.cond_est * current.nominal_unit_roundoff();
            if budget.max_rel_err.is_finite() && est_rel > budget.max_rel_err {
                return true;
            }
        }
        false
    }
}

/// Pure deterministic transition from `current` to the next strictly higher eligible tier in
/// `supported_mask` respecting `budget` and `signal`.
///
/// Exponent-range failures (`SIGNAL_OVERFLOW` or `SIGNAL_UNDERFLOW_SUBNORMAL`) skip directly to
/// the first eligible rung with strictly more exponent bits than `current` (for example, `F16`
/// overflow jumps straight to `F32`, never to `Bf16` when `F32` is supported, and `F32` overflow
/// jumps straight to `F64`).
///
/// Always strictly advances (`next > current`), guaranteeing termination in at most 11 steps.
#[must_use]
pub const fn next_rung(
    current: PrecisionTier,
    supported_mask: u32,
    budget: &ErrorBudget,
    signal: &EscalationSignal,
) -> Option<PrecisionTier> {
    let cur_raw = current as u8;
    let max_raw = budget.max_tier as u8;
    if cur_raw >= max_raw {
        return None;
    }

    let range_fault = (signal.flags & (SIGNAL_OVERFLOW | SIGNAL_UNDERFLOW_SUBNORMAL)) != 0;
    let cur_exp = current.exponent_bits();
    let allow_emu = (budget.flags & FLAG_ALLOW_EMULATION) != 0;

    let mut raw = cur_raw + 1;
    while raw <= max_raw {
        if let Some(cand) = PrecisionTier::from_u8(raw) {
            let supported = (supported_mask & cand.mask_bit()) != 0;
            let emu_ok = allow_emu || !matches!(cand, PrecisionTier::OzakiII);
            let exp_ok = if range_fault {
                // On range faults in F16, prefer F32+ over Bf16 unless only Bf16 sits higher,
                // which cannot happen because Bf16 < F16 in PrecisionTier order.
                cand.exponent_bits() > cur_exp
            } else {
                true
            };
            if supported && emu_ok && exp_ok {
                return Some(cand);
            }
        }
        raw += 1;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_u8_roundtrips_all_tiers() {
        for (idx, &tier) in PrecisionTier::ALL.iter().enumerate() {
            assert_eq!(tier as usize, idx);
            assert_eq!(PrecisionTier::from_u8(idx as u8), Some(tier));
            assert_eq!(tier.mask_bit(), 1u32 << idx);
        }
        assert_eq!(PrecisionTier::from_u8(12), None);
        assert_eq!(PrecisionTier::from_u8(255), None);
    }

    #[test]
    fn next_rung_strictly_advances_and_terminates() {
        let budget = ErrorBudget {
            max_rel_err: 1e-15,
            max_abs_err: f64::NAN,
            max_ulp: f64::NAN,
            min_tier: PrecisionTier::Fp8E4M3,
            max_tier: PrecisionTier::IntervalCertified,
            max_rungs: 12,
            flags: FLAG_ALLOW_EMULATION,
        };
        let sig = EscalationSignal {
            flags: SIGNAL_CALLER_REJECTED,
            ..EscalationSignal::ok(0)
        };
        let mut cur = PrecisionTier::Fp8E4M3;
        let mut steps = 0usize;
        while let Some(nxt) = next_rung(cur, PrecisionTier::ALL_MASK, &budget, &sig) {
            assert!(nxt > cur);
            cur = nxt;
            steps += 1;
            assert!(steps <= PrecisionTier::ALL.len());
        }
        assert_eq!(cur, PrecisionTier::IntervalCertified);
        assert_eq!(steps, PrecisionTier::ALL.len() - 1);
    }

    #[test]
    fn overflow_jumps_to_wider_exponent_range() {
        let budget = ErrorBudget {
            min_tier: PrecisionTier::Fp8E4M3,
            max_tier: PrecisionTier::Binary128,
            ..ErrorBudget::ieee64()
        };
        let overflow = EscalationSignal {
            flags: SIGNAL_OVERFLOW,
            ..EscalationSignal::ok(7)
        };
        // F16 overflow skips Tf32? Tf32 has 8-bit exponent > 5; with only F16/F32/F64 supported,
        // F16 overflow lands directly on F32.
        let mask_std = PrecisionTier::F16.mask_bit()
            | PrecisionTier::F32.mask_bit()
            | PrecisionTier::F64.mask_bit();
        assert_eq!(
            next_rung(PrecisionTier::F16, mask_std, &budget, &overflow),
            Some(PrecisionTier::F32)
        );
        // F32 overflow skips nothing lower and jumps to F64 (11-bit exponent > 8).
        assert_eq!(
            next_rung(
                PrecisionTier::F32,
                PrecisionTier::ALL_MASK,
                &budget,
                &overflow
            ),
            Some(PrecisionTier::F64)
        );
        // F64 overflow jumps past EftSum2Dot2/OzakiII/ReproAcc (all 11-bit exponent) directly to Binary128 (15-bit).
        assert_eq!(
            next_rung(
                PrecisionTier::F64,
                PrecisionTier::ALL_MASK,
                &budget,
                &overflow
            ),
            Some(PrecisionTier::Binary128)
        );
    }

    #[test]
    fn emulation_flag_masks_ozaki() {
        let mut budget = ErrorBudget::compensated();
        budget.flags &= !FLAG_ALLOW_EMULATION;
        let sig = EscalationSignal {
            flags: SIGNAL_CALLER_REJECTED,
            ..EscalationSignal::ok(3)
        };
        assert_eq!(
            next_rung(
                PrecisionTier::EftSum2Dot2,
                PrecisionTier::ALL_MASK,
                &budget,
                &sig
            ),
            Some(PrecisionTier::ReproAcc)
        );
    }

    #[test]
    fn breaches_handles_nan_and_condition_estimate() {
        let budget = ErrorBudget::ieee64();
        assert!(!EscalationSignal::ok(0).breaches(&budget, PrecisionTier::F64));

        // Condition number 1e6 in F64 => est_rel ~ 1.1e-10 > 1e-14 => breaches.
        let ill = EscalationSignal {
            cond_est: 1e6,
            ..EscalationSignal::ok(1)
        };
        assert!(ill.breaches(&budget, PrecisionTier::F64));

        // Condition number 10 in F64 => est_rel ~ 1.1e-15 <= 1e-14 => passes.
        let well = EscalationSignal {
            cond_est: 10.0,
            ..EscalationSignal::ok(2)
        };
        assert!(!well.breaches(&budget, PrecisionTier::F64));

        // Residual > max_rel_err breaches.
        let bad_res = EscalationSignal {
            residual_norm: 1e-10,
            ..EscalationSignal::ok(3)
        };
        assert!(bad_res.breaches(&budget, PrecisionTier::F64));
    }

    #[test]
    fn exhaustive_next_rung_monotonicity_and_bounds() {
        let masks = [
            0u32,
            PrecisionTier::ALL_MASK,
            PrecisionTier::F32.mask_bit() | PrecisionTier::F64.mask_bit(),
            PrecisionTier::Fp8E4M3.mask_bit()
                | PrecisionTier::Bf16.mask_bit()
                | PrecisionTier::F16.mask_bit()
                | PrecisionTier::F32.mask_bit()
                | PrecisionTier::F64.mask_bit()
                | PrecisionTier::OzakiII.mask_bit()
                | PrecisionTier::Binary128.mask_bit(),
            PrecisionTier::ALL_MASK & !PrecisionTier::OzakiII.mask_bit(),
        ];
        let flag_sets = [
            0u32,
            SIGNAL_OVERFLOW,
            SIGNAL_UNDERFLOW_SUBNORMAL,
            SIGNAL_NAN_DETECTED,
            SIGNAL_CALLER_REJECTED,
            SIGNAL_OVERFLOW | SIGNAL_NAN_DETECTED,
        ];
        for &mask in &masks {
            for &max_tier in &PrecisionTier::ALL {
                for &allow_emu in &[false, true] {
                    let budget = ErrorBudget {
                        max_rel_err: 1e-14,
                        max_abs_err: f64::NAN,
                        max_ulp: f64::NAN,
                        min_tier: PrecisionTier::Fp8E4M3,
                        max_tier,
                        max_rungs: 12,
                        flags: if allow_emu { FLAG_ALLOW_EMULATION } else { 0 },
                    };
                    for &sig_flags in &flag_sets {
                        let sig = EscalationSignal {
                            flags: sig_flags,
                            ..EscalationSignal::ok(0)
                        };
                        for &start in &PrecisionTier::ALL {
                            let mut cur = start;
                            let mut steps = 0usize;
                            while let Some(nxt) = next_rung(cur, mask, &budget, &sig) {
                                assert!(nxt > cur);
                                assert!(nxt <= max_tier);
                                assert_ne!(mask & nxt.mask_bit(), 0);
                                if !allow_emu {
                                    assert_ne!(nxt, PrecisionTier::OzakiII);
                                }
                                if (sig_flags & (SIGNAL_OVERFLOW | SIGNAL_UNDERFLOW_SUBNORMAL)) != 0
                                {
                                    assert!(nxt.exponent_bits() > cur.exponent_bits());
                                }
                                cur = nxt;
                                steps += 1;
                                assert!(steps < PrecisionTier::ALL.len());
                            }
                        }
                    }
                }
            }
        }
    }
}
