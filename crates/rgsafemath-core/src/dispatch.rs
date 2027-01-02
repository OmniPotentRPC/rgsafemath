// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Online linear contextual bandit for bit-exact GEMM arm selection.
//!
//! The reward is `ln(elapsed_ns)`. Each arm keeps a Gaussian posterior over
//! a 6-coefficient mean. A rank-1 Sherman-Morrison step updates that
//! posterior in `O(D^2)` with no heap traffic.
//!
//! Before any observation, an arm costs the time that it is expected to take. For the
//! two arms without a CRT, that comes from the model behind `ExactResidualEngine::Auto`,
//! and the first pick is the engine that `gemm_exact_residual` would take. The arm of
//! the dense engine first certifies as many outputs as it can. It costs less where that
//! is expected to save time. One factor for both engines fits the model to the times in
//! `benchmarks/results/exact_gemm_arms_9950x.tsv`, which come from a Ryzen 9 9950X.
//! `crates/rgsafemath-core/examples/exact_gemm_arms.rs` writes that table and
//! `scripts/fit_dispatch_prior.py` turns it into `COLD_START`.

use crate::exact::Expected;
use crate::hwtopo::HardwareTopology;

const DIM: usize = 6;
const N_ARMS: usize = 4;
/// Observation noise on `ln(elapsed_ns)`.
const NOISE_VAR: f64 = 0.25;
/// Prior variance on each coefficient. Sized so one benchmark-scale feature
/// vector carries about as much information as `NOISE_VAR`.
const PRIOR_VAR: f64 = 5.2e-4;
/// Do not explore an arm whose posterior mean is this much worse.
const DOMINANCE_LN: f64 = 0.587_786_664_902_119; // ln(1.8)
/// Mean of `ln(elapsed_ns)` over [`context_features`] before any observation, in
/// [`ExactGemmArm::ALL`] order.
///
/// A CRT arm costs as much as the dense engine, unless its context comes from
/// [`expect_of_crt`].
const COLD_START: [[f64; DIM]; N_ARMS] = [
    [-0.135, 1.0, 0.0, 0.0, 0.0, 0.0],
    [-0.135, 0.0, 1.0, 0.0, 0.0, 0.0],
    [-0.135, 1.0, 0.0, 0.0, 0.0, 0.0],
    [-0.135, 1.0, 0.0, 0.0, 0.0, 0.0],
];

/// Bit-exact GEMM implementation the dispatcher can run.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExactGemmArm {
    BoundedLimb,
    SparsePanel,
    OutputLatticeCrt,
    OutputLatticeLowByte,
}

impl ExactGemmArm {
    /// All four bit-exact GEMM arms in [`DispatcherStats`] counter order.
    pub const ALL: [Self; N_ARMS] = [
        Self::BoundedLimb,
        Self::SparsePanel,
        Self::OutputLatticeCrt,
        Self::OutputLatticeLowByte,
    ];

    pub(crate) const fn index(self) -> usize {
        match self {
            Self::BoundedLimb => 0,
            Self::SparsePanel => 1,
            Self::OutputLatticeCrt => 2,
            Self::OutputLatticeLowByte => 3,
        }
    }

    #[cfg(feature = "std")]
    fn name(self) -> &'static str {
        match self {
            Self::BoundedLimb => "bounded_limb",
            Self::SparsePanel => "sparse_panel",
            Self::OutputLatticeCrt => "output_lattice_crt",
            Self::OutputLatticeLowByte => "output_lattice_low_byte",
        }
    }
}

/// How [`BayesianDispatcher::select`] turns posteriors into an arm.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DispatchPolicy {
    /// Argmin of the posterior mean. This is also the `no_std` policy.
    AnalyticalOnly,
    /// Argmin of `mean - beta * std`, with the dominance guard.
    BayesianLcb { beta: f64 },
    /// One deterministic Box-Muller / Cholesky draw per arm.
    Thompson { seed: u64 },
}

/// Observation counters for the four arms, in [`ExactGemmArm::ALL`] order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DispatcherStats {
    pub observations: [u64; N_ARMS],
    pub total_ns: [u64; N_ARMS],
    pub selects: [u64; N_ARMS],
    pub policy: DispatchPolicy,
}

#[derive(Clone, Copy, Debug)]
struct ArmPosterior<const D: usize> {
    mu: [f64; D],
    sigma: [[f64; D]; D],
    obs_count: u64,
    total_ns: u64,
    selects: u64,
}

impl<const D: usize> ArmPosterior<D> {
    fn new(mu: [f64; D], prior_var: f64) -> Self {
        let mut sigma = [[0.0; D]; D];
        for (i, row) in sigma.iter_mut().enumerate() {
            row[i] = prior_var;
        }
        Self {
            mu,
            sigma,
            obs_count: 0,
            total_ns: 0,
            selects: 0,
        }
    }
}

/// Stack-allocated online linear contextual bandit over `K` arms and `D` context features.
///
/// The reward is `ln(elapsed_ns)`. Each arm keeps a Gaussian posterior over a `D`-coefficient
/// mean updated in `O(D^2)` via rank-1 Sherman-Morrison without heap allocation.
///
/// Compile-time invariant: `1 <= D` and `1 <= K <= 64` so arm eligibility bitmasks fit in `u64`.
#[derive(Clone, Debug)]
pub struct ContextualBandit<const D: usize, const K: usize> {
    arms: [ArmPosterior<D>; K],
    noise_var: f64,
    dominance_ln: f64,
    policy: DispatchPolicy,
}

impl<const D: usize, const K: usize> ContextualBandit<D, K> {
    /// Construct a cold-started bandit with per-arm prior means and isotropic prior variance.
    #[must_use]
    pub fn from_priors(
        cold_start: [[f64; D]; K],
        prior_var: f64,
        noise_var: f64,
        dominance_ln: f64,
        policy: DispatchPolicy,
    ) -> Self {
        const {
            assert!(D > 0, "ContextualBandit requires D >= 1");
            assert!(K > 0 && K <= 64, "ContextualBandit requires 1 <= K <= 64");
        }
        let arms = cold_start.map(|mu| ArmPosterior::new(mu, prior_var));
        Self {
            arms,
            noise_var: if noise_var.is_finite() && noise_var > 0.0 {
                noise_var
            } else {
                NOISE_VAR
            },
            dominance_ln: if dominance_ln.is_finite() && dominance_ln >= 0.0 {
                dominance_ln
            } else {
                DOMINANCE_LN
            },
            policy,
        }
    }

    /// Restore all arm posteriors to `cold_start` with isotropic variance `prior_var`, keeping the
    /// current policy and noise/dominance parameters.
    pub fn reset_to_priors(&mut self, cold_start: [[f64; D]; K], prior_var: f64) {
        self.arms = cold_start.map(|mu| ArmPosterior::new(mu, prior_var));
    }

    /// Replace the selection policy without clearing learned posteriors.
    pub fn set_policy(&mut self, policy: DispatchPolicy) {
        self.policy = policy;
    }

    /// Active selection policy.
    #[must_use]
    pub const fn policy(&self) -> DispatchPolicy {
        self.policy
    }

    /// Observation counts for all `K` arms.
    #[must_use]
    pub fn counts(&self) -> [u64; K] {
        let mut out = [0u64; K];
        for (dst, arm) in out.iter_mut().zip(&self.arms) {
            *dst = arm.obs_count;
        }
        out
    }

    /// Cumulative observed nanoseconds for all `K` arms.
    #[must_use]
    pub fn total_ns(&self) -> [u64; K] {
        let mut out = [0u64; K];
        for (dst, arm) in out.iter_mut().zip(&self.arms) {
            *dst = arm.total_ns;
        }
        out
    }

    /// Selection counts for all `K` arms.
    #[must_use]
    pub fn selects(&self) -> [u64; K] {
        let mut out = [0u64; K];
        for (dst, arm) in out.iter_mut().zip(&self.arms) {
            *dst = arm.selects;
        }
        out
    }

    /// Current posterior mean vector for `arm` (`None` if `arm >= K`).
    #[must_use]
    pub fn arm_mean(&self, arm: usize) -> Option<[f64; D]> {
        self.arms.get(arm).map(|a| a.mu)
    }

    /// Current posterior covariance matrix for `arm` (`None` if `arm >= K`).
    #[must_use]
    pub fn arm_cov(&self, arm: usize) -> Option<[[f64; D]; D]> {
        self.arms.get(arm).map(|a| a.sigma)
    }

    /// Read-only posterior `(mean, std)` of `ln(elapsed_ns)` for `arm` at `features`.
    ///
    /// Returns `(f64::INFINITY, f64::INFINITY)` if `arm >= K` or if any feature is non-finite.
    #[must_use]
    pub fn predict_log_ns(&self, arm: usize, features: &[f64; D]) -> (f64, f64) {
        if arm >= K || features.iter().any(|v| !v.is_finite()) {
            return (f64::INFINITY, f64::INFINITY);
        }
        let mean = dot_d(*features, self.arms[arm].mu);
        let var = self.variance(arm, *features);
        if !mean.is_finite() || var.is_nan() || var < 0.0 {
            return (f64::INFINITY, f64::INFINITY);
        }
        (mean, sqrt_f64(var))
    }

    /// Lowest-cost eligible arm in `active_mask` without mutating selection counters, using a
    /// distinct context feature vector per arm.
    #[must_use]
    pub fn select_masked_per_arm(&self, phis: &[[f64; D]; K], active_mask: u64) -> Option<usize> {
        let valid_mask = if K == 64 {
            active_mask
        } else {
            active_mask & ((1u64 << K) - 1)
        };
        if valid_mask == 0 {
            return None;
        }
        let first_eligible = valid_mask.trailing_zeros() as usize;
        if phis.as_flattened().iter().any(|v| !v.is_finite()) {
            return Some(first_eligible);
        }
        let mut mean = [f64::INFINITY; K];
        let mut best_mean = f64::INFINITY;
        for i in 0..K {
            if ((valid_mask >> i) & 1) == 0 {
                continue;
            }
            mean[i] = dot_d(phis[i], self.arms[i].mu);
            if mean[i] < best_mean {
                best_mean = mean[i];
            }
        }
        let guard = matches!(self.policy, DispatchPolicy::BayesianLcb { .. });
        let mut best_arm = first_eligible;
        let mut best_score = f64::INFINITY;
        let mut any = false;
        for i in 0..K {
            if ((valid_mask >> i) & 1) == 0 || !mean[i].is_finite() {
                continue;
            }
            if guard && mean[i] > best_mean + self.dominance_ln {
                continue;
            }
            let score = self.score(i, phis[i], mean[i]);
            if !any || score < best_score {
                best_score = score;
                best_arm = i;
                any = true;
            }
        }
        if !any {
            for (i, &m) in mean.iter().enumerate() {
                if ((valid_mask >> i) & 1) != 0 && m <= best_mean {
                    best_arm = i;
                    break;
                }
            }
        }
        Some(best_arm)
    }

    /// Lowest-cost eligible arm in `active_mask` without mutating selection counters, using a
    /// shared feature vector across all arms.
    #[must_use]
    pub fn select_masked_read_only(&self, features: &[f64; D], active_mask: u64) -> Option<usize> {
        self.select_masked_per_arm(&[*features; K], active_mask)
    }

    /// Select the lowest-cost eligible arm in `active_mask` and increment its selection counter.
    #[must_use]
    pub fn select_masked(&mut self, features: &[f64; D], active_mask: u64) -> Option<usize> {
        let arm = self.select_masked_read_only(features, active_mask)?;
        self.arms[arm].selects = self.arms[arm].selects.saturating_add(1);
        Some(arm)
    }

    /// Rank-1 Sherman-Morrison update using an explicit `log_elapsed_ns = ln(elapsed_ns)`.
    ///
    /// Out-of-range arm indices or non-finite inputs are ignored; numerical anomalies roll back.
    pub fn observe_log_ns(&mut self, arm: usize, features: &[f64; D], log_elapsed_ns: f64) {
        self.observe_inner(arm, features, log_elapsed_ns, 0);
    }

    /// Rank-1 Sherman-Morrison update from a raw nanosecond duration.
    ///
    /// Zero durations, out-of-range arm indices, or non-finite features are ignored.
    pub fn observe_ns(&mut self, arm: usize, features: &[f64; D], elapsed_ns: u128) {
        if elapsed_ns == 0 {
            return;
        }
        let y = ln_f64(elapsed_ns as f64);
        let ns = u64::try_from(elapsed_ns).unwrap_or(u64::MAX);
        self.observe_inner(arm, features, y, ns);
    }

    fn observe_inner(&mut self, arm: usize, features: &[f64; D], y: f64, add_ns: u64) {
        if arm >= K || !y.is_finite() || features.iter().any(|v| !v.is_finite()) {
            return;
        }
        let phi = *features;
        let slot = &mut self.arms[arm];
        let saved = *slot;
        let mut sphi = [0.0; D];
        for (out, &row) in sphi.iter_mut().zip(&slot.sigma) {
            *out = dot_d(row, phi);
        }
        let quad = dot_d(phi, sphi);
        let denom = self.noise_var + quad;
        let resid = y - dot_d(phi, slot.mu);
        let step = resid / denom;
        for (mu_i, &sphi_i) in slot.mu.iter_mut().zip(&sphi) {
            *mu_i += sphi_i * step;
        }
        let scale = 1.0 / denom;
        for (row, &sphi_i) in slot.sigma.iter_mut().zip(&sphi) {
            for (cell, &sphi_j) in row.iter_mut().zip(&sphi) {
                *cell -= sphi_i * sphi_j * scale;
            }
        }
        slot.obs_count = slot.obs_count.saturating_add(1);
        slot.total_ns = slot.total_ns.saturating_add(add_ns);
        let nonfinite = slot.mu.iter().any(|v| !v.is_finite())
            || slot
                .sigma
                .iter()
                .any(|row| row.iter().any(|v| !v.is_finite()));
        let neg_diag = (0..D).any(|i| slot.sigma[i][i] < 0.0);
        if nonfinite || neg_diag {
            *slot = saved;
        }
    }

    fn score(&self, index: usize, phi: [f64; D], mean: f64) -> f64 {
        match self.policy {
            DispatchPolicy::AnalyticalOnly => mean,
            DispatchPolicy::BayesianLcb { beta } => {
                let var = self.variance(index, phi);
                if !mean.is_finite() || var.is_nan() || var < 0.0 {
                    return f64::INFINITY;
                }
                let std = sqrt_f64(var);
                mean - beta.max(0.0) * std
            }
            DispatchPolicy::Thompson { seed } => {
                let theta = self.thompson_theta(index, seed);
                dot_d(phi, theta)
            }
        }
    }

    fn variance(&self, index: usize, phi: [f64; D]) -> f64 {
        let mut sphi = [0.0; D];
        for (out, &row) in sphi.iter_mut().zip(&self.arms[index].sigma) {
            *out = dot_d(row, phi);
        }
        dot_d(phi, sphi)
    }

    fn thompson_theta(&self, index: usize, seed: u64) -> [f64; D] {
        let z = standard_normals_d::<D>(seed, index as u64);
        let lower = cholesky_d(&self.arms[index].sigma);
        let mu = self.arms[index].mu;
        let mut theta = [0.0; D];
        for i in 0..D {
            let mut acc = mu[i];
            for (l_ij, &z_j) in lower[i][..=i].iter().zip(&z[..=i]) {
                acc += l_ij * z_j;
            }
            theta[i] = acc;
        }
        theta
    }

    /// [`Self::from_priors`] that refuses parameters outside their domain instead of replacing
    /// them.
    ///
    /// # Errors
    /// [`BanditError::Parameter`] unless all priors are finite, both variances are positive and
    /// finite, and `dominance_ln` is nonnegative and finite.
    pub fn try_from_priors(
        cold_start: [[f64; D]; K],
        prior_var: f64,
        noise_var: f64,
        dominance_ln: f64,
        policy: DispatchPolicy,
    ) -> Result<Self, BanditError> {
        let positive = |v: f64| v.is_finite() && v > 0.0;
        if !positive(prior_var)
            || !positive(noise_var)
            || !(dominance_ln.is_finite() && dominance_ln >= 0.0)
            || cold_start.as_flattened().iter().any(|v| !v.is_finite())
        {
            return Err(BanditError::Parameter);
        }
        Ok(Self::from_priors(
            cold_start,
            prior_var,
            noise_var,
            dominance_ln,
            policy,
        ))
    }

    /// The learned posteriors and counters.
    #[must_use]
    pub fn state(&self) -> BanditState<D, K> {
        BanditState {
            means: self.arms.map(|a| a.mu),
            covariances: self.arms.map(|a| a.sigma),
            counts: self.counts(),
            selects: self.selects(),
        }
    }

    /// Continues from a saved state. Policy, noise and dominance stay.
    ///
    /// # Errors
    /// [`BanditError::State`] if an entry is not finite or a covariance is not symmetric with a
    /// nonnegative diagonal. The bandit is then unchanged.
    pub fn restore(&mut self, state: &BanditState<D, K>) -> Result<(), BanditError> {
        for (mu, sigma) in state.means.iter().zip(&state.covariances) {
            if mu.iter().any(|v| !v.is_finite()) {
                return Err(BanditError::State);
            }
            for i in 0..D {
                if !(sigma[i][i].is_finite() && sigma[i][i] >= 0.0) {
                    return Err(BanditError::State);
                }
                for j in 0..D {
                    let (a, b) = (sigma[i][j], sigma[j][i]);
                    let scale = sigma[i][i].abs() + sigma[j][j].abs();
                    if !a.is_finite() || (a - b).abs() > 1e-8 * scale + f64::MIN_POSITIVE {
                        return Err(BanditError::State);
                    }
                }
            }
        }
        for (i, arm) in self.arms.iter_mut().enumerate() {
            arm.mu = state.means[i];
            arm.sigma = state.covariances[i];
            arm.obs_count = state.counts[i];
            arm.selects = state.selects[i];
            arm.total_ns = 0;
        }
        Ok(())
    }

    /// Selects among the eligible arms, each with its own context, and counts the selection.
    ///
    /// Only eligible arms are read. An eligible arm whose context or prediction is not finite
    /// is passed over, and `None` means that no arm is left. [`DispatchPolicy::Thompson`] takes
    /// a new draw for every decision, fixed by the seed and the number of earlier decisions,
    /// and respects the dominance guard.
    pub fn select_fresh(&mut self, phis: &[[f64; D]; K], active_mask: u64) -> Option<usize> {
        let mut mean = [f64::INFINITY; K];
        let mut best_mean = f64::INFINITY;
        for i in 0..K {
            if (active_mask >> i) & 1 == 0 || phis[i].iter().any(|v| !v.is_finite()) {
                continue;
            }
            let m = dot_d(phis[i], self.arms[i].mu);
            if m.is_finite() {
                mean[i] = m;
                best_mean = best_mean.min(m);
            }
        }
        let round = self
            .arms
            .iter()
            .fold(0_u64, |n, a| n.wrapping_add(a.selects));
        let mut best: Option<(usize, f64)> = None;
        for i in 0..K {
            if !mean[i].is_finite() {
                continue;
            }
            let guarded = !matches!(self.policy, DispatchPolicy::AnalyticalOnly);
            if guarded && mean[i] > best_mean + self.dominance_ln {
                continue;
            }
            let score = match self.policy {
                DispatchPolicy::Thompson { seed } => {
                    let mixed = mix64(seed ^ mix64(round));
                    dot_d(phis[i], self.thompson_theta(i, mixed))
                }
                _ => self.score(i, phis[i], mean[i]),
            };
            let score = if score.is_nan() { mean[i] } else { score };
            if best.is_none_or(|(_, s)| score < s) {
                best = Some((i, score));
            }
        }
        let (arm, _) = best?;
        self.arms[arm].selects = self.arms[arm].selects.saturating_add(1);
        Some(arm)
    }

    /// Weakens what was learned, so that later observations weigh more after conditions change.
    ///
    /// Every covariance is divided by `factor` in `(0, 1]`, as in discounted linear bandits
    /// (Russac, Vernade and Cappe 2019), and no variance grows beyond `max_var`. Other factors
    /// change nothing.
    pub fn forget(&mut self, factor: f64, max_var: f64) {
        if !(factor > 0.0 && factor <= 1.0 && max_var.is_finite() && max_var > 0.0) {
            return;
        }
        for arm in &mut self.arms {
            // A diagonal congruence keeps the matrix positive semidefinite.
            let scale: [f64; D] = core::array::from_fn(|i| {
                let var = arm.sigma[i][i];
                if var > 0.0 && var < max_var {
                    sqrt_f64((1.0 / factor).min(max_var / var))
                } else {
                    1.0
                }
            });
            for (row, &si) in arm.sigma.iter_mut().zip(&scale) {
                for (cell, &sj) in row.iter_mut().zip(&scale) {
                    *cell *= si * sj;
                }
            }
        }
    }

    #[cfg(test)]
    fn shift_intercept_idx(&mut self, arm: usize, delta: f64) {
        self.arms[arm].mu[0] += delta;
    }
}

/// What a [`ContextualBandit`] has learned.
#[derive(Clone, Debug, PartialEq)]
pub struct BanditState<const D: usize, const K: usize> {
    /// Posterior means of the coefficients.
    pub means: [[f64; D]; K],
    /// Posterior covariances of the coefficients.
    pub covariances: [[[f64; D]; D]; K],
    /// Observations per arm.
    pub counts: [u64; K],
    /// Selections per arm.
    pub selects: [u64; K],
}

/// Why a [`ContextualBandit`] refused its input.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BanditError {
    /// A prior, a variance or the dominance margin is outside its domain.
    Parameter,
    /// A saved state holds invalid numbers.
    State,
}

impl core::fmt::Display for BanditError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::Parameter => "invalid parameter of a contextual bandit",
            Self::State => "invalid saved state of a contextual bandit",
        })
    }
}

impl core::error::Error for BanditError {}

/// The finalizer of SplitMix64.
fn mix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Per-process linear bandit for bit-exact GEMM arm selection. The posterior lives on the stack.
#[derive(Clone, Debug)]
pub struct BayesianDispatcher {
    inner: ContextualBandit<DIM, N_ARMS>,
}

impl BayesianDispatcher {
    /// Cold start, the same on every CPU.
    ///
    /// Both engines run the same scalar code everywhere, and the contexts of the other arms
    /// already contain what the vector instructions of the CPU save. A slower CPU shows in the
    /// first times. The arms that were not timed yet then seem cheaper, and so they get a try.
    #[must_use]
    pub fn new(policy: DispatchPolicy) -> Self {
        Self {
            inner: ContextualBandit::from_priors(
                COLD_START,
                PRIOR_VAR,
                NOISE_VAR,
                DOMINANCE_LN,
                policy,
            ),
        }
    }

    /// The same as [`Self::new`].
    #[deprecated(
        since = "0.14.0",
        note = "the cold start does not depend on the topology, so call `new`"
    )]
    #[must_use]
    pub fn from_topology(policy: DispatchPolicy, _topology: &HardwareTopology) -> Self {
        Self::new(policy)
    }

    pub fn set_policy(&mut self, policy: DispatchPolicy) {
        self.inner.set_policy(policy);
    }

    pub fn reset(&mut self) {
        self.inner.reset_to_priors(COLD_START, PRIOR_VAR);
    }

    #[must_use]
    pub fn stats(&self) -> DispatcherStats {
        DispatcherStats {
            observations: self.inner.counts(),
            total_ns: self.inner.total_ns(),
            selects: self.inner.selects(),
            policy: self.inner.policy(),
        }
    }

    #[inline]
    const fn eligibility_mask(crt_eligible: bool, low_byte_eligible: bool) -> u64 {
        0b0011 | ((crt_eligible as u64) << 2) | ((low_byte_eligible as u64) << 3)
    }

    /// Lowest-cost eligible arm for this context without mutating counters.
    pub(crate) fn select_read_only(
        &self,
        phi: [f64; DIM],
        crt_eligible: bool,
        low_byte_eligible: bool,
    ) -> ExactGemmArm {
        self.select_among([phi; N_ARMS], crt_eligible, low_byte_eligible)
    }

    /// [`Self::select_read_only`] with a context for each arm, see [`arm_features`].
    fn select_among(
        &self,
        phis: ArmFeatures,
        crt_eligible: bool,
        low_byte_eligible: bool,
    ) -> ExactGemmArm {
        let mask = Self::eligibility_mask(crt_eligible, low_byte_eligible);
        match self.inner.select_masked_per_arm(&phis, mask) {
            Some(idx) => ExactGemmArm::ALL[idx],
            None => ExactGemmArm::BoundedLimb,
        }
    }

    /// Lowest-cost eligible arm for this context.
    pub fn select(
        &mut self,
        phi: [f64; DIM],
        crt_eligible: bool,
        low_byte_eligible: bool,
    ) -> ExactGemmArm {
        let best_arm = self.select_read_only(phi, crt_eligible, low_byte_eligible);
        let slot = &mut self.inner.arms[best_arm.index()];
        slot.selects = slot.selects.saturating_add(1);
        best_arm
    }

    /// Rank-1 posterior update for one observed arm.
    ///
    /// A zero duration or a non-finite feature or reward is ignored. `ArmPosterior`
    /// is `Copy`, so a step that leaves a non-finite entry or a negative diagonal
    /// is rolled back.
    pub fn observe(&mut self, arm: ExactGemmArm, phi: [f64; DIM], elapsed_ns: u128) {
        self.inner.observe_ns(arm.index(), &phi, elapsed_ns);
    }

    #[cfg(test)]
    fn shift_intercept(&mut self, arm: ExactGemmArm, delta: f64) {
        self.inner.shift_intercept_idx(arm.index(), delta);
    }
}

/// Feature vector shared by every arm.
///
/// `[1, ln(limb), ln(sparse), ln(1+bit_width), ln(1+channels), ln(1+ws/l2)]`, where `limb` and
/// `sparse` are the nanoseconds that [`ExactGemmArm::BoundedLimb`] and
/// [`ExactGemmArm::SparsePanel`] are expected to take on one core of a Ryzen 9 9950X. The time of
/// the CRT arms is not among them. Before any observation, they cost as much as the dense engine.
#[must_use]
pub fn context_features(
    m: usize,
    k: usize,
    n: usize,
    active_products: usize,
    bit_width: u32,
    channels: usize,
) -> [f64; DIM] {
    let [rows, inner, columns] = [m, k, n].map(|size| size as f64);
    let active = active_products as f64;
    // The nonzero entries of `A`, if zeros are as frequent as in `B`.
    let share = active / (rows * inner * columns).max(1.0);
    let entries = rows * inner * sqrt_f64(share);
    let expected = Expected::new([m, k, n], active, entries, bit_width <= 126);
    let bytes = 8.0 * (rows * inner + inner * columns + rows * columns);
    [
        1.0,
        ln_f64(expected.common + expected.dense),
        ln_f64(expected.common + expected.packed),
        ln_f64(1.0 + f64::from(bit_width)),
        ln_f64(1.0 + channels as f64),
        ln_f64(1.0 + bytes / cached_l2_bytes_f64()),
    ]
}

/// A context for each arm, in [`ExactGemmArm::ALL`] order.
pub(crate) type ArmFeatures = [[f64; DIM]; N_ARMS];

/// The context that each arm has for a product. `certified` is how many nanoseconds the certified
/// product is expected to take, or infinity where it does not run.
///
/// [`ExactGemmArm::BoundedLimb`] tries that product first, so the arm is expected to take no
/// longer. The others keep `phi`.
#[cfg(any(feature = "std", test))]
pub(crate) fn arm_features(phi: [f64; DIM], certified: f64) -> ArmFeatures {
    let mut phis = [phi; N_ARMS];
    let limb = &mut phis[ExactGemmArm::BoundedLimb.index()][1];
    // Before any observation, the arm then costs `certified` and no less.
    let [offset, ..] = COLD_START[ExactGemmArm::BoundedLimb.index()];
    *limb = limb.min(ln_f64(certified) - offset);
    phis
}

/// Changes the contexts of both CRT arms so that they are expected to take `ns` nanoseconds.
#[cfg(any(feature = "std", test))]
pub(crate) fn expect_of_crt(phis: &mut ArmFeatures, ns: f64) {
    let ns = ln_f64(ns);
    for arm in [
        ExactGemmArm::OutputLatticeCrt,
        ExactGemmArm::OutputLatticeLowByte,
    ] {
        let [offset, ..] = COLD_START[arm.index()];
        phis[arm.index()][1] = ns - offset;
    }
}

#[inline]
fn cached_l2_bytes_f64() -> f64 {
    active_topology().l2_bytes_nonzero() as f64
}

fn active_topology() -> HardwareTopology {
    #[cfg(feature = "std")]
    {
        *HardwareTopology::detect_core()
    }
    #[cfg(not(feature = "std"))]
    {
        HardwareTopology::compile_time_default()
    }
}

fn dot_d<const D: usize>(a: [f64; D], b: [f64; D]) -> f64 {
    let mut acc = 0.0;
    for i in 0..D {
        acc += a[i] * b[i];
    }
    acc
}

fn cholesky_d<const D: usize>(sigma: &[[f64; D]; D]) -> [[f64; D]; D] {
    let mut a = [[0.0; D]; D];
    for (i, row) in a.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            *cell = 0.5 * (sigma[i][j] + sigma[j][i]);
        }
    }
    let mut lower = [[0.0; D]; D];
    for i in 0..D {
        for j in 0..=i {
            let mut sum = a[i][j];
            for (&lik, &ljk) in lower[i][..j].iter().zip(&lower[j][..j]) {
                sum -= lik * ljk;
            }
            if i == j {
                if sum > 0.0 {
                    lower[i][j] = sqrt_f64(sum);
                }
            } else if lower[j][j] > 0.0 {
                lower[i][j] = sum / lower[j][j];
            }
        }
    }
    lower
}

fn standard_normals_d<const D: usize>(seed: u64, arm: u64) -> [f64; D] {
    let mut state = seed ^ arm.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A_C3C3_3C3C;
    if state == 0 {
        state = 0x1234_5678_9ABC_DEF0;
    }
    let mut out = [0.0; D];
    let mut i = 0;
    while i < D {
        let u1 = uniform_open(&mut state);
        let u2 = uniform_open(&mut state);
        let radius = sqrt_f64(-2.0 * ln_f64(u1));
        let (s, c) = crate::special::sincospi_certified(2.0 * u2);
        out[i] = radius * c;
        if i + 1 < D {
            out[i + 1] = radius * s;
        }
        i += 2;
    }
    out
}

/// The natural logarithm of a positive number, with an error below `1e-9`. The contexts and the
/// rewards need no more, and a small product cannot wait for ten correctly rounded ones.
#[inline]
fn ln_f64(x: f64) -> f64 {
    // `x` is `m 2^e`, and `m^2` is between 1/2 and 2.
    const LEAST: i64 = core::f64::consts::FRAC_1_SQRT_2.to_bits() as i64;
    let e = (x.to_bits() as i64 - LEAST) >> 52;
    let m = f64::from_bits((x.to_bits() as i64 - (e << 52)) as u64);
    let s = (m - 1.0) / (m + 1.0);
    let t = s * s;
    let sum = 1.0 + t * (1.0 / 3.0 + t * (0.2 + t * (1.0 / 7.0 + t / 9.0)));
    e as f64 * core::f64::consts::LN_2 + 2.0 * s * sum
}

#[inline(always)]
fn sqrt_f64(x: f64) -> f64 {
    crate::siam::sqrt_f64(x)
}

fn uniform_open(state: &mut u64) -> f64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    if x == 0 {
        x = 0x9E37_79B9_7F4A_7C15;
    }
    *state = x;
    let mant = (x >> 11) | 1;
    (mant as f64) / ((1u64 << 53) as f64)
}

#[cfg(feature = "std")]
fn global_lock() -> &'static std::sync::RwLock<BayesianDispatcher> {
    static CELL: std::sync::OnceLock<std::sync::RwLock<BayesianDispatcher>> =
        std::sync::OnceLock::new();
    CELL.get_or_init(|| {
        std::sync::RwLock::new(BayesianDispatcher::new(DispatchPolicy::BayesianLcb {
            beta: 0.25,
        }))
    })
}

#[cfg(feature = "std")]
static GLOBAL_SELECTS: [std::sync::atomic::AtomicU64; N_ARMS] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

#[cfg(feature = "std")]
fn write_global<T>(body: impl FnOnce(&mut BayesianDispatcher) -> T) -> T {
    let lock = global_lock();
    let mut guard = lock.write().unwrap_or_else(|err| err.into_inner());
    body(&mut guard)
}

/// Global LCB selection. The default policy is `BayesianLcb { beta: 0.25 }`.
#[cfg(feature = "std")]
pub fn global_dispatcher_select(
    phi: [f64; DIM],
    crt_eligible: bool,
    low_byte_eligible: bool,
) -> ExactGemmArm {
    let lock = global_lock();
    let guard = lock.read().unwrap_or_else(|err| err.into_inner());
    let arm = guard.select_read_only(phi, crt_eligible, low_byte_eligible);
    GLOBAL_SELECTS[arm.index()].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    arm
}

/// Arm for one product, where `pick(crt, low_byte)` chooses among the eligible arms.
///
/// The operands decide which of the two CRT variants runs, and `low_byte` answers that once
/// a CRT arm leads. The choice is then repeated with only that variant in the race: an arm
/// that is picked but never timed keeps its cold-start cost and wins every time.
#[cfg(any(feature = "std", test))]
fn pick_runnable(
    pick: impl Fn(bool, bool) -> ExactGemmArm,
    crt_eligible: bool,
    low_byte: impl FnOnce() -> bool,
) -> ExactGemmArm {
    let arm = pick(crt_eligible, crt_eligible);
    if !matches!(
        arm,
        ExactGemmArm::OutputLatticeCrt | ExactGemmArm::OutputLatticeLowByte
    ) {
        return arm;
    }
    let low_byte = low_byte();
    pick(!low_byte, low_byte)
}

/// Global selection for one product with the contexts of [`arm_features`]. `low_byte` tells which
/// CRT variant suits its operands.
#[cfg(feature = "std")]
pub(crate) fn global_dispatcher_select_for(
    phis: ArmFeatures,
    crt_eligible: bool,
    low_byte: impl FnOnce() -> bool,
) -> ExactGemmArm {
    let pick = |crt, low_byte| {
        let guard = global_lock().read().unwrap_or_else(|err| err.into_inner());
        guard.select_among(phis, crt, low_byte)
    };
    let arm = pick_runnable(pick, crt_eligible, low_byte);
    GLOBAL_SELECTS[arm.index()].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    arm
}

/// Counts a product that runs `arm` without a choice. Returns whether the dispatcher shall learn
/// how long it takes, as for the first of them and for some of the others.
#[cfg(feature = "std")]
pub(crate) fn global_dispatcher_count(arm: ExactGemmArm) -> bool {
    const FIRST: u64 = 16;
    let before = GLOBAL_SELECTS[arm.index()].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    before < FIRST || before.is_multiple_of(FIRST)
}

/// Record one timed execution on the global dispatcher.
#[cfg(feature = "std")]
pub fn global_dispatcher_observe(arm: ExactGemmArm, phi: [f64; DIM], elapsed_ns: u128) {
    write_global(|dispatcher| dispatcher.observe(arm, phi, elapsed_ns));
}

/// Snapshot of the global dispatcher.
#[cfg(feature = "std")]
pub fn global_dispatcher_stats() -> DispatcherStats {
    let lock = global_lock();
    let guard = lock.read().unwrap_or_else(|err| err.into_inner());
    let mut stats = guard.stats();
    for (dst, atomic) in stats.selects.iter_mut().zip(&GLOBAL_SELECTS) {
        *dst = dst.saturating_add(atomic.load(std::sync::atomic::Ordering::Relaxed));
    }
    stats
}

/// Restore the cold-start prior and keep the current policy.
#[cfg(feature = "std")]
pub fn global_dispatcher_reset() {
    write_global(|dispatcher| {
        dispatcher.reset();
        for atomic in &GLOBAL_SELECTS {
            atomic.store(0, std::sync::atomic::Ordering::Relaxed);
        }
    });
}

/// Replace the global policy without clearing the posterior.
#[cfg(feature = "std")]
pub fn global_dispatcher_set_policy(policy: DispatchPolicy) {
    write_global(|dispatcher| dispatcher.set_policy(policy));
}

#[cfg(feature = "std")]
pub fn arm_name(arm: ExactGemmArm) -> &'static str {
    arm.name()
}

#[cfg(test)]
mod tests {
    use super::{
        BayesianDispatcher, DispatchPolicy, ExactGemmArm, arm_features, context_features,
        pick_runnable,
    };

    fn cold() -> BayesianDispatcher {
        BayesianDispatcher::new(DispatchPolicy::BayesianLcb { beta: 0.25 })
    }

    #[test]
    fn cold_start_picks_the_calibrated_arm() {
        let mut lcb = cold();
        let mut analytical = BayesianDispatcher::new(DispatchPolicy::AnalyticalOnly);
        let dense = 96usize * 768 * 96;
        let cases = [
            (
                context_features(96, 768, 96, dense, 24, 4),
                ExactGemmArm::BoundedLimb,
            ),
            (
                context_features(96, 768, 96, dense / 4, 24, 4),
                ExactGemmArm::SparsePanel,
            ),
            (
                context_features(96, 96, 96, 20_000, 20, 3),
                ExactGemmArm::SparsePanel,
            ),
            (
                context_features(64, 512, 64, 64 * 512 * 64, 300, 40),
                ExactGemmArm::BoundedLimb,
            ),
            (
                context_features(64, 512, 64, 64 * 512 * 16, 300, 40),
                ExactGemmArm::SparsePanel,
            ),
        ];
        for (phi, want) in cases {
            assert_eq!(lcb.select(phi, true, true), want);
            assert_eq!(analytical.select(phi, true, true), want);
        }
    }

    #[test]
    fn cold_start_agrees_with_the_expected_times() {
        let mut dispatcher = cold();
        let mut picks = [0; 2];
        for [m, k, n] in [[1, 512, 512], [8, 1024, 8], [64, 64, 64], [500, 3, 500]] {
            for share in 0..=20 {
                for width in [60, 126, 127, 900] {
                    let products = m * k * n * share / 20;
                    let phi = context_features(m, k, n, products, width, 12);
                    assert!(phi.iter().all(|x| x.is_finite()));
                    let sparse = phi[2] < phi[1];
                    let want = [ExactGemmArm::BoundedLimb, ExactGemmArm::SparsePanel];
                    assert_eq!(
                        dispatcher.select(phi, true, true),
                        want[usize::from(sparse)]
                    );
                    picks[usize::from(sparse)] += 1;
                }
            }
        }
        assert!(picks.iter().all(|&count| count > 20), "{picks:?}");
        let empty = context_features(0, 0, 0, 0, 0, 0);
        assert!(empty.iter().all(|x| x.is_finite()));
    }

    /// The packed engine is not the first choice where the certified product takes less time.
    #[test]
    fn a_certified_product_counts_for_the_arm_that_tries_it() {
        let dispatcher = cold();
        let phi = context_features(96, 768, 96, 96 * 768 * 96 / 4, 200, 20);
        let pick = |ns: f64| dispatcher.select_among(arm_features(phi, ns), true, true);
        assert_eq!(pick(f64::INFINITY), ExactGemmArm::SparsePanel);
        assert_eq!(pick(1e9), ExactGemmArm::SparsePanel);
        assert_eq!(pick(1e6), ExactGemmArm::BoundedLimb);

        assert_eq!(arm_features(phi, f64::INFINITY), [phi; 4]);
        let phis = arm_features(phi, 1e6);
        assert_eq!(phis[1..], [phi; 3]);
        // On the CPU of the calibration, the arm is expected to take as long as it was told.
        let limb = ExactGemmArm::BoundedLimb.index();
        let mean = super::dot_d(phis[limb], super::COLD_START[limb]);
        assert!((mean - super::ln_f64(1e6)).abs() < 1e-9);
    }

    /// A CRT arm costs what it is told, and without that it is never the first choice.
    #[test]
    fn a_crt_arm_needs_an_expected_time() {
        let dispatcher = cold();
        let dense = 96 * 768 * 96;
        for products in [dense, dense / 4, dense / 100] {
            let phi = context_features(96, 768, 96, products, 200, 20);
            let mut phis = arm_features(phi, f64::INFINITY);
            let engine = dispatcher.select_among(phis, false, false);
            assert_eq!(dispatcher.select_among(phis, true, true), engine);

            let least = super::dot_d(phis[engine.index()], super::COLD_START[engine.index()]);
            for (crt, low_byte) in [(true, false), (false, true)] {
                for factor in [0.9, 1.1] {
                    super::expect_of_crt(&mut phis, factor * crate::elem::exp_certified(least));
                    let arm = dispatcher.select_among(phis, crt, low_byte);
                    let want = match (factor < 1.0, crt) {
                        (true, true) => ExactGemmArm::OutputLatticeCrt,
                        (true, false) => ExactGemmArm::OutputLatticeLowByte,
                        (false, _) => engine,
                    };
                    assert_eq!(arm, want, "{products} products, factor {factor}");
                }
            }
        }
    }

    #[test]
    fn corrupted_prior_recovers_within_twelve_observations() {
        let mut dispatcher = cold();
        let dense = 96usize * 768 * 96;
        let phi = context_features(96, 768, 96, dense / 4, 24, 4);
        let fast = ExactGemmArm::SparsePanel;
        let slow = ExactGemmArm::BoundedLimb;
        assert_eq!(dispatcher.select(phi, true, true), fast);
        // The slow arm is told it is e^3 faster than the calibrated prior.
        dispatcher.shift_intercept(slow, -3.0);
        assert_eq!(dispatcher.select(phi, true, true), slow);
        let mut saw_fast = false;
        for _ in 0..12 {
            let arm = dispatcher.select(phi, true, true);
            let ns = if arm == fast { 1_200_000 } else { 3_100_000 };
            dispatcher.observe(arm, phi, ns);
            if arm == fast {
                saw_fast = true;
                break;
            }
        }
        assert!(
            saw_fast,
            "faster arm was not selected within 12 observations"
        );
        assert_eq!(dispatcher.select(phi, true, true), fast);
    }

    #[test]
    fn a_slow_crt_variant_loses_to_the_limbs() {
        // Dense 4 x 4 x 4 tile on the Ryzen 9 9950X: 0.4 us with limbs, 26.6 us with CRT.
        let phi = context_features(4, 4, 4, 64, 80, 11);
        for low_byte in [false, true] {
            let mut dispatcher = cold();
            // Both CRT variants are told they are e^6 faster than the calibrated prior.
            dispatcher.shift_intercept(ExactGemmArm::OutputLatticeCrt, -6.0);
            dispatcher.shift_intercept(ExactGemmArm::OutputLatticeLowByte, -6.0);
            let mut crt = 0;
            for _ in 0..100 {
                let pick = |crt, low| dispatcher.select_read_only(phi, crt, low);
                let arm = pick_runnable(pick, true, || low_byte);
                let ns = match arm {
                    ExactGemmArm::BoundedLimb => 400,
                    ExactGemmArm::SparsePanel => 531,
                    ExactGemmArm::OutputLatticeCrt | ExactGemmArm::OutputLatticeLowByte => {
                        assert_eq!(arm == ExactGemmArm::OutputLatticeLowByte, low_byte);
                        crt += 1;
                        26_570
                    }
                };
                dispatcher.observe(arm, phi, ns);
            }
            assert!(
                (1..=20).contains(&crt),
                "{crt} of 100 products took the slow arm"
            );
        }
    }

    #[test]
    fn a_logarithm_is_close_enough() {
        let mut x = 1e-300;
        while x < 1e300 {
            let error = super::ln_f64(x) - crate::elem::ln_certified(x);
            assert!(error.abs() < 1e-9, "{error:e} at {x:e}");
            x *= 1.037;
        }
        assert_eq!(super::ln_f64(1.0), 0.0);
        // Infinity stands for a time that no arm has.
        assert!(super::ln_f64(f64::INFINITY) >= super::ln_f64(f64::MAX));
    }

    #[test]
    fn thompson_draw_is_deterministic() {
        let mut dispatcher = BayesianDispatcher::new(DispatchPolicy::Thompson { seed: 0x5A17 });
        let phi = context_features(32, 64, 32, 32 * 64 * 32, 40, 6);
        let first = dispatcher.select(phi, true, false);
        let second = dispatcher.select(phi, true, false);
        assert_eq!(first, second);
    }

    #[test]
    fn contextual_bandit_8x16_masking_convergence_and_policies() {
        use super::ContextualBandit;

        let mut priors = [[0.0_f64; 8]; 16];
        for (arm, row) in priors.iter_mut().enumerate() {
            row[0] = 10.0 + (arm as f64) * 0.25;
            row[1] = 1.0;
        }
        let mut bandit = ContextualBandit::<8, 16>::from_priors(
            priors,
            1.0,
            0.09,
            1.0,
            DispatchPolicy::BayesianLcb { beta: 0.25 },
        );

        let x = [1.0, 2.0, 0.5, 0.25, 0.1, 0.0, 0.0, 0.0];

        // Empty mask and bits >= K return None.
        assert_eq!(bandit.select_masked(&x, 0), None);
        assert_eq!(bandit.select_masked(&x, 1u64 << 16), None);
        assert_eq!(bandit.select_masked(&x, u64::MAX << 16), None);

        // Single-bit mask selects that exact arm.
        assert_eq!(bandit.select_masked(&x, 1u64 << 11), Some(11));
        assert_eq!(bandit.selects()[11], 1);

        // Cold-start argmin over all 16 arms is arm 0.
        let all_16 = (1u64 << 16) - 1;
        assert_eq!(bandit.select_masked(&x, all_16), Some(0));

        // Dominance guard: arm 15 has prior mean 13.75 + 2.0 = 15.75 vs arm 0's 12.0 (delta 3.75 > 1.0),
        // so even with large beta under BayesianLcb it is excluded when arm 0 is eligible.
        bandit.set_policy(DispatchPolicy::BayesianLcb { beta: 50.0 });
        assert_eq!(
            bandit.select_masked_read_only(&x, (1u64 << 0) | (1u64 << 15)),
            Some(0)
        );

        // Sherman-Morrison convergence: arm 5 is actually much faster (ln_ns = 6.0) than arm 0 (ln_ns = 14.0).
        bandit.set_policy(DispatchPolicy::AnalyticalOnly);
        for _ in 0..20 {
            bandit.observe_log_ns(0, &x, 14.0);
            bandit.observe_log_ns(5, &x, 6.0);
        }
        assert_eq!(bandit.counts()[0], 20);
        assert_eq!(bandit.counts()[5], 20);
        let (m0, s0) = bandit.predict_log_ns(0, &x);
        let (m5, s5) = bandit.predict_log_ns(5, &x);
        assert!((m0 - 14.0).abs() < 0.05, "m0={m0}");
        assert!((m5 - 6.0).abs() < 0.05, "m5={m5}");
        assert!(s0 < 0.1 && s5 < 0.1, "s0={s0}, s5={s5}");
        assert_eq!(bandit.select_masked(&x, (1u64 << 0) | (1u64 << 5)), Some(5));

        // Out-of-range and non-finite inputs are handled safely.
        assert_eq!(
            bandit.predict_log_ns(16, &x),
            (f64::INFINITY, f64::INFINITY)
        );
        assert_eq!(bandit.arm_mean(16), None);
        assert_eq!(bandit.arm_cov(16), None);
        bandit.observe_log_ns(16, &x, 5.0);
        bandit.observe_log_ns(5, &x, f64::NAN);
        bandit.observe_ns(5, &x, 0);
        assert_eq!(bandit.counts()[5], 20);

        // observe_ns records total_ns.
        bandit.observe_ns(5, &x, 1000);
        assert_eq!(bandit.counts()[5], 21);
        assert_eq!(bandit.total_ns()[5], 1000);

        // Thompson draw is deterministic for a fixed seed.
        bandit.set_policy(DispatchPolicy::Thompson { seed: 0xC0FFEE });
        let t1 = bandit.select_masked_read_only(&x, all_16);
        let t2 = bandit.select_masked_read_only(&x, all_16);
        assert_eq!(t1, t2);
        assert!(t1.is_some());

        // Reset restores cold start while preserving policy.
        bandit.reset_to_priors(priors, 1.0);
        assert_eq!(bandit.counts()[5], 0);
        assert_eq!(bandit.policy(), DispatchPolicy::Thompson { seed: 0xC0FFEE });
    }
}
