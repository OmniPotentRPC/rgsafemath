// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! The floating-point environment of a thread.
//!
//! In the default environment every operation rounds to the nearest number, subnormal numbers
//! count, and no exception stops the program. Rust code expects that. A program in another
//! language can change it for its threads: interval arithmetic rounds up or down, fast-math
//! libraries take subnormal numbers for zeros, and Fortran programs often stop at an overflow.
//!
//! The exact functions give the same bits in every environment. They compute in [`in_default`].

use core::hint::black_box;

/// Runs `work` in the default environment, and returns to the one of the thread.
#[inline(always)]
pub(crate) fn in_default<R>(work: impl FnOnce() -> R) -> R {
    Environment(register::DEFAULT).run(work)
}

/// Runs `work` in the default floating-point environment and restores the caller's afterwards,
/// also when `work` panics or changes the environment itself.
///
/// In the default environment operations round to nearest, subnormal numbers count and no
/// exception traps. This acts on x86 and AArch64.
pub fn with_default_fp_env<R>(work: impl FnOnce() -> R) -> R {
    if cfg!(miri) {
        return work();
    }
    let control = register::get();
    between(
        register::DEFAULT | (control & register::OCCURRED),
        control,
        work,
    )
}

/// Whether this thread runs in the default floating-point environment.
#[must_use]
pub fn fp_env_is_default() -> bool {
    Environment::current().0 == register::DEFAULT
}

/// The environment of a thread, for the threads of the pool that share its loop.
#[derive(Clone, Copy)]
pub(crate) struct Environment(u64);

impl Environment {
    /// The environment of this thread.
    #[cfg_attr(not(feature = "par"), allow(dead_code))]
    pub(crate) fn current() -> Self {
        // Miri has only the default one, and no such register.
        if cfg!(miri) {
            return Self(register::DEFAULT);
        }
        Self(register::get() & !register::OCCURRED)
    }

    /// Runs `work` in this environment, and returns to the one of the thread.
    #[inline(always)]
    pub(crate) fn run<R>(self, work: impl FnOnce() -> R) -> R {
        if cfg!(miri) {
            return work();
        }
        let control = register::get();
        if control & !register::OCCURRED == self.0 {
            work()
        } else {
            between(self.0, control, work)
        }
    }
}

/// Runs `work` in the environment `during`, and leaves the thread with the environment `after`.
#[cold]
#[inline(never)]
fn between<F: FnOnce() -> R, R>(during: u64, after: u64, work: F) -> R {
    /// Changes the environment also after a panic.
    struct After(u64);
    impl Drop for After {
        fn drop(&mut self) {
            register::set(self.0);
        }
    }

    fn call<F: FnOnce() -> R, R>(work: F) -> R {
        work()
    }

    // For the compiler, an operation has nothing to do with the register, so it could change
    // their order. It cannot do that with a call of a function that it does not know.
    let run: fn(F) -> R = black_box(call::<F, R>);
    let after = After(after);
    register::set(during);
    let result = run(work);
    drop(after);
    result
}

/// The register MXCSR.
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "x86", target_feature = "sse")
))]
mod register {
    use core::arch::asm;

    /// No exception stops the program, and all other control bits are zero.
    pub(super) const DEFAULT: u64 = 0x1f80;
    /// Exceptions that have occurred. They do not change what an operation does, and the thread
    /// can ask for them later.
    pub(super) const OCCURRED: u64 = 0x3f;

    #[inline(always)]
    pub(super) fn get() -> u64 {
        let mut control = 0_u32;
        // Safety: the instruction writes four bytes to the address.
        unsafe {
            asm!(
                "stmxcsr [{}]",
                in(reg) &raw mut control,
                options(nostack, preserves_flags)
            );
        }
        u64::from(control)
    }

    pub(super) fn set(control: u64) {
        let control = control as u32;
        // Safety: the instruction reads four bytes from the address. All bits come from `get`,
        // or they exist on every CPU.
        unsafe { asm!("ldmxcsr [{}]", in(reg) &raw const control, options(nostack)) }
    }
}

/// The register FPCR. The exceptions that have occurred are in another one.
#[cfg(target_arch = "aarch64")]
mod register {
    use core::arch::asm;

    pub(super) const DEFAULT: u64 = 0;
    pub(super) const OCCURRED: u64 = 0;

    #[inline(always)]
    pub(super) fn get() -> u64 {
        let control;
        // Safety: the instruction only reads the register.
        unsafe {
            asm!(
                "mrs {}, fpcr",
                out(reg) control,
                options(nomem, nostack, preserves_flags)
            );
        }
        control
    }

    pub(super) fn set(control: u64) {
        // Safety: all bits come from `get`, or they exist on every CPU.
        unsafe {
            asm!(
                "msr fpcr, {}",
                in(reg) control,
                options(nostack, preserves_flags)
            );
        }
    }
}

/// WebAssembly has only the default environment. On other CPUs that of the thread stays.
#[cfg(not(any(
    target_arch = "x86_64",
    all(target_arch = "x86", target_feature = "sse"),
    target_arch = "aarch64"
)))]
mod register {
    pub(super) const DEFAULT: u64 = 0;
    pub(super) const OCCURRED: u64 = 0;

    #[inline(always)]
    pub(super) fn get() -> u64 {
        DEFAULT
    }

    pub(super) fn set(_: u64) {}
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::binary128::{self, Acc, Arith, Binary128, Binary128Opts};
    use crate::centered_crt::*;
    use crate::cert::{exact_dot_f64, exact_sum_f64};
    use crate::eig_cert::*;
    use crate::exact::{ExactResidualEngine, gemm_exact_residual_engine};
    use crate::frameops::*;
    use crate::goal_cert::{goal_cert_pcg_refine, goal_cert_pcg_refine_colmajor};
    use crate::half::{repro_sum_bf16, repro_sum_f16};
    use crate::lanes::packed::testing::Bits;
    use crate::repro::{ReproAcc, repro_dot, repro_dot_rows, repro_sum};
    use crate::siam::{exact_sum_sign, fast_acc_sum};
    use alloc::{vec, vec::Vec};

    /// Environments that differ from the default one.
    const OTHERS: &[(&str, u64)] = if cfg!(any(
        target_arch = "x86_64",
        all(target_arch = "x86", target_feature = "sse")
    )) {
        &[
            ("subnormal numbers are zeros", 0x9fc0),
            ("down", 0x3f80),
            ("up", 0x5f80),
            ("towards zero", 0x7f80),
            ("every exception stops the program", 0),
        ]
    } else if cfg!(target_arch = "aarch64") {
        &[
            // Those of 16 bits have a setting of their own.
            ("subnormal numbers are zeros", 1 << 24 | 1 << 19),
            ("up", 1 << 22),
            ("down", 2 << 22),
            ("towards zero", 3 << 22),
            ("all NaNs are the same", 1 << 25),
        ]
    } else {
        &[]
    };

    /// The result of `work` in each environment that a caller can have. `work` calls functions of
    /// this crate, and they have to leave the environment as it is. The exceptions show that they
    /// compute in the default one: on x86-64, all that occur outside of [`in_default`] stay in the
    /// register.
    fn in_every_environment<R>(work: impl Fn() -> R) -> Vec<(&'static str, R)> {
        let run = |&(name, control): &(&'static str, u64)| {
            let (result, after) = between(control, register::DEFAULT, || (work(), register::get()));
            assert_eq!(after, control, "{name}");
            assert_eq!(register::get(), register::DEFAULT, "{name}");
            (name, result)
        };
        OTHERS.iter().map(run).collect()
    }

    /// The result of `work` in each environment that stops at no exception. `work` can raise some.
    #[cfg(feature = "par")]
    pub(crate) fn in_every_rounding<R>(work: impl Fn() -> R) -> Vec<(&'static str, R)> {
        let run = |&(name, control): &(&'static str, u64)| {
            let settings = || register::get() & !register::OCCURRED;
            let (result, after) = between(control, register::DEFAULT, || (work(), settings()));
            assert_eq!(after, control, "{name}");
            (name, result)
        };
        let others = OTHERS.iter().filter(|(_, control)| *control != 0);
        others.map(run).collect()
    }

    #[test]
    fn the_public_guard_enters_and_leaves_the_default_environment() {
        assert!(fp_env_is_default());
        for &(name, control) in OTHERS {
            let (outside, inside) = between(control, register::DEFAULT, || {
                (fp_env_is_default(), with_default_fp_env(fp_env_is_default))
            });
            assert!(!outside && inside, "{name}");
            with_default_fp_env(|| register::set(control));
            assert!(fp_env_is_default(), "{name}");
        }
    }

    #[test]
    fn work_runs_in_the_default_environment() {
        for (name, control) in in_every_environment(|| in_default(register::get)) {
            assert_eq!(control, register::DEFAULT, "{name}");
        }
    }

    #[test]
    fn exceptions_that_have_occurred_stay_known() {
        for &(name, control) in OTHERS {
            let control = control | register::OCCURRED;
            let after = between(control, register::DEFAULT, || {
                in_default(|| assert_eq!(register::get(), register::DEFAULT, "{name}"));
                register::get()
            });
            assert_eq!(after, control, "{name}");
        }
    }

    #[cfg(feature = "std")]
    #[test]
    fn a_panic_does_not_change_the_environment() {
        let stopped = || {
            let work = || in_default(|| -> u64 { panic!("no result") });
            std::panic::catch_unwind(work).is_err()
        };
        for (name, stopped) in in_every_environment(stopped) {
            assert!(stopped, "{name}");
        }
    }

    #[test]
    fn short_sums_do_not_depend_on_the_environment() {
        let mut bits = Bits(9);
        for n in (1..=70).chain([200, 2049]) {
            for kind in 0..40 {
                let spread = [1, 30, 45, 1000][kind % 4];
                let [mut x, mut y] = [(); 2].map(|()| {
                    let numbers = (0..n).map(|_| bits.number(spread));
                    numbers.collect::<Vec<f64>>()
                });
                if kind % 3 == 1 && n > 2 {
                    // The first two take each other back. The last bits of the others count then.
                    let scale = f64::from_bits((1023 - 36 - kind as u64 / 2) << 52);
                    x[2..].iter_mut().for_each(|x| *x *= scale);
                    (x[1], y[1]) = (-x[0], y[0]);
                }
                if kind % 3 == 2 {
                    // Next to larger numbers, some are subnormal.
                    let scale = f64::from_bits((60 + kind as u64) << 52);
                    x.iter_mut().for_each(|x| *x *= scale);
                    x[n / 2] = f64::from_bits(bits.next() >> 12);
                    y[n / 2] = f64::from_bits(1100 << 52);
                }
                let exact = || [exact_sum_f64(&x), exact_dot_f64(&x, &y)].map(f64::to_bits);
                let results = || {
                    (
                        [repro_sum(&x), repro_dot(&x, &y)].map(f64::to_bits),
                        exact(),
                    )
                };
                let want = (exact(), exact());
                assert_eq!(results(), want, "{n}, kind {kind}");
                for (name, got) in in_every_environment(results) {
                    assert_eq!(got, want, "{name}, {n}, kind {kind}");
                }
            }
        }
    }

    /// `A`, `B` and `C` for a product with these sizes.
    fn operands(bits: &mut Bits, [m, k, n]: [usize; 3], kind: usize) -> [Vec<f64>; 3] {
        let two = |exponent: i32| f64::from_bits(((1023 + exponent) as u64) << 52);
        let mut entry = |of_b: bool, t: usize| match kind {
            0 => bits.number(3),
            // Half of the sums lie half way between two numbers.
            1 => [0.0, 1.0, -1.0, 2.0, 3.0, -5.0, two(53), -two(54)][bits.next() as usize % 8],
            // All products are of similar size, and every second one has a subnormal factor.
            _ if of_b => bits.number(3) * if t % 2 == 1 { two(400) } else { 1.0 },
            _ if t % 2 == 1 => f64::from_bits(bits.next() & (1 << 63 | ((1 << 52) - 1))),
            _ => bits.number(3) * two(-625),
        };
        let a: Vec<f64> = (0..m * k).map(|i| entry(false, i % k)).collect();
        let b: Vec<f64> = (0..k * n).map(|i| entry(true, i / n)).collect();
        // Most of a residual cancels.
        let c = exact_gemm_dispatch(&a, &b, m, k, n, ExactGemmSelect::BoundedLimb).unwrap();
        [a, b, c]
    }

    /// The bits of what the exact functions return.
    fn results([a, b, c]: &[Vec<f64>; 3], [m, k, n]: [usize; 3]) -> Vec<(&'static str, Vec<u64>)> {
        let mut all = Vec::new();
        let mut add = |name, numbers: &[f64]| {
            all.push((
                name,
                numbers.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            ));
        };
        for (name, backend) in [
            ("automatic product", ExactGemmSelect::Auto),
            ("limbs", ExactGemmSelect::BoundedLimb),
            ("sparse panel", ExactGemmSelect::SparsePanel),
            ("residues", ExactGemmSelect::OutputLatticeCrt),
            ("low bytes", ExactGemmSelect::OutputLatticeLowByte),
        ] {
            add(name, &exact_gemm_dispatch(a, b, m, k, n, backend).unwrap());
        }
        add(
            "lattice",
            &output_lattice_crt_gemm(a, b, m, k, n, true).unwrap().0,
        );
        let (product, plan) = output_lattice_exact_gemm(a, b, m, k, n).unwrap();
        add("planned product", &product);
        let balanced = OutputLatticeScaling::RowColBalanced;
        let balanced = plan_output_lattice_with(a, b, m, k, n, balanced).unwrap();
        for plan in [plan, balanced] {
            add("unit", &[f64::from(plan.lattice_exp)]);
            add("width", &[f64::from(plan.bit_width)]);
        }
        if let Ok(part) = output_lattice_split_k_partial(a, b, m, k, n, &plan, false) {
            add("merged", &merge_output_lattice_partials(&[part]).unwrap());
        }
        let parts = output_lattice_pack_residues(a, b, m, k, n, true).unwrap();
        if parts.covered {
            let (moduli, unit) = (&parts.moduli, parts.plan.lattice_exp);
            let packed = output_lattice_finalize_from_residues(moduli, &parts.packed, m, n, unit);
            add("packed", &packed.unwrap());
        }
        for (name, engine) in [
            ("residual", ExactResidualEngine::Auto),
            ("dense residual", ExactResidualEngine::DeferredDense),
            ("sparse residual", ExactResidualEngine::SparseOuter),
        ] {
            let mut residual = vec![0.0; m * n];
            gemm_exact_residual_engine(a, b, c, m, k, n, &mut residual, engine).unwrap();
            add(name, &residual);
        }

        // The first numbers of the operands, in symmetric matrices.
        let size = m.min(n);
        let symmetric = |entries: &[f64]| -> Vec<f64> {
            let entry = |i: usize| {
                let (row, column) = (i / size, i % size);
                entries[row.min(column) * size + row.max(column)]
            };
            (0..size * size).map(entry).collect()
        };
        let (left, right) = (symmetric(c), symmetric(&product));
        let (column, value) = (&b[..size], &a[..1]);
        for residual_of_pair in [sym_gev_exact_residual, sym_gev_exact_residual_colmajor] {
            let mut residual = vec![0.0; size];
            residual_of_pair(&left, &right, column, value, size, 1, &mut residual).unwrap();
            add("residual of a pair", &residual);
        }
        if let Ok((quotient, x, y)) = sym_gev_exact_rayleigh(&left, &right, column, size) {
            add("Rayleigh quotient", &[quotient, x, y]);
        }

        let len = a.len().min(b.len());
        let (a, b) = (&a[..len], &b[..len]);
        let halves: Vec<u16> = a.iter().map(|x| x.to_bits() as u16 & 0x80ff).collect();
        add(
            "sum",
            &[
                repro_sum(a),
                frame_exact_sum(b),
                frame_exact_mean(a),
                exact_sum_f64(a),
                fast_acc_sum(a),
                repro_sum_f16(&halves),
                repro_sum_bf16(&halves),
            ],
        );
        let signs = a.iter().map(|&x| f64::from(exact_sum_sign(&[x])));
        add("signs", &signs.collect::<Vec<_>>());
        let (mut each, mut slice) = (ReproAcc::new(), ReproAcc::new());
        a.iter().for_each(|&x| each.add(x));
        slice.add_slice(a);
        slice.merge(&each);
        add("accumulators", &[each.finalize(), slice.finalize()]);
        let (mut one_by_one, mut at_once) = (ReproAcc::new(), ReproAcc::new());
        a.iter()
            .zip(b)
            .for_each(|(&x, &y)| one_by_one.add_prod(x, y));
        at_once.add_dot_slice(a, b);
        add(
            "dot product",
            &[
                repro_dot(a, b),
                exact_dot_f64(a, b),
                one_by_one.finalize(),
                at_once.finalize(),
            ],
        );
        let ((v, _), (w, _)) = (a.as_chunks::<3>(), b.as_chunks::<3>());
        let masses = &a[..v.len()];
        add("centroid", &frame_exact_centroid(w, masses));
        add(
            "covariance",
            frame_exact_covariance(v, w, masses).as_flattened(),
        );
        add("energy", &[frame_exact_kinetic(masses, v)]);
        add("distance", &[frame_exact_sqdist(v, w)]);
        all
    }

    #[test]
    fn exact_functions_do_not_depend_on_the_environment() {
        let mut bits = Bits(5);
        for sizes in [[1, 1, 1], [2, 5, 3], [9, 20, 17], [40, 33, 24]] {
            for kind in 0..3 {
                for _ in 0..4 {
                    let operands = operands(&mut bits, sizes, kind);
                    let want = results(&operands, sizes);
                    for (name, got) in in_every_environment(|| results(&operands, sizes)) {
                        for (got, want) in got.iter().zip(&want) {
                            assert_eq!(got, want, "{name}, {sizes:?}, kind {kind}");
                        }
                    }
                }
            }
        }
    }

    /// The bits of what refinements and certificates return for these matrices with `n` rows.
    fn certificates([a, b, k]: &[Vec<f64>; 3], n: usize) -> Vec<u64> {
        let mut all = Vec::new();
        let mut add = |numbers: &[f64]| all.extend(numbers.iter().map(|x| x.to_bits()));

        let mut x = vec![0.0; 2 * n];
        let (steps, error) =
            spd_solve_refine_colmajor(b, &a[..2 * n], &mut x, n, 2, 2, 0.0).unwrap();
        add(&x);
        add(&[steps as f64, error]);

        let mut unit = vec![0.0; n * n];
        unit.iter_mut().step_by(n + 1).for_each(|x| *x = 1.0);
        let mut add_pairs = |x: &[f64], values: &[f64], report: &GevRefineReport| {
            add(x);
            add(values);
            add(&report.weyl_eig_bounds);
            add(&report.kato_temple_bounds);
            add(&[report.max_rel_residual, report.max_b_orth_err]);
        };
        let (mut x, mut values) = (unit[..3 * n].to_vec(), [0.0; 3]);
        let report = sym_gev_subset_refine_colmajor(a, b, &mut x, &mut values, n, 3, 2, 0.0);
        add_pairs(&x, &values, &report.unwrap());
        let (mut x, mut values) = (unit.clone(), vec![0.0; n]);
        let report = ogita_aishima_sygev_refine_colmajor(a, b, &mut x, &mut values, n, 2, 0.0);
        add_pairs(&x, &values, &report.unwrap());

        let (floor, rhs) = (vec![0.25; n], &a[..3 * n]);
        for refine in [goal_cert_pcg_refine, goal_cert_pcg_refine_colmajor] {
            let refined = refine(k, &floor, &unit, rhs, &[9.0, 7.0], 0.0, 0.0, 3, n, 3);
            let bounds = refined.unwrap().bounds;
            add(&bounds.mean_center);
            add(&bounds.mean_half_width);
            add(&bounds.var_lo);
            add(&bounds.var_hi);
            add(&bounds.residual);
        }
        all
    }

    #[test]
    fn certificates_do_not_depend_on_the_environment() {
        let mut bits = Bits(8);
        for n in [3, 7, 10] {
            // The numbers for the last unknown are so small that some are subnormal.
            let size = |i: usize| f64::from_bits((1023 - (520 * i / (n - 1)) as u64) << 52);
            let mut symmetric = |scaled: bool| {
                let mut mat = vec![0.0; n * n];
                for i in 0..n {
                    for j in 0..=i {
                        let entry = if i == j { 5.0 } else { bits.number(2) / 16.0 };
                        let scale = if scaled { size(i) * size(j) } else { 1.0 };
                        mat[i * n + j] = entry * scale;
                        mat[j * n + i] = entry * scale;
                    }
                }
                mat
            };
            let matrices = [symmetric(true), symmetric(true), symmetric(false)];
            let want = certificates(&matrices, n);
            for (name, got) in in_every_environment(|| certificates(&matrices, n)) {
                assert_eq!(got, want, "{name}, {n} rows");
            }
        }
    }

    #[test]
    fn exact_sums_of_special_numbers_do_not_depend_on_the_environment() {
        let (least, inf) = (f64::from_bits(1), f64::INFINITY);
        let special = [0.0, -0.0, 1.0, least, f64::MAX, inf, -inf, f64::NAN];
        let results = || {
            let mut all = Vec::new();
            let mut add = |x: &[f64], y: &[f64]| {
                let mut row = [1.0];
                repro_dot_rows(x, y, x.len(), &mut row);
                all.extend([exact_sum_f64(x), exact_dot_f64(x, y), row[0]].map(f64::to_bits));
            };
            add(&[], &[]);
            for a in special {
                for b in special {
                    add(&[a], &[b]);
                    add(&[a, b], &[b, a]);
                    add(&[a, 1.0, -a], &[b, least, b]);
                }
            }
            all
        };
        let want = results();
        for (name, got) in in_every_environment(results) {
            assert_eq!(got, want, "{name}");
        }
    }

    #[test]
    fn rows_and_residues_do_not_depend_on_the_environment() {
        let mut bits = Bits(10);
        for (rows, width) in [(1, 1), (3, 2), (5, 7), (4, 70), (2, 600)] {
            let [x, y] = [(); 2]
                .map(|()| -> Vec<f64> { (0..rows * width).map(|_| bits.number(45)).collect() });
            let results = || {
                let mut out = vec![0.0; rows];
                repro_dot_rows(&x, &y, width, &mut out);
                out.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            };
            let rows = x.chunks(width).zip(y.chunks(width));
            let want: Vec<u64> = rows.map(|(x, y)| exact_dot_f64(x, y).to_bits()).collect();
            assert_eq!(results(), want, "{width}");
            for (name, got) in in_every_environment(results) {
                assert_eq!(got, want, "{name}, {width}");
            }
        }
        // One product at a time, the vectors, the tiles, and a loop for several threads.
        for [m, k, n] in [[2, 3, 4], [9, 20, 5], [16, 40, 33], [130, 128, 130]] {
            let [a, b] = [m * k, k * n]
                .map(|len| -> Vec<u8> { (0..len).map(|_| bits.next() as u8).collect() });
            for modulus in [251, 256, 65_521] {
                let want = residue_gemm_mod_u8(&a, &b, m, k, n, modulus, true);
                let product = || residue_gemm_mod_u8(&a, &b, m, k, n, modulus, false);
                assert_eq!(product(), want, "{m} {k} {n}, {modulus}");
                for (name, got) in in_every_environment(product) {
                    assert_eq!(got, want, "{name}, {m} {k} {n}, {modulus}");
                }
            }
        }
    }

    #[test]
    fn long_sums_of_halves_do_not_depend_on_the_environment() {
        let mut bits = Bits(11);
        for len in [0, 1, 63, 64, 65, 511, 512, 513, 5000] {
            // All bit patterns, and finite ones.
            for mask in [0xffff, 0x83ff, 0xbfff] {
                let halves: Vec<u16> = (0..len).map(|_| bits.next() as u16 & mask).collect();
                let sums = || [repro_sum_f16(&halves), repro_sum_bf16(&halves)].map(f64::to_bits);
                let want = sums();
                for (name, got) in in_every_environment(sums) {
                    assert_eq!(got, want, "{name}, {len}, {mask:x}");
                }
            }
        }
    }

    #[test]
    fn products_of_integers_do_not_depend_on_the_environment() {
        let mut bits = Bits(8);
        let [m, k, n] = [9, 20, 17];
        for width in [12, 30, 52, 60] {
            let mut integers = |len: usize| -> Vec<i64> {
                (0..len)
                    .map(|_| bits.next() as i64 >> (64 - width))
                    .collect()
            };
            let [a, b] = [integers(m * k), integers(k * n)];
            let products = || {
                [
                    CenterMode::Zero,
                    CenterMode::Fp32,
                    CenterMode::Fp64,
                    CenterMode::Mean,
                    CenterMode::MeanFp32,
                    CenterMode::MeanFp64,
                ]
                .map(|mode| {
                    let part = centered_crt_split_k_partial(&a, &b, m, k, n, mode).unwrap();
                    let product = centered_crt_gemm_i64(&a, &b, m, k, n, mode).unwrap();
                    assert_eq!(
                        merge_split_k_partials(&[part]).unwrap().value,
                        product.value
                    );
                    product
                })
            };
            let want = products();
            for (name, got) in in_every_environment(products) {
                assert_eq!(got, want, "{name}, {width} bits");
            }
        }
    }

    /// The bits of what the functions for binary128 return, on up to four threads.
    fn binary128_results() -> Vec<(u64, u64)> {
        let mut bits = Bits(7);
        let mut numbers = || -> Vec<Binary128> {
            let mut number = || {
                let [low, high] = [bits.next(), bits.next()];
                let exponent = 16383 - 8 + high % 16;
                Binary128::from_bits(low, exponent << 48 | high >> 16)
            };
            (0..200).map(|_| number()).collect()
        };
        let [mut a, b, c] = [numbers(), numbers(), numbers()];
        // The root of a square or of one of its neighbours is close to a number or half way
        // between two numbers.
        for (i, x) in b.iter().enumerate() {
            let (low, high) = x.mul(*x).to_bits();
            a.push(Binary128::from_bits(low.wrapping_add(i as u64 % 3), high));
        }
        let len = b.len();
        let mut all: Vec<Binary128> = a.iter().map(|x| x.sqrt()).collect();
        // Subnormal and other small numbers.
        all.extend((0..100).map(|i| Binary128::from_f32(f32::from_bits(i * 86_000))));
        all.extend((0..100).map(|i| Binary128::from_f64(f64::from_bits(i << 46))));
        all.extend((0..100).map(|i| Binary128::from_f16(i * 21)));
        all.extend((0..100).map(|i| Binary128::from_bf16(i * 3)));
        let texts = b.iter().take(9).map(|x| x.to_decimal());
        all.extend(texts.map(|text| Binary128::parse(&text).unwrap()));
        let mut out = vec![Binary128::ZERO; a.len()];
        for arith in [Arith::Correct, Arith::Approximate, Arith::TowardZero] {
            let opts = Binary128Opts {
                arith: arith as u32,
                threads: 4,
                share: 16,
                ..Default::default()
            };
            binary128::sqrt_slice(&a, &mut out, opts).unwrap();
            all.extend_from_slice(&out);
            let out = &mut out[..len];
            for slice in [
                binary128::add_slice,
                binary128::sub_slice,
                binary128::mul_slice,
                binary128::div_slice,
            ] {
                slice(&b, &c, out, opts).unwrap();
                all.extend_from_slice(out);
            }
            binary128::fma_slice(&a[..len], &b, &c, out, opts).unwrap();
            all.extend_from_slice(out);
            for accumulate in [Acc::Plain, Acc::Compensated, Acc::Reproducible] {
                let opts = Binary128Opts {
                    accumulate: accumulate as u32,
                    ..opts
                };
                all.push(binary128::sum(&a, opts));
                all.push(binary128::dot(&b, &c, opts));
                all.push(binary128::norm2(&b, opts));
                let (product, column) = out[..110].split_at_mut(100);
                binary128::gemm(&b, &c, product, 10, 10, 20, opts).unwrap();
                binary128::gemv(&b, 10, 20, &c, column, opts).unwrap();
                all.extend_from_slice(&out[..110]);
            }
        }
        all.iter().map(|x| x.to_bits()).collect()
    }

    #[test]
    fn binary128_functions_do_not_depend_on_the_environment() {
        let want = binary128_results();
        for (name, got) in in_every_environment(binary128_results) {
            let first = got.iter().zip(&want).position(|(got, want)| got != want);
            assert_eq!(first, None, "{name}");
        }
    }

    /// The threads of a pool have the environment of the thread that has started it.
    #[cfg(all(feature = "par", not(target_arch = "wasm32")))]
    #[test]
    fn exact_functions_do_not_depend_on_the_environment_of_the_pool() {
        let mut bits = Bits(6);
        let sizes = [40, 33, 24];
        for &(name, control) in OTHERS {
            let start = move |_| register::set(control);
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(4)
                .start_handler(start);
            let pool = pool.build().unwrap();
            let want = binary128_results();
            for _ in 0..8 {
                let got = pool.install(|| in_default(binary128_results));
                assert!(got == want, "{name}, binary128");
            }
            for kind in 0..3 {
                let operands = operands(&mut bits, sizes, kind);
                let want = results(&operands, sizes);
                for _ in 0..8 {
                    let got = pool.install(|| in_default(|| results(&operands, sizes)));
                    assert_eq!(got, want, "{name}, kind {kind}");
                }
            }
        }
    }
}
