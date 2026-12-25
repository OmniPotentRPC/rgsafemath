//! Checks functions of rgsafemath-core in many floating-point environments.
//!
//!     envcheck exact SEED ROUNDS     every exact function against the default environment
//!     envcheck traps SEED ROUNDS     instructions outside the guard that raise an exception
//!     envcheck scalars SEED ROUNDS   the functions that need the default environment
//!     envcheck bounds SEED ROUNDS    enclosures and proofs against exact numbers
//!     envcheck pool NAME             parallel functions after the pool started in that environment
//!     envcheck time                  what a guard costs
//!     envcheck short                 the time of short calls
#![allow(clippy::all)]
use rgsafemath_core::binary128;
use rgsafemath_core::exact::{ExactResidualEngine, gemm_exact_residual_engine};
use rgsafemath_core::frameops::*;
use rgsafemath_core::*;
use std::hint::black_box;

// ---------------------------------------------------------------- environments

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
mod register {
    use std::arch::asm;
    pub type Control = (u32, u16);
    pub const DEFAULT: Control = (0x1f80, 0x037f);
    pub const FLAGS: u32 = 0x3f;
    #[inline(never)]
    pub fn get() -> Control {
        let (mut c, mut w) = (0_u32, 0_u16);
        unsafe {
            asm!("stmxcsr [{0}]", "fnstcw [{1}]", in(reg) &raw mut c, in(reg) &raw mut w);
        }
        (c, w)
    }
    #[inline(never)]
    pub fn set((c, w): Control) {
        unsafe {
            asm!("ldmxcsr [{0}]", "fldcw [{1}]", in(reg) &raw const c, in(reg) &raw const w);
        }
    }
    pub fn flags(c: Control) -> u32 {
        c.0 & FLAGS
    }
    pub fn settings(c: Control) -> Control {
        (c.0 & !FLAGS, c.1)
    }
    pub const ENVS: &[(&str, Control)] = &[
        ("flush", (0x9fc0, 0x037f)),
        ("ftz only", (0x9f80, 0x037f)),
        ("daz only", (0x1fc0, 0x037f)),
        ("up", (0x5f80, 0x0b7f)),
        ("down", (0x3f80, 0x077f)),
        ("zero", (0x7f80, 0x0f7f)),
        ("up, flush", (0xdfc0, 0x0b7f)),
        #[cfg(target_arch = "x86")]
        ("x87 up", (0x1f80, 0x0b7f)),
        #[cfg(target_arch = "x86")]
        ("x87 down", (0x1f80, 0x077f)),
        #[cfg(target_arch = "x86")]
        ("x87 zero", (0x1f80, 0x0f7f)),
        #[cfg(target_arch = "x86")]
        ("x87 double", (0x1f80, 0x027f)),
        #[cfg(target_arch = "x86")]
        ("x87 single", (0x1f80, 0x007f)),
    ];
}

#[cfg(target_arch = "aarch64")]
mod register {
    use std::arch::asm;
    pub type Control = u64;
    pub const DEFAULT: Control = 0;
    #[inline(never)]
    pub fn get() -> Control {
        let c: u64;
        unsafe { asm!("mrs {}, fpcr", out(reg) c) }
        c
    }
    #[inline(never)]
    pub fn set(c: Control) {
        unsafe { asm!("msr fpcr, {}", "isb", in(reg) c) }
    }
    pub fn flags(_: Control) -> u32 {
        0
    }
    pub fn settings(c: Control) -> Control {
        c
    }
    pub const ENVS: &[(&str, Control)] = &[
        ("flush", 1 << 24),
        ("flush binary16", 1 << 19),
        ("flush both", 1 << 24 | 1 << 19),
        ("up", 1 << 22),
        ("down", 2 << 22),
        ("zero", 3 << 22),
        ("up, flush", 1 << 22 | 1 << 24),
        ("default NaN", 1 << 25),
    ];
}

use register::Control;

/// The result of `call` in this environment, and the environment afterwards.
#[inline(never)]
fn run_in(control: Control, call: &dyn Fn() -> Vec<u64>) -> (Vec<u64>, Control) {
    let call = black_box(call);
    register::set(control);
    let result = call();
    let after = register::get();
    register::set(register::DEFAULT);
    black_box((result, after))
}

// ------------------------------------------------------------------- operands

#[derive(Clone)]
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn chance(&mut self, percent: usize) -> bool {
        self.below(100) < percent
    }
    fn sign(&mut self) -> u64 {
        self.next() & (1 << 63)
    }
    fn mantissa(&mut self) -> u64 {
        let bits = self.next() >> 12;
        match self.below(4) {
            0 => bits & !((1 << 40) - 1),
            1 => 0,
            _ => bits,
        }
    }
    /// A normal number with an exponent in `from..from + count`.
    fn near(&mut self, from: i32, count: usize) -> f64 {
        let e = (from + self.below(count) as i32 + 1023).clamp(1, 2046) as u64;
        f64::from_bits(self.sign() | e << 52 | self.mantissa())
    }
    fn subnormal(&mut self) -> f64 {
        let width = self.below(52) + 1;
        let m = (self.next() >> 12) >> (52 - width);
        f64::from_bits(self.sign() | m.max(1))
    }
    /// Subnormal, or next to the smallest normal number.
    fn tiny(&mut self) -> f64 {
        match self.below(4) {
            0 => self.near(-1022, 3),
            1 => {
                let step = self.below(5) as u64;
                f64::from_bits(self.sign() | ((1 << 52) - 2 + step))
            }
            _ => self.subnormal(),
        }
    }
    /// Half of these are tiny.
    fn half_tiny(&mut self, kind: usize) -> f64 {
        if self.chance(50) {
            return self.tiny();
        }
        match kind % 5 {
            0 => self.near(-1015, 8),
            1 => self.near(-3, 6),
            2 => self.near(-1022, 2045),
            3 => [0.0, -0.0, 1.0, -1.0, f64::MAX, f64::MIN][self.below(6)],
            _ => self.near(-1022, 60),
        }
    }
    fn vector(&mut self, len: usize) -> Vec<f64> {
        let kind = self.below(5);
        (0..len).map(|_| self.half_tiny(kind)).collect()
    }
    fn length(&mut self) -> usize {
        match self.below(6) {
            0 => 1 + self.below(3),
            1 | 2 => 1 + self.below(16),
            3 | 4 => 1 + self.below(100),
            _ => 1 + self.below(6000),
        }
    }
}

fn bits(x: &[f64]) -> Vec<u64> {
    x.iter().map(|x| x.to_bits()).collect()
}

fn answer<E>(result: Result<Vec<f64>, E>) -> Vec<u64> {
    result.map_or_else(|_| vec![0xdead], |x| bits(&x))
}

#[derive(Clone, Debug)]
struct Matrices {
    a: Vec<f64>,
    b: Vec<f64>,
    c: Vec<f64>,
    sizes: [usize; 3],
}

const SHAPES: &[[usize; 3]] = &[
    [1, 1, 1],
    [2, 5, 3],
    [3, 3, 3],
    [4, 1, 5],
    [1, 40, 1],
    [5, 9, 4],
    [8, 8, 8],
    [9, 20, 17],
    [20, 40, 24],
    [33, 70, 29],
];

/// `2^e`, also for a subnormal number.
fn two(e: i32) -> f64 {
    f64::from_bits(match e {
        -1074..-1022 => 1 << (e + 1074),
        _ => ((1023 + e) as u64) << 52,
    })
}

impl Matrices {
    fn new(r: &mut Rng) -> Self {
        let sizes @ [m, k, n] = SHAPES[r.below(SHAPES.len())];
        let kind = r.below(9);
        let up = 860 + r.below(150) as i32;
        let entry = |r: &mut Rng, of_b: bool, t: usize| -> f64 {
            match kind {
                0 => r.near(-2, 4),
                1 => [0.0, 1.0, -1.0, 2.0, 3.0, -5.0, two(53), -two(54)][r.below(8)],
                // Tiny numbers times large ones.
                2 if of_b => r.near(up, 6),
                2 => r.tiny(),
                // Every second factor is tiny, and the products are of similar size.
                3 if of_b => r.near(0, 3) * if t % 2 == 1 { two(400) } else { 1.0 },
                3 if t % 2 == 1 => r.tiny(),
                3 => r.near(-625, 3),
                // The products themselves are tiny.
                4 if of_b => r.near(-530, 8),
                4 => r.near(-500, 8),
                5 => r.near(-1022, 2045),
                6 if r.chance(75) => 0.0,
                6 if of_b => r.near(up, 6),
                6 => r.tiny(),
                7 if of_b => r.near(1000, 23),
                7 => r.near(-2, 26),
                _ if of_b => r.half_tiny(1),
                _ => r.half_tiny(0),
            }
        };
        let a: Vec<f64> = (0..m * k).map(|i| entry(r, false, i % k)).collect();
        let b: Vec<f64> = (0..k * n).map(|i| entry(r, true, i / n)).collect();
        // Most of a residual cancels, or `C` has nothing to do with the product.
        let mut c = exact_gemm_dispatch(&a, &b, m, k, n, ExactGemmSelect::BoundedLimb).unwrap();
        for c in &mut c {
            if !c.is_finite() || r.chance(30) {
                *c = r.half_tiny(1);
            }
        }
        Self { a, b, c, sizes }
    }
}

// ------------------------------------------------------------ exact functions

type Call = Box<dyn Fn() -> Vec<u64>>;
type Make = fn(&mut Rng) -> Call;

fn product(r: &mut Rng, select: ExactGemmSelect, columns: bool) -> Call {
    let Matrices { a, b, sizes, .. } = Matrices::new(r);
    let [m, k, n] = sizes;
    Box::new(move || {
        answer(if columns {
            exact_gemm_dispatch_colmajor(&a, &b, m, k, n, select)
        } else {
            exact_gemm_dispatch(&a, &b, m, k, n, select)
        })
    })
}

fn residual(r: &mut Rng, engine: Option<ExactResidualEngine>, columns: bool) -> Call {
    let Matrices { a, b, c, sizes } = Matrices::new(r);
    let [m, k, n] = sizes;
    Box::new(move || {
        let mut out = vec![0.0; m * n];
        let done = match engine {
            Some(engine) => gemm_exact_residual_engine(&a, &b, &c, m, k, n, &mut out, engine),
            None if columns => gemm_exact_residual_colmajor(&a, &b, &c, m, k, n, &mut out),
            None => gemm_exact_residual(&a, &b, &c, m, k, n, &mut out),
        };
        answer(done.map(|()| out))
    })
}

fn plan_bits(p: &OutputLatticePlan) -> Vec<u64> {
    let mut all = vec![
        p.lattice_exp as u64,
        p.bit_width as u64,
        p.active_products as u64,
        p.recommended_backend as u64,
        p.scaling as u64,
        p.bound_saturated as u64,
    ];
    all.extend(p.bound_limbs);
    all
}

fn whole_numbers(r: &mut Rng, count: usize, width: u32) -> Vec<i64> {
    (0..count)
        .map(|_| (r.next() as i64) >> (64 - width))
        .collect()
}

fn accumulated(mut acc: ReproAcc) -> Vec<u64> {
    let value = acc.finalize();
    acc.normalize();
    let mut all: Vec<u64> = acc.bins.iter().map(|&x| x as u64).collect();
    all.extend([value.to_bits(), acc.flags as u64, acc.nan_bits]);
    all
}

fn special(r: &mut Rng) -> f64 {
    match r.below(12) {
        0 => f64::INFINITY,
        1 => f64::NEG_INFINITY,
        2 => f64::NAN,
        // A signaling NaN.
        3 => f64::from_bits(0x7ff0_0000_0000_0001 | r.sign()),
        _ => r.half_tiny(1),
    }
}

/// Rarely more than one number is not finite.
fn with_specials(r: &mut Rng) -> Vec<f64> {
    let len = r.length();
    let mut x = r.vector(len);
    for _ in 0..1 + r.below(3) {
        let at = r.below(len);
        x[at] = special(r);
    }
    x
}

fn rows(r: &mut Rng, n: usize, kind: usize) -> Vec<Row> {
    (0..n).map(|_| [0; 3].map(|_| r.half_tiny(kind))).collect()
}

fn symmetric(r: &mut Rng, n: usize, tiny: bool) -> Vec<f64> {
    let mut a = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let x = if tiny && r.chance(50) {
                r.tiny()
            } else {
                r.near(-4, 6)
            };
            a[i * n + j] = x;
            a[j * n + i] = x;
        }
    }
    a
}

fn pair(r: &mut Rng, columns: bool) -> Call {
    let n = [1, 2, 3, 5, 8, 17][r.below(6)];
    let m = 1 + r.below(3);
    let tiny = r.chance(70);
    let (a, b) = (symmetric(r, n, tiny), symmetric(r, n, tiny));
    let x: Vec<f64> = (0..n * m).map(|_| r.near(-2, 4)).collect();
    let values: Vec<f64> = (0..m).map(|_| r.near(-3, 5)).collect();
    Box::new(move || {
        let mut out = vec![0.0; n * m];
        let done = if columns {
            sym_gev_exact_residual_colmajor(&a, &b, &x, &values, n, m, &mut out)
        } else {
            sym_gev_exact_residual(&a, &b, &x, &values, n, m, &mut out)
        };
        answer(done.map(|()| out))
    })
}

fn wide_number(r: &mut Rng) -> Binary128 {
    let (mut low, high) = (r.next(), r.next());
    let exponent = match r.below(9) {
        0 => 0,
        1 => 1 + r.below(3),
        2 => 16383 - 1022 - r.below(60),
        3 => 16383 - 1022 + r.below(8),
        4 | 5 => 16383 + r.below(16) - 8,
        6 => 16383 - 540 + r.below(20),
        7 => 32700 + r.below(67),
        _ => 1 + r.below(32765),
    };
    let mut high = high >> 16;
    match r.below(5) {
        0 => low = 0,
        1 => (low, high) = (0, high & !0xffff_ffff),
        _ => {}
    }
    if exponent == 0 {
        let drop = r.below(48) as u32;
        high >>= drop;
    }
    Binary128::from_bits(low, r.sign() | (exponent as u64) << 48 | high)
}

fn any_wide(r: &mut Rng) -> Binary128 {
    match r.below(30) {
        0 => Binary128::INFINITY,
        1 => Binary128::NEG_INFINITY,
        2 => Binary128::NAN,
        3 => Binary128::from_bits(1, 0x7fff_0000_0000_0000),
        4 => Binary128::ZERO,
        5 => Binary128::NEG_ZERO,
        _ => wide_number(r),
    }
}

/// Numbers that approximate arithmetic takes, half of them next to its limits.
fn wide_vector(r: &mut Rng, len: usize) -> Vec<Binary128> {
    let kind = r.below(5);
    (0..len)
        .map(|_| {
            let x = wide_number(r);
            let (low, high) = x.to_bits();
            let exponent = match kind {
                0 => 16383 - 900 + r.below(12),
                1 => 16383 + r.below(6) - 3,
                2 => 16383 - 500 + r.below(30),
                3 => return any_wide(r),
                _ => return x,
            };
            let high = high & !(0x7fff << 48) | (exponent as u64) << 48;
            Binary128::from_bits(low, high)
        })
        .collect()
}

fn pairs(x: &[Binary128]) -> Vec<u64> {
    x.iter()
        .flat_map(|x| {
            let (low, high) = x.to_bits();
            [low, high]
        })
        .collect()
}

fn options(r: &mut Rng, arith: u32) -> Binary128Opts {
    Binary128Opts {
        arith,
        accumulate: r.below(3) as u32,
        block: r.below(2) as u32,
        threads: [1, 4][r.below(2)],
        tier: [0, 0, 1][r.below(3)],
        share: 16,
        ..Default::default()
    }
}

fn wide_length(r: &mut Rng) -> usize {
    [1, 3, 8, 17, 64, 90, 200][r.below(7)]
}

fn wide_slices(r: &mut Rng, arith: u32) -> Call {
    let len = wide_length(r);
    let [x, y, z] = [0; 3].map(|_| wide_vector(r, len));
    let opts = options(r, arith);
    let which = r.below(6);
    Box::new(move || {
        let mut out = vec![Binary128::ZERO; len];
        let done = match which {
            0 => binary128::add_slice(&x, &y, &mut out, opts),
            1 => binary128::sub_slice(&x, &y, &mut out, opts),
            2 => binary128::mul_slice(&x, &y, &mut out, opts),
            3 => binary128::div_slice(&x, &y, &mut out, opts),
            4 => binary128::sqrt_slice(&x, &mut out, opts),
            _ => binary128::fma_slice(&x, &y, &z, &mut out, opts),
        };
        done.unwrap();
        pairs(&out)
    })
}

fn wide_reductions(r: &mut Rng, arith: u32) -> Call {
    let len = wide_length(r);
    let [x, y] = [0; 2].map(|_| wide_vector(r, len));
    let opts = options(r, arith);
    Box::new(move || {
        pairs(&[
            binary128::sum(&x, opts),
            binary128::dot(&x, &y, opts),
            binary128::norm2(&x, opts),
        ])
    })
}

fn wide_products(r: &mut Rng, arith: u32) -> Call {
    let [m, k, n] = [[1, 1, 1], [3, 4, 2], [8, 8, 8], [17, 9, 12], [5, 40, 6]][r.below(5)];
    let (a, b) = (wide_vector(r, m * k), wide_vector(r, k * n));
    let opts = options(r, arith);
    Box::new(move || {
        let mut out = vec![Binary128::ZERO; m * n];
        binary128::gemm(&a, &b, &mut out, m, n, k, opts).unwrap();
        let mut y = vec![Binary128::ZERO; m];
        binary128::gemv(&a, m, k, &b[..k], &mut y, opts).unwrap();
        let mut all = pairs(&out);
        all.extend(pairs(&y));
        all
    })
}

fn decimal(r: &mut Rng) -> String {
    let digits: String = (0..1 + r.below(40))
        .map(|_| char::from(b'0' + r.below(10) as u8))
        .collect();
    let exponent = match r.below(5) {
        0 => -4966 + r.below(40) as i64,
        1 => -324 + r.below(30) as i64,
        2 => r.below(20) as i64 - 10,
        3 => 4900 + r.below(40) as i64,
        _ => r.below(9900) as i64 - 4966,
    };
    let sign = ["", "-", "+"][r.below(3)];
    format!("{sign}{}.{digits}e{exponent}", r.below(10))
}

fn exact_cases() -> Vec<(&'static str, Make)> {
    use ExactGemmSelect as S;
    use ExactResidualEngine as E;
    vec![
        ("product, automatic", |r| product(r, S::Auto, false)),
        ("product, limbs", |r| product(r, S::BoundedLimb, false)),
        ("product, sparse", |r| product(r, S::SparsePanel, false)),
        ("product, residues", |r| {
            product(r, S::OutputLatticeCrt, false)
        }),
        ("product, low byte", |r| {
            product(r, S::OutputLatticeLowByte, false)
        }),
        ("columns, automatic", |r| product(r, S::Auto, true)),
        ("columns, limbs", |r| product(r, S::BoundedLimb, true)),
        ("columns, sparse", |r| product(r, S::SparsePanel, true)),
        ("columns, residues", |r| {
            product(r, S::OutputLatticeCrt, true)
        }),
        ("columns, low byte", |r| {
            product(r, S::OutputLatticeLowByte, true)
        }),
        ("residual", |r| residual(r, None, false)),
        ("residual, columns", |r| residual(r, None, true)),
        ("residual, automatic engine", |r| {
            residual(r, Some(E::Auto), false)
        }),
        ("residual, dense", |r| {
            residual(r, Some(E::DeferredDense), false)
        }),
        ("residual, sparse", |r| {
            residual(r, Some(E::SparseOuter), false)
        }),
        ("lattice product and plan", |r| {
            let Matrices {
                a,
                b,
                sizes: [m, k, n],
                ..
            } = Matrices::new(r);
            let low = r.chance(50);
            Box::new(move || {
                let (x, plan, moduli) = output_lattice_crt_gemm(&a, &b, m, k, n, low).unwrap();
                let mut all = bits(&x);
                all.extend(plan_bits(&plan));
                all.push(moduli as u64);
                let (x, plan) = output_lattice_exact_gemm(&a, &b, m, k, n).unwrap();
                all.extend(bits(&x));
                all.extend(plan_bits(&plan));
                all
            })
        }),
        ("plans", |r| {
            let Matrices {
                a,
                b,
                sizes: [m, k, n],
                ..
            } = Matrices::new(r);
            Box::new(move || {
                let mut all = plan_bits(&plan_output_lattice(&a, &b, m, k, n).unwrap());
                for scaling in [
                    OutputLatticeScaling::Tile,
                    OutputLatticeScaling::RowColBalanced,
                ] {
                    let plan = plan_output_lattice_with(&a, &b, m, k, n, scaling);
                    all.extend(plan_bits(&plan.unwrap()));
                }
                all
            })
        }),
        ("partial products", |r| {
            let Matrices {
                a,
                b,
                sizes: [m, k, n],
                ..
            } = Matrices::new(r);
            let low = r.chance(50);
            let plan = plan_output_lattice(&a, &b, m, k, n).unwrap();
            let half = k / 2;
            let part = |a: &[f64], from: usize, to: usize| -> Vec<f64> {
                a.chunks(k).flat_map(|row| row[from..to].to_vec()).collect()
            };
            let (a0, a1) = (part(&a, 0, half), part(&a, half, k));
            Box::new(move || {
                let split = |a: &[f64], b: &[f64], k| {
                    output_lattice_split_k_partial(a, b, m, k, n, &plan, low)
                };
                let parts = [
                    split(&a0, &b[..half * n], half),
                    split(&a1, &b[half * n..], k - half),
                ];
                let [Ok(x), Ok(y)] = parts else {
                    return vec![1];
                };
                let mut all: Vec<u64> = [&x, &y]
                    .iter()
                    .flat_map(|p| p.residues.iter().flatten().map(|&x| x as u64))
                    .collect();
                all.extend(answer(merge_output_lattice_partials(&[x, y])));
                all
            })
        }),
        ("residues and their sums", |r| {
            let Matrices {
                a,
                b,
                sizes: [m, k, n],
                ..
            } = Matrices::new(r);
            let low = r.chance(50);
            Box::new(move || {
                let p = output_lattice_pack_residues(&a, &b, m, k, n, low).unwrap();
                let mut all = plan_bits(&p.plan);
                all.extend(p.moduli.iter().map(|&x| x as u64));
                all.extend(p.packed.iter().map(|&x| x as u64));
                if !p.covered || p.moduli.is_empty() {
                    return all;
                }
                let unit = p.plan.lattice_exp;
                let x = output_lattice_finalize_from_residues(&p.moduli, &p.packed, m, n, unit);
                all.extend(answer(x));
                let first: Vec<u8> = p.packed.iter().step_by(m * n).copied().collect();
                if let Ok((limbs, len)) =
                    output_lattice_integer_from_residues(&p.moduli, &first, unit)
                {
                    all.extend(limbs);
                    all.push(len as u64);
                }
                let mut acc = p.packed[..m * n].to_vec();
                output_lattice_mod_add_inplace(&mut acc, &p.packed[..m * n], p.moduli[0]);
                all.extend(acc.iter().map(|&x| x as u64));
                all
            })
        }),
        ("integer products", |r| {
            let [m, k, n] = SHAPES[r.below(8)];
            let width = [8, 20, 40, 52][r.below(4)];
            let (a, b) = (
                whole_numbers(r, m * k, width),
                whole_numbers(r, k * n, width),
            );
            use CenterMode as C;
            let mode = [C::Zero, C::Fp32, C::Fp64, C::Mean, C::MeanFp32, C::MeanFp64][r.below(6)];
            Box::new(move || {
                let mut all = Vec::new();
                match centered_crt_gemm_i64(&a, &b, m, k, n, mode) {
                    Ok(p) => {
                        all.extend(p.value.iter().map(|&x| x as u64));
                        all.extend([p.moduli_used as u64, p.radius as u64]);
                    }
                    Err(e) => all.push(e as u64),
                }
                if let Ok(best) = centered_crt_recommended_mode(&a, &b, m, k, n) {
                    all.push(best.mode as u64);
                    for cost in best.costs {
                        all.extend([cost.moduli_used as u64, cost.radius as u64]);
                    }
                }
                if let Ok(part) = centered_crt_split_k_partial(&a, &b, m, k, n, mode) {
                    all.extend(part.center.iter().map(|&x| x as u64));
                    all.push(part.radius as u64);
                    match merge_split_k_partials(&[part]) {
                        Ok(p) => all.extend(p.value.iter().map(|&x| x as u64)),
                        Err(e) => all.push(e as u64),
                    }
                }
                all
            })
        }),
        ("products of bytes", |r| {
            let [m, k, n] = SHAPES[r.below(SHAPES.len())];
            let modulus = [255, 251, 197, 37][r.below(4)];
            let mut bytes = |count: usize| -> Vec<u8> {
                (0..count)
                    .map(|_| (r.next() % modulus as u64) as u8)
                    .collect()
            };
            let (a, b) = (bytes(m * k), bytes(k * n));
            Box::new(move || {
                let mut all = Vec::new();
                for scalar in [false, true] {
                    let x = residue_gemm_mod_u8(&a, &b, m, k, n, modulus, scalar);
                    all.extend(x.iter().map(|&x| x as u64));
                }
                all
            })
        }),
        ("Gram matrices of integers (not named)", |r| {
            let cols = 1 + r.below(12);
            let rows: Vec<u16> = (0..cols * (1 + r.below(60)))
                .map(|_| r.next() as u16)
                .collect();
            Box::new(move || {
                let (mut all, more) = gram_upper_ozaki_ii(&rows, cols).unwrap();
                all.extend(more);
                all
            })
        }),
        ("ReproAcc::add, merge, finalize", |r| {
            let len = r.length().min(500);
            let x = r.vector(len);
            Box::new(move || {
                let mut parts = [ReproAcc::new(); 3];
                for (i, &x) in x.iter().enumerate() {
                    parts[i % 3].add(x);
                }
                let [mut all, y, z] = parts;
                all.merge(&y);
                all.merge(&z);
                accumulated(all)
            })
        }),
        ("ReproAcc::add of one number", |r| {
            let x = r.half_tiny(3);
            Box::new(move || {
                let mut acc = ReproAcc::new();
                acc.add(x);
                accumulated(acc)
            })
        }),
        ("ReproAcc::add_slice", |r| {
            let len = r.length();
            let x = r.vector(len);
            Box::new(move || {
                let mut acc = ReproAcc::new();
                acc.add_slice(&x);
                accumulated(acc)
            })
        }),
        ("ReproAcc::add_prod", |r| {
            let len = r.length().min(300);
            let (x, y) = (r.vector(len), r.vector(len));
            Box::new(move || {
                let mut acc = ReproAcc::new();
                for (&x, &y) in x.iter().zip(&y) {
                    acc.add_prod(x, y);
                }
                accumulated(acc)
            })
        }),
        ("ReproAcc::add_dot_slice", |r| {
            let len = r.length();
            let (x, y) = (r.vector(len), r.vector(len));
            Box::new(move || {
                let mut acc = ReproAcc::new();
                acc.add_dot_slice(&x, &y);
                accumulated(acc)
            })
        }),
        ("ReproAcc, special values", |r| {
            let (x, y) = (with_specials(r), with_specials(r));
            Box::new(move || {
                let [mut one, mut slice, mut prod, mut dot] = [ReproAcc::new(); 4];
                x.iter().for_each(|&x| one.add(x));
                slice.add_slice(&x);
                x.iter().zip(&y).for_each(|(&x, &y)| prod.add_prod(x, y));
                dot.add_dot_slice(&x, &y);
                [one, slice, prod, dot]
                    .into_iter()
                    .flat_map(accumulated)
                    .collect()
            })
        }),
        ("repro_sum", |r| {
            let len = r.length();
            let x = r.vector(len);
            Box::new(move || vec![repro_sum(&x).to_bits()])
        }),
        ("repro_dot", |r| {
            let len = r.length();
            let (x, y) = (r.vector(len), r.vector(len));
            Box::new(move || vec![repro_dot(&x, &y).to_bits()])
        }),
        ("exact_sum_f64", |r| {
            let len = r.length();
            let x = r.vector(len);
            Box::new(move || vec![exact_sum_f64(&x).to_bits()])
        }),
        ("exact_dot_f64", |r| {
            let len = r.length().min(500);
            let (x, y) = (r.vector(len), r.vector(len));
            Box::new(move || vec![exact_dot_f64(&x, &y).to_bits()])
        }),
        ("exact_sum_sign", |r| {
            let len = r.length();
            let mut x = r.vector(len);
            if r.chance(50) {
                // The sum is zero, or nearly.
                let minus: Vec<f64> = x.iter().map(|x| -x).collect();
                x.extend(minus);
                if r.chance(50) {
                    x.push(r.subnormal());
                }
            }
            Box::new(move || vec![exact_sum_sign(&x) as u64])
        }),
        ("sums, special values", |r| {
            let x = with_specials(r);
            let y = with_specials(r);
            let n = x.len().min(y.len());
            Box::new(move || {
                let (a, b) = (&x[..n], &y[..n]);
                bits(&[
                    repro_sum(&x),
                    repro_dot(a, b),
                    exact_sum_f64(&x),
                    exact_dot_f64(a, b),
                    exact_sum_sign(&x) as f64,
                ])
            })
        }),
        ("repro_sum_f16, repro_sum_bf16", |r| {
            // Half of the numbers are subnormal, and some are not finite.
            let len = r.length().min(400);
            let special = r.chance(20);
            let mut half = |fraction: u32| -> u16 {
                let x = r.next() as u16;
                let field = !0 >> (fraction + 1) << fraction & 0x7fff_u16;
                match r.below(8) {
                    0..=3 => x & !field,
                    4 if special => x | field,
                    _ => x & !(1 << 14),
                }
            };
            let x: Vec<u16> = (0..len).map(|_| half(10)).collect();
            let y: Vec<u16> = (0..len).map(|_| half(7)).collect();
            Box::new(move || bits(&[repro_sum_f16(&x), repro_sum_bf16(&y)]))
        }),
        ("binary16 and bfloat16 (not named)", |r| {
            let x = [
                r.next() as u16,
                r.next() as u16 & 0x83ff,
                r.next() as u16 & 0x807f,
            ];
            let y = [
                r.half_tiny(1),
                r.near(-26, 14),
                r.near(-140, 16),
                special(r),
            ];
            Box::new(move || {
                let mut all = Vec::new();
                for x in x {
                    all.extend([f16_to_f64(x).to_bits(), bf16_to_f64(x).to_bits()]);
                }
                for y in y {
                    all.extend([f64_to_f16(y) as u64, f64_to_bf16(y) as u64]);
                }
                all
            })
        }),
        ("OrderedF64 (not named)", |r| {
            let len = r.length().min(100);
            let x = r.vector(len);
            let op = [OrderedOp::Sum, OrderedOp::Difference][r.below(2)];
            Box::new(move || {
                let mut all = OrderedF64::new(1, x.len() as u64, op).unwrap();
                all.push_span(0, &x).unwrap();
                vec![all.finish_bits().unwrap()]
            })
        }),
        ("frame_exact_sum, mean", |r| {
            let len = r.length();
            let x = r.vector(len);
            Box::new(move || bits(&[frame_exact_sum(&x), frame_exact_mean(&x)]))
        }),
        ("frame_exact_centroid", |r| {
            let n = 1 + r.below(120);
            let kind = r.below(5);
            let x = rows(r, n, kind);
            let w: Vec<f64> = (0..n).map(|_| r.half_tiny(kind + 1).abs()).collect();
            Box::new(move || bits(&frame_exact_centroid(&x, &w)))
        }),
        ("frame_exact_covariance", |r| {
            let n = 1 + r.below(120);
            let kind = r.below(5);
            let (x, y) = (rows(r, n, kind), rows(r, n, kind + 1));
            let w: Vec<f64> = (0..n).map(|_| r.half_tiny(1)).collect();
            Box::new(move || bits(frame_exact_covariance(&x, &y, &w).as_flattened()))
        }),
        ("frame_exact_kinetic", |r| {
            let n = 1 + r.below(120);
            let kind = r.below(5);
            let v: Vec<Row> = (0..n).map(|_| [0; 3].map(|_| r.near(-540, 40))).collect();
            let v = if r.chance(50) { v } else { rows(r, n, kind) };
            let w: Vec<f64> = (0..n).map(|_| r.half_tiny(1)).collect();
            Box::new(move || bits(&[frame_exact_kinetic(&w, &v)]))
        }),
        ("frame_exact_sqdist", |r| {
            let n = 1 + r.below(120);
            let kind = r.below(5);
            let x = rows(r, n, kind);
            let y: Vec<Row> = if r.chance(50) {
                rows(r, n, kind)
            } else {
                // The differences are tiny.
                x.iter()
                    .map(|x| x.map(|x| f64::from_bits(x.to_bits() ^ (r.next() & 3))))
                    .collect()
            };
            Box::new(move || bits(&[frame_exact_sqdist(&x, &y)]))
        }),
        ("sym_gev_exact_residual", |r| pair(r, false)),
        ("sym_gev_exact_residual, columns", |r| pair(r, true)),
        ("sym_gev_exact_rayleigh", |r| {
            let n = [1, 2, 3, 5, 8, 17][r.below(6)];
            let tiny = r.chance(70);
            let (a, mut b) = (symmetric(r, n, tiny), symmetric(r, n, tiny));
            for i in 0..n {
                b[i * n + i] = r.near(3, 3).abs();
            }
            let x: Vec<f64> = (0..n).map(|_| r.near(-2, 4)).collect();
            Box::new(move || match sym_gev_exact_rayleigh(&a, &b, &x, n) {
                Ok((q, x, y)) => bits(&[q, x, y]),
                Err(_) => vec![1],
            })
        }),
        ("binary128, operations", |r| {
            let [x, y, z] = [any_wide(r), any_wide(r), any_wide(r)];
            Box::new(move || {
                pairs(&[
                    x + y,
                    x - y,
                    x * y,
                    x / y,
                    x.sqrt(),
                    x.fma(y, z),
                    -x,
                    x.abs(),
                ])
            })
        }),
        ("binary128, from other types", |r| {
            let x = [special(r), r.tiny()];
            let y = [r.next() as u32, r.next() as u32 & 0x807f_ffff].map(f32::from_bits);
            let z = [
                r.next() as u16,
                r.next() as u16 & 0x83ff,
                r.next() as u16 & 0x807f,
            ];
            let [low, high] = [r.next(), r.next()];
            Box::new(move || {
                let mut all = Vec::new();
                all.extend(x.map(Binary128::from_f64));
                all.extend(y.map(Binary128::from_f32));
                all.extend(z.map(Binary128::from_f16));
                all.extend(z.map(Binary128::from_bf16));
                let whole = (high as u128) << 64 | low as u128;
                all.push(Binary128::from_i64(low as i64));
                all.push(Binary128::from_u64(low));
                all.push(Binary128::from_i128(whole as i128));
                all.push(Binary128::from_u128(whole));
                pairs(&all)
            })
        }),
        ("binary128, to other types", |r| {
            let x = any_wide(r);
            // Ties and their neighbours in the range of the narrower types.
            let exponent = 16383 + [-1074, -1022, -149, -126, -24, -14, 0, 60][r.below(8)];
            let exponent = (exponent + r.below(4) as i32) as u64;
            let y = Binary128::from_bits(
                [0, 1, !0][r.below(3)],
                r.sign() | exponent << 48 | [0, 1 << 47, (1 << 48) - 1][r.below(3)],
            );
            Box::new(move || {
                let mut all = Vec::new();
                for x in [x, y] {
                    all.extend([x.to_f64().to_bits(), x.to_f32().to_bits() as u64]);
                    all.extend([x.to_f16() as u64, x.to_bf16() as u64]);
                    all.push(x.to_i64().map_or(1, |x| x as u64));
                    all.push(x.to_u64().unwrap_or(1));
                    all.push(x.to_i128().map_or(1, |x| x as u64));
                    all.push(x.to_u128().map_or(1, |x| x as u64));
                }
                all
            })
        }),
        ("binary128, text", |r| {
            let x = any_wide(r);
            let text = decimal(r);
            Box::new(move || {
                let mut all = Vec::new();
                for text in [x.to_decimal(), x.to_hex(), text.clone()] {
                    all.extend(text.bytes().map(u64::from));
                    all.extend(pairs(&[Binary128::parse(&text).unwrap()]));
                }
                all
            })
        }),
        ("binary128, slices", |r| wide_slices(r, 0)),
        ("binary128, reductions", |r| wide_reductions(r, 0)),
        ("binary128, gemm and gemv", |r| wide_products(r, 0)),
        ("binary128, slices towards zero", |r| wide_slices(r, 2)),
        ("binary128, reductions towards zero", |r| {
            wide_reductions(r, 2)
        }),
        ("binary128, products towards zero", |r| wide_products(r, 2)),
        ("binary128, approximate slices", |r| wide_slices(r, 1)),
        ("binary128, approximate reductions", |r| {
            wide_reductions(r, 1)
        }),
        ("binary128, approximate products", |r| wide_products(r, 1)),
    ]
}

#[derive(Default)]
struct Count {
    calls: usize,
    results: usize,
    wrong: usize,
    wrong_calls: usize,
    first: String,
    flags: [usize; 6],
}

fn exact(seed: u64, rounds: usize) -> bool {
    let mut fine = true;
    let mut same = (0_usize, 0_usize, 0_usize);
    println!(
        "{:<40} {:<16} {:>8} {:>10} {:>8} {:>8}  flags outside the guard (IE DE ZE OE UE PE)",
        "function", "environment", "calls", "results", "wrong", "in calls"
    );
    for (at, (name, make)) in exact_cases().into_iter().enumerate() {
        let mut r = Rng(seed ^ (at as u64) << 32);
        let mut counts: Vec<Count> = register::ENVS.iter().map(|_| Count::default()).collect();
        for round in 0..rounds {
            let call = make(&mut r);
            let (want, _) = run_in(register::DEFAULT, &*call);
            for (count, &(env, control)) in counts.iter_mut().zip(register::ENVS) {
                let (got, after) = run_in(control, &*call);
                assert_eq!(register::settings(after), control, "{name} changed {env}");
                let flags = register::flags(after);
                for (i, seen) in count.flags.iter_mut().enumerate() {
                    *seen += (flags >> i & 1) as usize;
                }
                count.calls += 1;
                count.results += want.len();
                assert_eq!(got.len(), want.len(), "{name} in {env}");
                let differ = got.iter().zip(&want).filter(|(x, y)| x != y).count();
                if differ > 0 {
                    count.wrong += differ;
                    count.wrong_calls += 1;
                    if count.first.is_empty() {
                        let i = got.iter().zip(&want).position(|(x, y)| x != y).unwrap();
                        count.first = format!(
                            "round {round}, result {i} of {}: {:#018x} for {:#018x}",
                            want.len(),
                            got[i],
                            want[i]
                        );
                    }
                }
            }
        }
        let quiet = counts.iter().all(|c| c.wrong == 0 && c.flags == [0; 6]);
        if quiet {
            let calls: usize = counts.iter().map(|c| c.calls).sum();
            let results: usize = counts.iter().map(|c| c.results).sum();
            same = (same.0 + 1, same.1 + calls, same.2 + results);
            continue;
        }
        for (c, (env, _)) in counts.iter().zip(register::ENVS) {
            fine &= c.wrong == 0;
            println!(
                "{name:<40} {env:<16} {:>8} {:>10} {:>8} {:>8}  {:?} {}",
                c.calls, c.results, c.wrong, c.wrong_calls, c.flags, c.first
            );
        }
    }
    println!(
        "same bits and no flag: {} functions, {} calls, {} results",
        same.0, same.1, same.2
    );
    fine
}

// ------------------------------------------------- instructions outside a guard

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
mod traps {
    use super::*;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

    #[repr(C)]
    struct Action {
        handler: usize,
        mask: [u64; 16],
        flags: i32,
        restorer: usize,
    }
    unsafe extern "C" {
        fn sigaction(signal: i32, new: *const Action, old: *mut Action) -> i32;
    }

    const SLOTS: usize = 4096;
    static WHERE: [AtomicU64; SLOTS] = [const { AtomicU64::new(0) }; SLOTS];
    static WHY: [AtomicU64; SLOTS] = [const { AtomicU64::new(0) }; SLOTS];
    static COUNT: [AtomicU64; SLOTS] = [const { AtomicU64::new(0) }; SLOTS];
    static USED: AtomicUsize = AtomicUsize::new(0);

    /// The instruction runs again with all exceptions masked, and the next one is a trap.
    extern "C" fn on_exception(_: i32, info: *const i32, context: *mut u64) {
        unsafe {
            let registers = context.add(5);
            let at = *registers.add(16);
            let code = *info.add(2) as u32;
            let slot = (0..SLOTS).find(|&i| {
                let old = WHERE[i].load(Relaxed);
                old == at
                    || (old == 0 && WHERE[i].compare_exchange(0, at, Relaxed, Relaxed).is_ok())
            });
            if let Some(i) = slot {
                WHY[i].fetch_or(1 << code, Relaxed);
                COUNT[i].fetch_add(1, Relaxed);
                USED.fetch_max(i + 1, Relaxed);
            }
            let state = *registers.add(23) as *mut u32;
            *state.add(6) = 0x1f80;
            *registers.add(17) |= 0x100;
        }
    }

    extern "C" fn on_step(_: i32, _: *const i32, context: *mut u64) {
        unsafe {
            let registers = context.add(5);
            let state = *registers.add(23) as *mut u32;
            *state.add(6) = 0;
            *registers.add(17) &= !0x100;
        }
    }

    pub fn main(seed: u64, rounds: usize) {
        // Threads of the pool start in the default environment.
        let _ = rayon_threads();
        let [exception, step] = [on_exception as *const (), on_step as *const ()];
        for (signal, handler) in [(8, exception as usize), (5, step as usize)] {
            // SA_SIGINFO and SA_NODEFER.
            let action = Action {
                handler,
                mask: [0; 16],
                flags: 4 | 0x4000_0000,
                restorer: 0,
            };
            assert_eq!(
                unsafe { sigaction(signal, &action, std::ptr::null_mut()) },
                0
            );
        }
        let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
        let start = maps.split('-').next().unwrap();
        let base = u64::from_str_radix(start, 16).unwrap();
        println!(
            "address codes count function (codes: 3 zero divide, 4 overflow, 5 underflow or denormal operand, 6 inexact, 7 invalid)"
        );
        for (at, (name, make)) in exact_cases().into_iter().enumerate() {
            let mut r = Rng(seed ^ (at as u64) << 32);
            for _ in 0..rounds {
                let call = make(&mut r);
                let (want, _) = run_in(register::DEFAULT, &*call);
                let (got, after) = run_in((0, 0x037f), &*call);
                assert_eq!(after, (0, 0x037f), "{name}");
                if got != want {
                    println!("{name}: other bits");
                }
            }
            for i in 0..USED.swap(0, Relaxed) {
                let address = WHERE[i].swap(0, Relaxed);
                let why = WHY[i].swap(0, Relaxed);
                let count = COUNT[i].swap(0, Relaxed);
                let codes: Vec<u32> = (0..16).filter(|c| why >> c & 1 == 1).collect();
                println!("{:#x} {codes:?} {count} {name}", address.wrapping_sub(base));
            }
        }
        println!("traps done");
    }
}

/// Starts the pool, and tells how many threads it has.
fn rayon_threads() -> usize {
    let x = vec![1.0; 1 << 20];
    let mut out = vec![0.0; 1 << 20];
    expm1_certified_slice_parallel(&x, &mut out);
    black_box(out).len()
}

// ------------------------------------ functions that need the default environment

fn ulps(x: f64, y: f64) -> f64 {
    if x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()) {
        return 0.0;
    }
    if x.is_nan() != y.is_nan() {
        return f64::INFINITY;
    }
    let order = |x: f64| {
        let b = x.to_bits() as i64;
        i128::from(if b < 0 { i64::MIN - b } else { b })
    };
    (order(x) - order(y)).unsigned_abs() as f64
}

fn scalars(seed: u64, rounds: usize) {
    type F = fn(f64) -> f64;
    macro_rules! list {
        ($($name:ident $from:literal $to:literal),* $(,)?) => {
            vec![$((stringify!($name), $name as F, $from as f64, $to as f64)),*]
        };
    }
    let functions = list![
        ln_certified 1e-3 1e3,
        ln_fast 1e-3 1e3,
        ln1p_certified -0.9 10,
        log2_certified 1e-3 1e3,
        log10_certified 1e-3 1e3,
        exp_certified -740 700,
        expm1_certified -5 5,
        atan_certified -10 10,
        asin_certified -1 1,
        acos_certified -1 1,
        half_minus_atan_over_pi -10 1e5,
        erf_certified -4 4,
        erfc_certified -4 27,
        erfcx_certified -5 50,
        erfcx_deriv_certified -5 50,
        lambert_w0_certified -0.3 50,
        lambert_wm1_certified -0.36 -1e-5,
        phi1_certified -5 5,
        phi2_certified -5 5,
        sinpi_certified -5 5,
        cospi_certified -5 5,
        ln_gamma_certified 0.1 50,
        normal_cdf_certified -38 5,
        normal_sf_certified -5 38,
        normal_pdf_certified -38 38,
        normal_quantile_certified 1e-9 1,
        normal_isf_certified 1e-9 1,
        log1mexp 1e-6 40,
        log_sinh_positive 1e-6 40,
        asinc_certified -1 1,
        asinc_deriv_certified -1 1,
    ];
    println!("Distances in ULP from the result in the default environment");
    print!("{:<28}", "function");
    for (env, _) in register::ENVS {
        print!(" {:>24}", env);
    }
    println!();
    for (range, tiny) in [
        ("arguments in the usual range", false),
        ("tiny arguments", true),
    ] {
        println!("--- {range}: share of other results, largest distance");
        for &(name, f, from, to) in &functions {
            let mut r = Rng(seed);
            let xs: Vec<f64> = (0..rounds)
                .map(|_| {
                    if tiny {
                        let x = r.tiny();
                        if from >= 0.0 {
                            x.abs()
                        } else if to < 0.0 {
                            -x.abs()
                        } else {
                            x
                        }
                    } else {
                        from + (to - from) * ((r.next() >> 11) as f64 * two(-53))
                    }
                })
                .collect();
            let call = || xs.iter().map(|&x| f(x).to_bits()).collect::<Vec<u64>>();
            let (want, _) = run_in(register::DEFAULT, &call);
            print!("{name:<28}");
            for &(_, control) in register::ENVS {
                let (got, _) = run_in(control, &call);
                let mut worst = 0.0_f64;
                let mut other = 0;
                for (x, y) in got.iter().zip(&want) {
                    let d = ulps(f64::from_bits(*x), f64::from_bits(*y));
                    worst = worst.max(d);
                    other += (d > 0.0) as usize;
                }
                print!(
                    " {:>10.4}% {worst:>12.3e}",
                    100.0 * other as f64 / rounds as f64
                );
            }
            println!();
        }
    }
}

// ------------------------------------------------------ enclosures and proofs

/// An integer in units of 2^-2200, in two's complement.
#[derive(Clone)]
struct Exact([u64; 72]);

impl Exact {
    fn new() -> Self {
        Self([0; 72])
    }
    fn split(x: f64) -> (bool, u64, i32) {
        let b = x.to_bits();
        let e = (b >> 52 & 0x7ff) as i32;
        let m = b & ((1 << 52) - 1);
        assert!(e < 0x7ff);
        (
            b >> 63 == 1,
            if e == 0 { m } else { m | 1 << 52 },
            e.max(1) - 1075,
        )
    }
    /// Adds `a * b`, or subtracts it.
    fn product(&mut self, a: f64, b: f64, minus: bool) {
        let ((sa, ma, ea), (sb, mb, eb)) = (Self::split(a), Self::split(b));
        let p = ma as u128 * mb as u128;
        let bit = (ea + eb + 2200) as usize;
        let (limb, shift) = (bit / 64, bit % 64);
        let low = p << shift;
        let high = if shift == 0 { 0 } else { p >> (128 - shift) };
        let parts = [low as u64, (low >> 64) as u64, high as u64];
        let mut carry = false;
        for i in limb..72 {
            let part = parts.get(i - limb).copied().unwrap_or(0);
            if sa ^ sb ^ minus {
                let (x, c1) = self.0[i].overflowing_sub(part);
                let (x, c2) = x.overflowing_sub(carry as u64);
                (self.0[i], carry) = (x, c1 | c2);
            } else {
                let (x, c1) = self.0[i].overflowing_add(part);
                let (x, c2) = x.overflowing_add(carry as u64);
                (self.0[i], carry) = (x, c1 | c2);
            }
        }
    }
    fn with(mut self, x: f64) -> Self {
        self.product(x, 1.0, false);
        self
    }
    fn sign(&self) -> i32 {
        if self.0[71] >> 63 == 1 {
            -1
        } else {
            self.0.iter().any(|&x| x != 0) as i32
        }
    }
    /// Is this number at least `x`?
    fn at_least(&self, x: f64) -> bool {
        x == f64::NEG_INFINITY || (x != f64::INFINITY && self.clone().with(-x).sign() >= 0)
    }
    fn at_most(&self, x: f64) -> bool {
        x == f64::INFINITY || (x != f64::NEG_INFINITY && self.clone().with(-x).sign() <= 0)
    }
    /// Does the interval contain this number? `None` for one without a statement.
    fn is_in(&self, lo: f64, hi: f64) -> bool {
        lo.is_nan() || hi.is_nan() || (self.at_least(lo) && self.at_most(hi))
    }
}

/// Makes a call, and a test of its result.
type Claim = fn(&mut Rng, bool) -> (Call, Box<dyn Fn(&[u64]) -> [bool; 2]>);

/// The parts of a claim: did it say something, and is that wrong?
fn interval_claim(
    r: &mut Rng,
    tiny: bool,
    op: fn(f64, f64) -> Interval,
    contains: fn(f64, f64, f64, f64) -> bool,
) -> (Call, Box<dyn Fn(&[u64]) -> [bool; 2]>) {
    let one = |r: &mut Rng| {
        if tiny {
            r.near(-1022, 4)
        } else {
            r.near(-3, 6)
        }
    };
    let (a, mut b) = (one(r), one(r));
    if tiny && r.chance(30) {
        b = r.subnormal();
    }
    (
        Box::new(move || {
            let x = op(a, b);
            vec![x.lo.to_bits(), x.hi.to_bits()]
        }),
        Box::new(move |x| {
            let [lo, hi] = [f64::from_bits(x[0]), f64::from_bits(x[1])];
            [!lo.is_nan(), !contains(a, b, lo, hi)]
        }),
    )
}

fn dot_of(x: &[f64], y: &[f64]) -> Exact {
    let mut all = Exact::new();
    for (&x, &y) in x.iter().zip(y) {
        all.product(x, y, false);
    }
    all
}

fn factors(r: &mut Rng, tiny: bool, len: usize) -> (Vec<f64>, Vec<f64>) {
    let from = if tiny { -516 } else { -3 };
    let mut one = || (0..len).map(|_| r.near(from, 8)).collect::<Vec<f64>>();
    (one(), one())
}

/// A pencil with known eigenvalues: `A = S^T D S` and `B = S^T S`, each times a power of two, for
/// a matrix `S` of integers whose inverse also has integers.
#[derive(Debug)]
struct Pencil {
    n: usize,
    /// Eigenpairs that are refined.
    m: usize,
    a: Vec<f64>,
    b: Vec<f64>,
    /// Approximate eigenvectors by columns, and their eigenvalues.
    x: Vec<f64>,
    near: Vec<f64>,
    /// All eigenvalues.
    values: Vec<f64>,
}

impl Pencil {
    fn new(r: &mut Rng, tiny: bool, all: bool) -> Self {
        let n = 2 + r.below(4);
        let m = if all { n } else { 1 + r.below(n) };
        let unit = |i: usize| (i % (n + 1) == 0) as i64;
        let mut s: Vec<i64> = (0..n * n).map(unit).collect();
        let mut inverse = s.clone();
        for _ in 0..2 * n {
            let (i, j) = (r.below(n), r.below(n));
            if i != j {
                let c = if r.chance(50) { 1 } else { -1 };
                for t in 0..n {
                    s[i * n + t] += c * s[j * n + t];
                    inverse[t * n + j] -= c * inverse[t * n + i];
                }
            }
        }
        let (of_a, of_b) = if tiny {
            [
                (-1060, 0),
                (-1000, 30),
                (-1040, -1040),
                (-1030, -20),
                (-1050, -1000),
            ][r.below(5)]
        } else {
            (0, 0)
        };
        let d: Vec<i64> = (0..n).map(|_| r.below(1001) as i64 - 500).collect();
        let form = |d: &dyn Fn(usize) -> i64, scale: i32| -> Vec<f64> {
            let entry = |i: usize, j: usize| -> i64 {
                (0..n).map(|k| s[k * n + i] * d(k) * s[k * n + j]).sum()
            };
            (0..n * n)
                .map(|t| entry(t / n, t % n) as f64 * two(scale))
                .collect()
        };
        let (a, b) = (form(&|k| d[k], of_a), form(&|_| 1, of_b));
        let values: Vec<f64> = d.iter().map(|&d| d as f64 * two(of_a - of_b)).collect();
        let mut off = || 1.0 + 1e-7 * (r.below(2001) as f64 - 1000.0) / 1000.0;
        let near = values[..m].iter().map(|x| x * off()).collect();
        let x = (0..n * m)
            .map(|t| inverse[t % n * n + t / n] as f64 * off())
            .collect();
        Self {
            n,
            m,
            a,
            b,
            x,
            near,
            values,
        }
    }
    /// The refined eigenvalues, and the two kinds of radii.
    fn refined(&self, iterations: usize, all: bool) -> Vec<u64> {
        let (mut x, mut near) = (self.x.clone(), self.near.clone());
        let (a, b, n, m) = (&self.a, &self.b, self.n, self.m);
        let report = if all {
            ogita_aishima_sygev_refine_colmajor(a, b, &mut x, &mut near, n, iterations, 1e-13)
        } else {
            sym_gev_subset_refine_colmajor(a, b, &mut x, &mut near, n, m, iterations, 1e-13)
        };
        let Ok(report) = report else {
            return Vec::new();
        };
        let mut all = bits(&near);
        all.extend(bits(&report.weyl_eig_bounds));
        all.extend(bits(&report.kato_temple_bounds));
        all
    }
    fn is_wrong(&self, all: &[u64]) -> bool {
        let (near, radii) = all.split_at(self.m);
        radii.iter().enumerate().any(|(i, &radius)| {
            let radius = f64::from_bits(radius);
            let minus = Exact::new().with(-f64::from_bits(near[i % self.m]));
            let is_near = |&x: &f64| minus.clone().with(x).is_in(-radius, radius);
            radius.is_finite() && !self.values.iter().any(is_near)
        })
    }
}

/// A Chebyshev series for an argument whose polynomials are binary64 numbers. The first number
/// cancels the others if the value is `small`.
fn clenshaw(
    r: &mut Rng,
    tiny: bool,
    x: f64,
    len: usize,
    small: bool,
) -> (Call, Box<dyn Fn(&[u64]) -> [bool; 2]>) {
    let mut c: Vec<f64> = (0..len)
        .map(|_| match tiny {
            true if r.chance(50) => r.tiny(),
            true => r.near(-1022, 20),
            false => r.near(-3, 20),
        })
        .collect();
    let mut t = vec![1.0, x];
    while t.len() < len {
        t.push(2.0 * x * t[t.len() - 1] - t[t.len() - 2]);
    }
    if small {
        c[0] = -c[1..].iter().zip(&t[1..]).map(|(c, t)| c * t).sum::<f64>();
    }
    let sum = dot_of(&c, &t[..len]);
    let shown = c.clone();
    (
        Box::new(move || {
            let (value, bound) = comp_clenshaw(&c, x);
            vec![value.to_bits(), bound.to_bits()]
        }),
        Box::new(move |e| {
            let [value, bound] = [f64::from_bits(e[0]), f64::from_bits(e[1])];
            show(|| format!("x = {x}, {len} coefficients, {value:e} +- {bound:e}: {shown:e?}"));
            let error = sum.clone().with(-value);
            [bound.is_finite(), !error.is_in(-bound, bound)]
        }),
    )
}

fn radii(r: &mut Rng, tiny: bool, all: bool) -> (Call, Box<dyn Fn(&[u64]) -> [bool; 2]>) {
    let p = std::rc::Rc::new(Pencil::new(r, tiny, all));
    let q = p.clone();
    let iterations = r.below(4);
    (
        Box::new(move || p.refined(iterations, all)),
        Box::new(move |all| {
            show(|| {
                let all: Vec<f64> = all.iter().map(|&x| f64::from_bits(x)).collect();
                format!("{q:?}, {iterations} iterations, eigenvalues, Weyl, Kato-Temple {all:?}")
            });
            [!all.is_empty(), !all.is_empty() && q.is_wrong(all)]
        }),
    )
}

/// `K = D + M M^T` with small integers, `B = K X` and an approximation of `X`.
struct Posterior {
    n: usize,
    q: usize,
    k: Vec<f64>,
    d: Vec<f64>,
    b: Vec<f64>,
    x: Vec<f64>,
    near: Vec<f64>,
    kss: Vec<f64>,
}

impl Posterior {
    fn new(r: &mut Rng, tiny: bool) -> Self {
        let n = 1 + r.below(6);
        let q = 1 + r.below(3);
        let d: Vec<f64> = (0..n).map(|_| (1 + r.below(3)) as f64).collect();
        let m: Vec<f64> = (0..n * n).map(|_| r.below(5) as f64 - 2.0).collect();
        let mut k = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                k[i * n + j] = (0..n).map(|t| m[i * n + t] * m[j * n + t]).sum();
            }
            k[i * n + i] += d[i];
        }
        // `B` is exact, as its entries are small integers times a power of two.
        let scale = if tiny {
            two(-512 - r.below(24) as i32)
        } else {
            1.0
        };
        let columns = q + 1;
        let x: Vec<f64> = (0..n * columns)
            .map(|_| (r.below(2001) as f64 - 1000.0) * scale)
            .collect();
        let mut b = vec![0.0; n * columns];
        for i in 0..n {
            for c in 0..columns {
                b[i * columns + c] = (0..n).map(|t| k[i * n + t] * x[t * columns + c]).sum();
            }
        }
        let error = [0.0, 1e-15, 1e-9, 1e-4][r.below(4)];
        let near = x
            .iter()
            .map(|x| x * (1.0 + error * (r.below(2001) as f64 / 1000.0 - 1.0)))
            .collect();
        let kss = (0..q)
            .map(|_| r.near(0, 6).abs() * scale * scale * 1e6)
            .collect();
        Self {
            n,
            q,
            k,
            d,
            b,
            x,
            near,
            kss,
        }
    }
    /// Checks `[center, half width, lowest variance, highest variance]` for each query.
    fn is_wrong(&self, all: &[u64]) -> bool {
        let columns = self.q + 1;
        let column = |x: &[f64], c: usize| -> Vec<f64> {
            x.iter().skip(c).step_by(columns).copied().collect()
        };
        (0..self.q).any(|j| {
            let [center, half, lo, hi] = [0, 1, 2, 3].map(|i| f64::from_bits(all[4 * j + i]));
            if half == f64::INFINITY {
                return false;
            }
            let mean = dot_of(&column(&self.b, 0), &column(&self.x, j + 1));
            let below = mean.clone().with(-center).with(half).sign() < 0;
            let above = mean.with(-center).with(-half).sign() > 0;
            let mut variance = Exact::new().with(self.kss[j]);
            for (&b, &x) in column(&self.b, j + 1).iter().zip(&column(&self.x, j + 1)) {
                variance.product(b, x, true);
            }
            below || above || !variance.is_in(lo, hi)
        })
    }
}

fn bounds_of(x: &GoalCertResult) -> Vec<u64> {
    (0..x.num_queries)
        .flat_map(|j| {
            [
                x.mean_center[j],
                x.mean_half_width[j],
                x.var_lo[j],
                x.var_hi[j],
            ]
        })
        .map(f64::to_bits)
        .collect()
}

fn claims() -> Vec<(&'static str, Claim)> {
    vec![
        ("Interval + Interval", |r, tiny| {
            interval_claim(
                r,
                tiny,
                |a, b| Interval::point(a) + Interval::point(b),
                |a, b, lo, hi| Exact::new().with(a).with(b).is_in(lo, hi),
            )
        }),
        ("Interval - Interval", |r, tiny| {
            interval_claim(
                r,
                tiny,
                |a, b| Interval::point(a) - Interval::point(b),
                |a, b, lo, hi| Exact::new().with(a).with(-b).is_in(lo, hi),
            )
        }),
        ("Interval * Interval", |r, tiny| {
            if tiny {
                let (x, y) = factors(r, true, 1);
                let (a, b) = (x[0], y[0]);
                return (
                    Box::new(move || {
                        let x = Interval::point(a) * Interval::point(b);
                        vec![x.lo.to_bits(), x.hi.to_bits()]
                    }),
                    Box::new(move |x| {
                        let [lo, hi] = [f64::from_bits(x[0]), f64::from_bits(x[1])];
                        [true, !dot_of(&[a], &[b]).is_in(lo, hi)]
                    }),
                );
            }
            interval_claim(
                r,
                tiny,
                |a, b| Interval::point(a) * Interval::point(b),
                |a, b, lo, hi| dot_of(&[a], &[b]).is_in(lo, hi),
            )
        }),
        ("Interval / number", |r, tiny| {
            interval_claim(
                r,
                tiny,
                |a, b| Interval::point(a).div_scalar(b),
                // `lo <= a / b` is `lo b <= a` for a positive `b`.
                |a, b, lo, hi| {
                    let compare = |end: f64| {
                        let mut x = Exact::new().with(a);
                        x.product(end, b, true);
                        x.sign() * if b > 0.0 { 1 } else { -1 }
                    };
                    (lo.is_infinite() || compare(lo) >= 0) && (hi.is_infinite() || compare(hi) <= 0)
                },
            )
        }),
        ("Interval::square", |r, tiny| {
            let x = if tiny {
                r.near(-520, 12)
            } else {
                r.near(-3, 6)
            };
            (
                Box::new(move || {
                    let x = Interval::point(x).square();
                    vec![x.lo.to_bits(), x.hi.to_bits()]
                }),
                Box::new(move |y| {
                    let [lo, hi] = [f64::from_bits(y[0]), f64::from_bits(y[1])];
                    [true, !dot_of(&[x], &[x]).is_in(lo, hi)]
                }),
            )
        }),
        ("Interval::inflate", |r, tiny| {
            interval_claim(
                r,
                tiny,
                |a, b| Interval::point(a).inflate(b),
                |a, b, lo, hi| {
                    Exact::new().with(a).with(-b.abs()).at_least(lo)
                        && Exact::new().with(a).with(b.abs()).at_most(hi)
                },
            )
        }),
        ("Interval::dot_enclosure", |r, tiny| {
            let len = 1 + r.below(12);
            let (x, y) = factors(r, tiny, len);
            let (a, b) = (x.clone(), y.clone());
            (
                Box::new(move || {
                    let x = Interval::dot_enclosure(&a, &b);
                    vec![x.lo.to_bits(), x.hi.to_bits()]
                }),
                Box::new(move |e| {
                    let [lo, hi] = [f64::from_bits(e[0]), f64::from_bits(e[1])];
                    [true, !dot_of(&x, &y).is_in(lo, hi)]
                }),
            )
        }),
        ("ozaki2_dot", |r, tiny| {
            let len = 1 + r.below(40);
            let (x, y) = factors(r, tiny, len);
            let (a, b) = (x.clone(), y.clone());
            (
                Box::new(move || {
                    let (value, bound, _) = ozaki2_dot(&a, &b, OzakiMode::Certified);
                    vec![value.to_bits(), bound.unwrap().to_bits()]
                }),
                Box::new(move |e| {
                    let [value, bound] = [f64::from_bits(e[0]), f64::from_bits(e[1])];
                    let error = dot_of(&x, &y).with(-value);
                    [bound.is_finite(), !error.is_in(-bound, bound)]
                }),
            )
        }),
        ("ozaki2_gemm", |r, tiny| {
            let [m, k, n] = SHAPES[r.below(8)];
            let from = if tiny { -516 } else { -3 };
            let a: Vec<f64> = (0..m * k).map(|_| r.near(from, 8)).collect();
            let b: Vec<f64> = (0..k * n).map(|_| r.near(from, 8)).collect();
            let (c, d) = (a.clone(), b.clone());
            (
                Box::new(move || {
                    let x = ozaki2_gemm(&a, &b, m, k, n, OzakiMode::Certified);
                    let mut all = bits(&x.value);
                    all.extend(bits(&x.abs_bound.unwrap()));
                    all
                }),
                Box::new(move |all| {
                    let (values, limits) = all.split_at(m * n);
                    let wrong = (0..m * n).any(|i| {
                        let column: Vec<f64> = d[i % n..].iter().step_by(n).copied().collect();
                        let [value, bound] = [values[i], limits[i]].map(f64::from_bits);
                        let error = dot_of(&c[i / n * k..][..k], &column).with(-value);
                        !error.is_in(-bound, bound)
                    });
                    [true, wrong]
                }),
            )
        }),
        ("goal_cert_gp_posterior", |r, tiny| {
            let p = std::rc::Rc::new(Posterior::new(r, tiny));
            let q = p.clone();
            (
                Box::new(move || {
                    let x = goal_cert_gp_posterior(&p.k, &p.b, &p.near, &p.d, &p.kss, p.n, p.q + 1);
                    x.map_or(Vec::new(), |x| bounds_of(&x))
                }),
                Box::new(move |all| [!all.is_empty(), !all.is_empty() && q.is_wrong(all)]),
            )
        }),
        ("goal_cert_pcg_refine", |r, tiny| {
            let p = std::rc::Rc::new(Posterior::new(r, tiny));
            let q = p.clone();
            let factor = SpdFactor::factor(&p.k[..], p.n, StorageOrder::RowMajor).unwrap();
            let l = factor.lower(StorageOrder::RowMajor);
            let scale = p.kss[0] * 1e-9;
            (
                Box::new(move || {
                    let (n, m) = (p.n, p.q + 1);
                    let x =
                        goal_cert_pcg_refine(&p.k, &p.d, &l, &p.b, &p.kss, scale, scale, 8, n, m);
                    x.map_or(Vec::new(), |x| bounds_of(&x.bounds))
                }),
                Box::new(move |all| [!all.is_empty(), !all.is_empty() && q.is_wrong(all)]),
            )
        }),
        ("sym_gev_subset_refine, radii", |r, tiny| {
            radii(r, tiny, false)
        }),
        ("ogita_aishima_sygev_refine, radii", |r, tiny| {
            radii(r, tiny, true)
        }),
        ("comp_clenshaw", |r, tiny| {
            let x = [0.0, 0.5, 1.0, -1.0, 2.0, -3.0][r.below(6)];
            let len = 2 + r.below(12);
            clenshaw(r, tiny, x, len, false)
        }),
        ("comp_clenshaw, small value", |r, tiny| {
            let x = [0.0, 0.5, 1.0, -1.0, 2.0, -3.0][r.below(6)];
            let len = 2 + r.below(12);
            clenshaw(r, tiny, x, len, true)
        }),
        ("comp_clenshaw, long, small value", |r, tiny| {
            let x = [0.5, -0.5, 1.0, -1.0][r.below(4)];
            let len = 20 + r.below(400);
            clenshaw(r, tiny, x, len, true)
        }),
        ("proves_positive_definite, singular", |r, tiny| {
            // `M M^T` has no inverse, because `M` has one column less than rows.
            let n = 2 + r.below(6);
            let m: Vec<f64> = (0..n * (n - 1))
                .map(|_| r.below(41) as f64 - 20.0)
                .collect();
            let scale = if tiny {
                two(-1022 - r.below(12) as i32)
            } else {
                1.0
            };
            let mut a = vec![0.0; n * n];
            for i in 0..n {
                for j in 0..n {
                    let x: f64 = (0..n - 1)
                        .map(|t| m[i * (n - 1) + t] * m[j * (n - 1) + t])
                        .sum();
                    a[i * n + j] = x * scale;
                }
            }
            (
                Box::new(move || {
                    let x = proves_positive_definite(&a[..], n, StorageOrder::RowMajor, 0.0);
                    vec![x.unwrap() as u64]
                }),
                Box::new(|x| [true, x[0] == 1]),
            )
        }),
        ("proves_positive_definite, indefinite", |r, tiny| {
            // Two by two with a shift that makes it indefinite, or three by three where all pairs
            // of rows are fine and the three together are not.
            let scale = if tiny { f64::MIN_POSITIVE } else { 1.0 };
            let of = move |x: f64| x * scale;
            let (n, a, shift) = if r.chance(50) {
                let diagonal = 1.0 + r.below(500) as f64 / 1024.0;
                let off = 1.0 + r.below(400) as f64 / 1024.0;
                // `diagonal + shift` is below `off`.
                let shift = -(diagonal - off).max(0.0) - (1 + r.below(100)) as f64 / 1024.0;
                (2, vec![diagonal, off, off, diagonal], shift)
            } else {
                let x = 0.51 + r.below(400) as f64 / 1024.0;
                (3, vec![1.0, x, x, x, 1.0, -x, x, -x, 1.0], 0.0)
            };
            let (a, shift): (Vec<f64>, f64) = (a.into_iter().map(of).collect(), of(shift));
            (
                Box::new(move || {
                    let x = proves_positive_definite(&a[..], n, StorageOrder::RowMajor, shift);
                    vec![x.unwrap() as u64]
                }),
                Box::new(|x| [true, x[0] == 1]),
            )
        }),
    ]
}

/// Whether the checks print the numbers of a false statement.
static SHOW: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn show(text: impl FnOnce() -> String) {
    if SHOW.load(std::sync::atomic::Ordering::Relaxed) {
        println!("    {}", text());
    }
}

fn bounds(seed: u64, rounds: usize) {
    println!("False statements per million, among the calls that made one");
    print!("{:<38} {:<8} {:>10}", "function", "numbers", "default");
    for (env, _) in register::ENVS {
        print!(" {env:>10}");
    }
    println!();
    for (name, claim) in claims() {
        for tiny in [false, true] {
            let mut r = Rng(seed);
            let mut wrong = vec![0_usize; register::ENVS.len() + 1];
            let mut said = wrong.clone();
            let mut first = String::new();
            for round in 0..rounds {
                let (call, check) = claim(&mut r, tiny);
                let default = [("default", register::DEFAULT)];
                for (i, &(env, control)) in default.iter().chain(register::ENVS).enumerate() {
                    let (got, _) = run_in(control, &*call);
                    let [spoke, false_] = check(&got);
                    said[i] += spoke as usize;
                    wrong[i] += false_ as usize;
                    if false_ && i == 0 && wrong[0] == 1 {
                        SHOW.store(true, std::sync::atomic::Ordering::Relaxed);
                        check(&got);
                        SHOW.store(false, std::sync::atomic::Ordering::Relaxed);
                    }
                    if false_ && first.is_empty() {
                        let shown: Vec<String> = got
                            .iter()
                            .take(4)
                            .map(|&x| format!("{:e}", f64::from_bits(x)))
                            .collect();
                        first = format!("first in {env}, round {round}: {}", shown.join(" "));
                    }
                }
            }
            print!("{name:<38} {:<8}", if tiny { "tiny" } else { "usual" });
            for (wrong, said) in wrong.iter().zip(&said) {
                print!(" {:>10.0}", 1e6 * *wrong as f64 / (*said).max(1) as f64);
            }
            println!("  {first}");
        }
    }
}

// ------------------------------------------------------------ threads of the pool

fn digest(all: &[u64]) -> u64 {
    all.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &x| {
        (hash ^ x)
            .wrapping_mul(0x0000_0100_0000_01b3)
            .rotate_left(23)
    })
}

/// Starts the pool in the environment with this name, and prints what the parallel functions
/// return to a thread in the default environment.
fn pool(name: &str) {
    let control = match name {
        "default" => register::DEFAULT,
        _ => {
            register::ENVS
                .iter()
                .find(|x| x.0 == name)
                .expect("an environment")
                .1
        }
    };
    run_in(control, &|| vec![rayon_threads() as u64]);
    let mut r = Rng(11);
    let n = 1 << 20;
    let x: Vec<f64> = (0..n)
        .map(|i| if i % 2 == 0 { r.tiny() } else { r.near(-6, 6) })
        .collect();
    let y: Vec<f64> = (0..n).map(|_| r.near(-3, 6)).collect();
    let mut out = vec![0.0; n];
    macro_rules! slices {
        ($($name:ident),*) => {$(
            $name(&x, &mut out);
            println!("{:<34} {:#018x}", stringify!($name), digest(&bits(&out)));
        )*};
    }
    slices!(
        expm1_certified_slice_parallel,
        ln1p_certified_slice_parallel,
        atan_certified_slice_parallel,
        asin_certified_slice_parallel,
        acos_certified_slice_parallel,
        erf_certified_slice_parallel,
        erfc_certified_slice_parallel
    );
    atan2_certified_slice_parallel(&x, &y, &mut out);
    println!(
        "{:<34} {:#018x}",
        "atan2_certified_slice_parallel",
        digest(&bits(&out))
    );
    let (a, b, c) = fused_norm_dot_parallel(&x, &y);
    println!(
        "{:<34} {:#018x}",
        "fused_norm_dot_parallel",
        digest(&bits(&[a, b, c]))
    );
    let mut rows = vec![0.0; n / 64];
    dot2_rows(&x, &y, n / 64, 64, &mut rows);
    println!("{:<34} {:#018x}", "dot2_rows", digest(&bits(&rows)));
    println!(
        "{:<34} {:#018x}",
        "norm2_plain_par",
        digest(&bits(&[norm2_plain_par(&x, 1024)]))
    );
    println!(
        "{:<34} {:#018x}",
        "dot_plain_par",
        digest(&bits(&[dot_plain_par(&x, &y, 1024)]))
    );
    let (m, k, l) = (200, 200, 200);
    let tiny: Vec<f64> = (0..m * k).map(|_| r.near(-516, 8)).collect();
    let mut product = vec![0.0; m * l];
    gemm_dot2(&tiny, &tiny, m, k, l, &mut product);
    println!("{:<34} {:#018x}", "gemm_dot2", digest(&bits(&product)));
    let certified = ozaki2_gemm(&tiny, &tiny, m, k, l, OzakiMode::Certified);
    println!(
        "{:<34} {:#018x}",
        "ozaki2_gemm, values",
        digest(&bits(&certified.value))
    );
    println!(
        "{:<34} {:#018x}",
        "ozaki2_gemm, bounds",
        digest(&bits(&certified.abs_bound.unwrap()))
    );
    let exact = exact_gemm_dispatch(&tiny, &tiny, m, k, l, ExactGemmSelect::Auto).unwrap();
    println!("{:<34} {:#018x}", "exact_gemm", digest(&bits(&exact)));
    println!("{:<34} {:#018x}", "repro_sum", repro_sum(&x).to_bits());
    let wide: Vec<Binary128> = (0..1 << 17)
        .map(|_| {
            let (low, high) = wide_number(&mut r).to_bits();
            Binary128::from_bits(
                low,
                high & !(0x7fff << 48) | (16383 - 500 + r.below(9) as u64) << 48,
            )
        })
        .collect();
    let mut other = vec![Binary128::ZERO; wide.len()];
    for arith in [0, 1, 2] {
        let opts = Binary128Opts {
            arith,
            threads: 8,
            share: 16,
            ..Default::default()
        };
        binary128::mul_slice(&wide, &wide, &mut other, opts).unwrap();
        println!(
            "{:<34} {:#018x}",
            format!("binary128::mul_slice, arith {arith}"),
            digest(&pairs(&other))
        );
        binary128::sqrt_slice(&wide, &mut other, opts).unwrap();
        println!(
            "{:<34} {:#018x}",
            format!("binary128::sqrt_slice, arith {arith}"),
            digest(&pairs(&other))
        );
    }
}

// ------------------------------------------------------------------ what it costs

#[cfg(target_arch = "x86_64")]
mod time {
    use super::*;
    use std::arch::asm;
    use std::time::Instant;

    #[inline(always)]
    fn register_is_default() -> bool {
        let mut c = 0_u32;
        unsafe { asm!("stmxcsr [{}]", in(reg) &raw mut c, options(nostack, preserves_flags)) };
        c & !0x3f == 0x1f80
    }

    #[repr(align(16))]
    #[allow(dead_code)]
    struct Four([u32; 4]);
    /// The sums of these pairs of binary32 numbers are different ones if the thread rounds up, if
    /// it rounds down or towards zero, if it takes a subnormal operand for zero, and if it takes a
    /// subnormal result for zero.
    static LEFT: Four = Four([0x3f80_0000, 0x3f80_0000, 0x0000_0001, 0x0080_0001]);
    static RIGHT: Four = Four([0x3280_0000, 0x33c0_0000, 0x0080_0000, 0x8080_0000]);
    static SUMS: Four = Four([0x3f80_0000, 0x3f80_0001, 0x0080_0001, 0x0000_0001]);

    #[inline(always)]
    fn sums_are_default() -> bool {
        let same: u32;
        unsafe {
            asm!(
                "movaps {x}, [{left}]",
                "addps {x}, [{right}]",
                "pcmpeqd {x}, [{sums}]",
                "movmskps {same:e}, {x}",
                x = out(xmm_reg) _,
                left = in(reg) &raw const LEFT,
                right = in(reg) &raw const RIGHT,
                sums = in(reg) &raw const SUMS,
                same = out(reg) same,
                options(nostack, readonly)
            );
        }
        same == 15
    }

    #[cold]
    #[inline(never)]
    fn elsewhere() -> f64 {
        f64::NAN
    }

    macro_rules! variants {
        ($($f:ident $from:literal $to:literal),*) => {
            vec![$({
                #[inline(never)]
                fn plain(x: f64) -> f64 { $f(x) }
                #[inline(never)]
                fn register(x: f64) -> f64 {
                    if register_is_default() { $f(x) } else { elsewhere() }
                }
                #[inline(never)]
                fn sums(x: f64) -> f64 {
                    if sums_are_default() { $f(x) } else { elsewhere() }
                }
                (stringify!($f), [plain as fn(f64) -> f64, register, sums], $from as f64, $to as f64)
            }),*]
        };
    }

    fn nothing(x: f64) -> f64 {
        x
    }

    pub fn main() {
        for &(env, control) in register::ENVS {
            let (got, _) = run_in(control, &|| vec![sums_are_default() as u64]);
            println!("the four sums notice {env}: {}", got[0] == 0);
        }
        println!("and take the default for it: {}", !sums_are_default());
        let functions = variants![
            nothing 0 1, ln_certified 1e-3 1e3, exp_certified -5 5, ln1p_certified 0 5,
            erfc_certified -4 5, atan_certified -10 10, expm1_certified -5 5, sinpi_certified -5 5,
            lambert_w0_certified 0 50, normal_quantile_certified 1e-9 1, ln_gamma_certified 1 50
        ];
        println!(
            "ns per call: independent calls, then a chain of calls; plain, stmxcsr, four sums"
        );
        for (name, f, from, to) in functions {
            let mut r = Rng(3);
            let xs: Vec<f64> = (0..2048)
                .map(|_| from + (to - from) * ((r.next() >> 11) as f64 * two(-53)))
                .collect();
            let mut times = [[(); 3]; 2].map(|t| t.map(|()| Vec::new()));
            for _ in 0..61 {
                for (i, f) in f.iter().enumerate() {
                    let f = black_box(*f);
                    for chain in 0..2 {
                        let start = Instant::now();
                        let mut sum = 0.0;
                        for _ in 0..20 {
                            if chain == 0 {
                                for &x in &xs {
                                    sum += f(x);
                                }
                            } else {
                                for &x in &xs {
                                    // The argument waits for the last result.
                                    sum = f(x + sum * 0.0);
                                }
                            }
                        }
                        black_box(sum);
                        let ns = start.elapsed().as_nanos() as f64 / (20.0 * xs.len() as f64);
                        times[chain][i].push(ns);
                    }
                }
            }
            print!("{name:<28}");
            for t in &mut times {
                for t in t {
                    t.sort_by(f64::total_cmp);
                    print!(" {:>8.2}", t[t.len() / 2]);
                }
                print!("   |");
            }
            println!();
        }
    }
}

/// Median of the nanoseconds for a call of `f`.
fn nanoseconds(f: &dyn Fn() -> u64) -> f64 {
    let mut times: Vec<f64> = (0..41)
        .map(|_| {
            let start = std::time::Instant::now();
            for _ in 0..2000 {
                black_box(f());
            }
            start.elapsed().as_nanos() as f64 / 2000.0
        })
        .collect();
    times.sort_by(f64::total_cmp);
    times[times.len() / 2]
}

/// Short calls of functions that have a guard or another conversion now.
fn short() {
    let mut r = Rng(4);
    println!("ns per call, by the number of elements");
    print!("{:<34}", "function");
    for n in [1, 2, 4, 8, 64, 1024] {
        print!(" {n:>9}");
    }
    println!();
    let small: Vec<u16> = (0..1024).map(|_| f64_to_bf16(r.near(-4, 8))).collect();
    let single: Vec<f32> = (0..1024).map(|_| r.near(-4, 8) as f32).collect();
    let x: Vec<f64> = (0..1024).map(|_| r.near(-4, 8)).collect();
    let wide: Vec<Binary128> = x.iter().map(|&x| Binary128::from_f64(x)).collect();
    let out = std::cell::RefCell::new(vec![Binary128::ZERO; 1024]);
    let opts = |arith: u32| Binary128Opts {
        arith,
        ..Default::default()
    };
    let functions: Vec<(&str, Box<dyn Fn(usize) -> u64>)> = vec![
        (
            "repro_sum_bf16",
            Box::new(|n| repro_sum_bf16(&small[..n]).to_bits()),
        ),
        (
            "sum_bf16_certified",
            Box::new(|n| sum_bf16_certified(&small[..n]).to_bits()),
        ),
        (
            "dot_bf16_certified",
            Box::new(|n| dot_bf16_certified(&small[..n], &small[1024 - n..]).to_bits()),
        ),
        (
            "bf16_to_f64, each number",
            Box::new(|n| {
                small[..n]
                    .iter()
                    .map(|&x| bf16_to_f64(x).to_bits())
                    .fold(0, |a, b| a ^ b)
            }),
        ),
        (
            "Binary128::from_bf16, each",
            Box::new(|n| {
                small[..n]
                    .iter()
                    .map(|&x| Binary128::from_bf16(x).to_bits().1)
                    .fold(0, |a, b| a ^ b)
            }),
        ),
        (
            "Binary128::from_f32, each",
            Box::new(|n| {
                single[..n]
                    .iter()
                    .map(|&x| Binary128::from_f32(x).to_bits().1)
                    .fold(0, |a, b| a ^ b)
            }),
        ),
        (
            "exact_sum_f64",
            Box::new(|n| exact_sum_f64(&x[..n]).to_bits()),
        ),
        (
            "Interval::dot_enclosure",
            Box::new(|n| {
                Interval::dot_enclosure(&x[..n], &x[1024 - n..])
                    .hi
                    .to_bits()
            }),
        ),
        (
            "binary128::sum",
            Box::new(|n| binary128::sum(&wide[..n], opts(0)).to_bits().0),
        ),
        (
            "binary128::sum, approximate",
            Box::new(|n| binary128::sum(&wide[..n], opts(1)).to_bits().0),
        ),
        (
            "binary128::dot",
            Box::new(|n| {
                binary128::dot(&wide[..n], &wide[1024 - n..], opts(0))
                    .to_bits()
                    .0
            }),
        ),
        (
            "binary128::add_slice",
            Box::new(|n| {
                let mut out = out.borrow_mut();
                binary128::add_slice(&wide[..n], &wide[1024 - n..], &mut out[..n], opts(0))
                    .unwrap();
                out[0].to_bits().0
            }),
        ),
        (
            "binary128::mul_slice, approximate",
            Box::new(|n| {
                let mut out = out.borrow_mut();
                binary128::mul_slice(&wide[..n], &wide[1024 - n..], &mut out[..n], opts(1))
                    .unwrap();
                out[0].to_bits().0
            }),
        ),
    ];
    for (name, f) in &functions {
        print!("{name:<34}");
        for n in [1, 2, 4, 8, 64, 1024] {
            print!(" {:>9.2}", nanoseconds(&|| f(black_box(n))));
        }
        println!();
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (seed, rounds) = (number_or(&args, 2, 1), number_or(&args, 3, 200) as usize);
    match args.get(1).map_or("", |x| x) {
        "exact" => {
            let _ = rayon_threads();
            let fine = exact(seed, rounds);
            println!(
                "exact functions: {}",
                if fine { "the same bits" } else { "OTHER BITS" }
            );
        }
        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
        "traps" => traps::main(seed, rounds),
        "scalars" => scalars(seed, rounds),
        "bounds" => bounds(seed, rounds),
        "pool" => pool(&args[2]),
        #[cfg(target_arch = "x86_64")]
        "time" => time::main(),
        "short" => short(),
        _ => panic!("exact, traps, scalars, bounds, pool, time or short"),
    }
}

fn number_or(args: &[String], i: usize, other: u64) -> u64 {
    args.get(i).and_then(|x| x.parse().ok()).unwrap_or(other)
}
