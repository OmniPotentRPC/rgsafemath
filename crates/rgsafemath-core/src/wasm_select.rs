//! Which `simd128` kernels the public wasm entries call.
//!
//! The mask is the set that beat the scalar wasm bodies on this machine.
//! The measurement test calls [`set_mask`] and prints both times. A wheel
//! build leaves the mask at [`DEFAULT`].

use core::sync::atomic::{AtomicU32, Ordering};

pub const SUM2: u32 = 1 << 0;
pub const DOT2: u32 = 1 << 1;
pub const BLUE: u32 = 1 << 2;
pub const ELEM: u32 = 1 << 3;
pub const GEMV: u32 = 1 << 4;
pub const ALL: u32 = SUM2 | DOT2 | BLUE | ELEM | GEMV;

/// Every bit beat the scalar body in one `+simd128` emscripten binary and
/// matched its bits. Ratios of simd time over scalar time were sum2 0.9485,
/// dot2 0.4936, vector blue_norm2 0.3813, exp 0.9505, erfcx 0.7726, and gemv 0.4854.
/// The paired-add blue_norm2 pass was 0.9236 of scalar, slower than the vector pass.
pub const DEFAULT: u32 = ALL;

/// The simd128 vector `blue_norm2` pass was faster than the paired-add pass.
pub const BLUE_NORM2_VECTOR: bool = true;

static MASK: AtomicU32 = AtomicU32::new(DEFAULT);

#[inline]
pub fn on(bit: u32) -> bool {
    MASK.load(Ordering::Relaxed) & bit != 0
}

#[cfg_attr(not(test), allow(dead_code))]
#[inline]
pub fn set_mask(mask: u32) {
    MASK.store(mask, Ordering::Relaxed);
}

#[cfg(all(test, feature = "std"))]
mod bench {
    use super::*;

    fn values(n: usize, seed: u64) -> Vec<f64> {
        let mut bits = seed;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            bits = bits.wrapping_mul(6364136223846793005).wrapping_add(1);
            let unit = f64::from_bits(bits >> 12 | 0x3ff0_0000_0000_0000) - 1.5;
            out.push(unit * (0.5 + (i % 7) as f64));
        }
        out
    }

    fn time_min(mut body: impl FnMut() -> f64, loops: u32) -> f64 {
        let mut sink = body();
        let mut best = f64::INFINITY;
        for _ in 0..5 {
            let start = std::time::Instant::now();
            for _ in 0..loops {
                sink += body();
            }
            let seconds = start.elapsed().as_secs_f64() / f64::from(loops);
            if seconds < best {
                best = seconds;
            }
        }
        std::hint::black_box(sink);
        best
    }

    fn mix(xs: &[f64]) -> f64 {
        let mut acc = 0u64;
        for value in xs {
            acc ^= value.to_bits();
        }
        f64::from_bits(acc)
    }

    fn bits_eq(got: f64, want: f64) -> bool {
        got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan())
    }

    #[test]
    fn wasm_simd_bench() {
        let armed = std::env::var("RGSAFEMATH_BENCH").ok().as_deref() == Some("1")
            || std::path::Path::new("/tmp/rgs-bench").is_file();
        if !armed {
            return;
        }
        let n = 1_048_576usize;
        let x = values(n, 0x1234);
        let y = values(n, 0x5678);
        set_mask(0);
        let sum_scalar = crate::eft::sum2(&x);
        let dot_scalar = crate::eft::dot2(&x, &y);
        let blue_scalar = crate::siam::blue_norm2_pass_scalar(&x);
        let mut exp_scalar = vec![0.0; 65_536];
        let exp_x: Vec<f64> = (0..65_536)
            .map(|i| -8.0 + 16.0 * (i as f64) / 65535.0)
            .collect();
        crate::elem::exp_certified_slice(&exp_x, &mut exp_scalar);
        let mut erfcx_scalar = vec![0.0; 50_000];
        let erfcx_x: Vec<f64> = (0..50_000)
            .map(|i| -1.0 + 5.0 * (i as f64) / 49999.0)
            .collect();
        crate::special::erfcx_certified_slice(&erfcx_x, &mut erfcx_scalar);
        let m = 2048usize;
        let k = 256usize;
        let mut a_cm = vec![0.0; m * k];
        for (i, slot) in a_cm.iter_mut().enumerate() {
            *slot = x[i % n];
        }
        let xv = &y[..k];
        let mut gemv_scalar = vec![0.0; m];
        crate::eft::gemv_dot2_colmajor(&a_cm, m, k, xv, &mut gemv_scalar);

        set_mask(ALL);
        let sum_simd = crate::eft::sum2(&x);
        let dot_simd = crate::eft::dot2(&x, &y);
        let blue_vector = unsafe { crate::simd_wasm::blue_norm2_pass_simd128(&x) };
        let blue_paired = crate::siam::blue_norm2_pass_simd128(&x);
        let mut exp_simd = vec![0.0; exp_x.len()];
        crate::elem::exp_certified_slice(&exp_x, &mut exp_simd);
        let mut erfcx_simd = vec![0.0; erfcx_x.len()];
        crate::special::erfcx_certified_slice(&erfcx_x, &mut erfcx_simd);
        let mut gemv_simd = vec![0.0; m];
        crate::eft::gemv_dot2_colmajor(&a_cm, m, k, xv, &mut gemv_simd);

        assert!(bits_eq(sum_simd, sum_scalar), "sum2 bits");
        assert!(bits_eq(dot_simd, dot_scalar), "dot2 bits");
        assert!(bits_eq(blue_paired.0, blue_scalar.0), "paired blue max");
        assert!(
            bits_eq(blue_paired.1.value(), blue_scalar.1.value()),
            "paired blue sum"
        );
        assert!(bits_eq(blue_vector.0, blue_scalar.0), "vector blue max");
        assert!(
            bits_eq(blue_vector.1.value(), blue_scalar.1.value()),
            "vector blue sum"
        );
        assert!(
            exp_simd
                .iter()
                .zip(&exp_scalar)
                .all(|(a, b)| bits_eq(*a, *b))
        );
        assert!(
            erfcx_simd
                .iter()
                .zip(&erfcx_scalar)
                .all(|(a, b)| bits_eq(*a, *b))
        );
        assert!(
            gemv_simd
                .iter()
                .zip(&gemv_scalar)
                .all(|(a, b)| bits_eq(*a, *b))
        );

        let mut exp_out = vec![0.0; exp_x.len()];
        let mut erfcx_out = vec![0.0; erfcx_x.len()];
        let mut gemv_out = vec![0.0; m];
        set_mask(0);
        let sum_s = time_min(|| crate::eft::sum2(std::hint::black_box(&x)), 3);
        let dot_s = time_min(
            || crate::eft::dot2(std::hint::black_box(&x), std::hint::black_box(&y)),
            1,
        );
        let blue_s = time_min(
            || {
                let got = crate::siam::blue_norm2_pass_scalar(std::hint::black_box(&x));
                got.0 + got.1.value()
            },
            1,
        );
        let exp_s = time_min(
            || {
                crate::elem::exp_certified_slice(std::hint::black_box(&exp_x), &mut exp_out);
                mix(&exp_out)
            },
            1,
        );
        let erfcx_s = time_min(
            || {
                crate::special::erfcx_certified_slice(
                    std::hint::black_box(&erfcx_x),
                    &mut erfcx_out,
                );
                mix(&erfcx_out)
            },
            1,
        );
        let gemv_s = time_min(
            || {
                crate::eft::gemv_dot2_colmajor(
                    std::hint::black_box(&a_cm),
                    m,
                    k,
                    std::hint::black_box(xv),
                    &mut gemv_out,
                );
                mix(&gemv_out)
            },
            1,
        );
        let blue_paired_s = time_min(
            || {
                let got = crate::siam::blue_norm2_pass_simd128(std::hint::black_box(&x));
                got.0 + got.1.value()
            },
            1,
        );

        set_mask(SUM2);
        let sum_v = time_min(|| crate::eft::sum2(std::hint::black_box(&x)), 3);
        set_mask(DOT2);
        let dot_v = time_min(
            || crate::eft::dot2(std::hint::black_box(&x), std::hint::black_box(&y)),
            1,
        );
        set_mask(0);
        let blue_vector_s = time_min(
            || {
                let got =
                    unsafe { crate::simd_wasm::blue_norm2_pass_simd128(std::hint::black_box(&x)) };
                got.0 + got.1.value()
            },
            1,
        );
        set_mask(ELEM);
        let exp_v = time_min(
            || {
                crate::elem::exp_certified_slice(std::hint::black_box(&exp_x), &mut exp_out);
                mix(&exp_out)
            },
            1,
        );
        let erfcx_v = time_min(
            || {
                crate::special::erfcx_certified_slice(
                    std::hint::black_box(&erfcx_x),
                    &mut erfcx_out,
                );
                mix(&erfcx_out)
            },
            1,
        );
        set_mask(GEMV);
        let gemv_v = time_min(
            || {
                crate::eft::gemv_dot2_colmajor(
                    std::hint::black_box(&a_cm),
                    m,
                    k,
                    std::hint::black_box(xv),
                    &mut gemv_out,
                );
                mix(&gemv_out)
            },
            1,
        );

        println!(
            "BENCH sum2 n={n} scalar={sum_s:.6e} simd={sum_v:.6e} ratio={:.4} bits=1",
            sum_v / sum_s
        );
        println!(
            "BENCH dot2 n={n} scalar={dot_s:.6e} simd={dot_v:.6e} ratio={:.4} bits=1",
            dot_v / dot_s
        );
        println!(
            "BENCH blue_paired n={n} scalar={blue_s:.6e} simd={blue_paired_s:.6e} ratio={:.4}",
            blue_paired_s / blue_s
        );
        println!(
            "BENCH blue_vector n={n} scalar={blue_s:.6e} \
             simd={blue_vector_s:.6e} ratio={:.4} bits=1",
            blue_vector_s / blue_s
        );
        println!(
            "BENCH exp n={} scalar={exp_s:.6e} simd={exp_v:.6e} ratio={:.4} bits=1",
            exp_x.len(),
            exp_v / exp_s
        );
        println!(
            "BENCH erfcx n={} scalar={erfcx_s:.6e} simd={erfcx_v:.6e} ratio={:.4} bits=1",
            erfcx_x.len(),
            erfcx_v / erfcx_s
        );
        println!(
            "BENCH gemv m={m} k={k} scalar={gemv_s:.6e} simd={gemv_v:.6e} ratio={:.4} bits=1",
            gemv_v / gemv_s
        );
        let _ = (blue_paired, blue_vector);
    }
}
