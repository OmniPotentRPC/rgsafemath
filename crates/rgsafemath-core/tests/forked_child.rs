// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! A child of `fork` has the memory of the pool, but none of its threads. Every loop that threads
//! share has to return there too, with the same bits.

#![cfg(all(feature = "par", target_os = "linux"))]

use rgsafemath_core::*;

unsafe extern "C" {
    fn fork() -> i32;
    fn alarm(seconds: u32) -> u32;
    fn waitpid(pid: i32, status: *mut i32, options: i32) -> i32;
    fn _exit(status: i32) -> !;
}

const M: usize = 96;
const N: usize = 200_000;

fn values(len: usize) -> Vec<f64> {
    let entry = |i: usize| ((i * 7919) % 10_007) as f64 / 10_007.0 - 0.25;
    (0..len).map(entry).collect()
}

fn filled(len: usize, fill: impl Fn(&mut [f64])) -> Vec<f64> {
    let mut out = vec![0.0; len];
    fill(&mut out);
    out
}

type Run = fn(&[f64]) -> Vec<f64>;

const LOOPS: [(&str, Run); 13] = [
    ("gemm_dot2", |x| {
        filled(M * M, |out| {
            gemm_dot2(&x[..M * M], &x[M..][..M * M], M, M, M, out)
        })
    }),
    ("gemv_dot2", |x| {
        // Fewer entries stay on the calling thread.
        let k = (1 << 22) / M + 1;
        filled(M, |out| gemv_dot2(&values(M * k), M, k, &x[..k], out))
    }),
    ("ozaki2_gemm", |x| {
        let (a, b) = (&x[..M * M], &x[M..][..M * M]);
        ozaki2_gemm(a, b, M, M, M, OzakiMode::Accurate).value
    }),
    ("residue_gemm_mod_u8", |x| {
        let bytes: Vec<u8> = x[..256 * 256].iter().map(|x| x.to_bits() as u8).collect();
        let out = residue_gemm_mod_u8(&bytes, &bytes, 256, 256, 256, 251, false);
        out.into_iter().map(f64::from).collect()
    }),
    ("centered_crt_gemm_i64", |x| {
        let whole: Vec<i64> = x[..M * M].iter().map(|x| (x * 200.0) as i64).collect();
        let out = centered_crt_gemm_i64(&whole, &whole, M, M, M, CenterMode::Zero);
        let out = out.map(|out| out.value).unwrap_or_default();
        out.into_iter().map(|x| x as f64).collect()
    }),
    ("gemm_f16_certified", |x| {
        let halves: Vec<u16> = x[..M * M].iter().map(|&x| f64_to_f16(x)).collect();
        filled(M * M, |out| {
            gemm_f16_certified(&halves, &halves, M, M, M, out)
        })
    }),
    ("dot2_rows", |x| {
        filled(N / 4, |out| dot2_rows(x, x, N / 4, 4, out))
    }),
    ("dot2_rows, long", |x| {
        filled(N / 100, |out| dot2_rows(x, x, N / 100, 100, out))
    }),
    ("sigmoid_certified_slice", |x| {
        filled(N, |out| sigmoid_certified_slice(x, out))
    }),
    ("log1mexp_slice", |x| {
        filled(N, |out| log1mexp_slice(x, out))
    }),
    ("ln1p_certified_slice_parallel", |x| {
        filled(N, |out| ln1p_certified_slice_parallel(x, out))
    }),
    ("erf_certified_slice_parallel", |x| {
        filled(N, |out| erf_certified_slice_parallel(x, out))
    }),
    ("atan2_certified_slice_parallel", |x| {
        filled(N, |out| atan2_certified_slice_parallel(x, x, out))
    }),
];

#[test]
fn a_forked_child_returns_from_every_shared_loop() {
    let x = values(N);
    let want: Vec<Vec<f64>> = LOOPS.iter().map(|(_, run)| run(&x)).collect();
    for ((name, run), want) in LOOPS.iter().zip(&want) {
        // Safety: the child runs the loop and leaves without the test harness.
        let status = unsafe {
            let child = fork();
            assert!(child >= 0, "fork failed");
            if child == 0 {
                alarm(60);
                let got = run(&x);
                let same = got
                    .iter()
                    .zip(want)
                    .all(|(a, b)| a.to_bits() == b.to_bits());
                _exit(i32::from(!same));
            }
            let mut status = 0;
            assert_eq!(waitpid(child, &raw mut status, 0), child);
            status
        };
        assert_eq!(status & 0x7f, 0, "{name} did not return in the child");
        assert_eq!(status >> 8, 0, "{name} has other bits in the child");
    }
}
