//! Short fixed-order sums for operation libraries.
//!
//! Lane k adds the terms of index k mod 4, the tail goes to lanes 0, 1, 2,
//! and the lanes close as (l0 + l1) + (l2 + l3). On x86-64 the lanes sit in
//! SSE2 registers, so a call needs no feature test.

/// Four-lane sum of a slice in the order above.
#[inline(always)]
pub fn short_sum(x: &[f64]) -> f64 {
    let n = x.len();
    #[cfg(target_arch = "x86_64")]
    // SAFETY: SSE2 is baseline on x86-64 and every load is inside `x`.
    unsafe {
        use core::arch::x86_64::*;
        let p = x.as_ptr();
        let mut s01 = _mm_setzero_pd();
        let mut s23 = _mm_setzero_pd();
        let mut i = 0;
        while i + 4 <= n {
            s01 = _mm_add_pd(s01, _mm_loadu_pd(p.add(i)));
            s23 = _mm_add_pd(s23, _mm_loadu_pd(p.add(i + 2)));
            i += 4;
        }
        let mut l = [0.0f64; 4];
        _mm_storeu_pd(l.as_mut_ptr(), s01);
        _mm_storeu_pd(l.as_mut_ptr().add(2), s23);
        let mut k = 0;
        while i < n {
            l[k] += *p.add(i);
            i += 1;
            k += 1;
        }
        (l[0] + l[1]) + (l[2] + l[3])
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let mut l = [0.0f64; 4];
        for (i, v) in x.iter().enumerate() {
            l[i & 3] += v;
        }
        (l[0] + l[1]) + (l[2] + l[3])
    }
}

/// Sum of squared differences `sum_i |a_i - b_i|^2` in the order above,
/// lane k taking the rows of index k mod 4.
#[inline(always)]
pub fn short_sqdist(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    let n = a.len().min(b.len());
    let row = |i: usize| {
        let (x, y, z) = (a[i][0] - b[i][0], a[i][1] - b[i][1], a[i][2] - b[i][2]);
        (x * x + y * y) + z * z
    };
    let mut l = [0.0f64; 4];
    let full = n & !3;
    let mut i = 0;
    while i < full {
        for (k, lk) in l.iter_mut().enumerate() {
            *lk += row(i + k);
        }
        i += 4;
    }
    for (k, j) in (full..n).enumerate() {
        l[k] += row(j);
    }
    (l[0] + l[1]) + (l[2] + l[3])
}

#[cfg(test)]
mod tests {
    use super::{short_sqdist, short_sum};
    use alloc::vec::Vec;

    fn lanes(x: &[f64]) -> f64 {
        let mut l = [0.0f64; 4];
        let full = x.len() / 4 * 4;
        for (i, v) in x[..full].iter().enumerate() {
            l[i % 4] += v;
        }
        for (k, v) in x[full..].iter().enumerate() {
            l[k] += v;
        }
        (l[0] + l[1]) + (l[2] + l[3])
    }

    #[test]
    fn short_sum_keeps_the_four_lane_order_to_the_bit() {
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut x = Vec::new();
        for _ in 0..200 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let m = (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5;
            let e = ((s >> 3) % 40) as i32 - 20;
            x.push(m * 2f64.powi(e));
        }
        x[3] = -0.0;
        x[7] = 1e300;
        x[9] = -1e300;
        for n in 0..x.len() {
            assert_eq!(
                short_sum(&x[..n]).to_bits(),
                lanes(&x[..n]).to_bits(),
                "n={n}"
            );
        }
        assert_eq!(short_sum(&[-0.0]).to_bits(), lanes(&[-0.0]).to_bits());
        let rows: Vec<[f64; 3]> = x.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
        let (p, q) = rows.split_at(rows.len() / 2);
        for n in 0..p.len().min(q.len()) {
            let sq: Vec<f64> = (0..n)
                .map(|i| {
                    let (u, v, w) = (p[i][0] - q[i][0], p[i][1] - q[i][1], p[i][2] - q[i][2]);
                    u * u + v * v + w * w
                })
                .collect();
            let want = lanes(&sq);
            assert_eq!(
                short_sqdist(&p[..n], &q[..n]).to_bits(),
                want.to_bits(),
                "n={n}"
            );
        }
    }
}
