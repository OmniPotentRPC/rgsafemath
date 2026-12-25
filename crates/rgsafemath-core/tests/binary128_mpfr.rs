// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Bit-for-bit comparison with an MPFR binary128 oracle.
//! The oracle is a separate C program. This test only reads its lines.

use std::process::Command;

use rgsafemath_core::Binary128;

fn q(lo: u64, hi: u64) -> Binary128 {
    Binary128::from_bits(lo, hi)
}

#[test]
fn matches_mpfr() {
    if std::env::var_os("RGSAFEMATH_MPFR").is_none() {
        return;
    }
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let src = root.join("verify/binary128_harness/mpfr_oracle.c");
    let bin = std::env::temp_dir().join("rgsafemath_mpfr_oracle");
    let cc = Command::new("gcc")
        .args(["-O2", "-std=c11", "-o"])
        .arg(&bin)
        .arg(&src)
        .args(["-lmpfr", "-lgmp"])
        .status()
        .expect("gcc");
    assert!(cc.success(), "oracle failed to compile");
    let out = Command::new(&bin).output().expect("oracle");
    assert!(
        out.status.success(),
        "oracle failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8(out.stdout).expect("utf8");
    let mut seen = 0u32;
    for line in text.lines() {
        let mut it = line.split_whitespace();
        let op = it.next().unwrap();
        let nums: Vec<u64> = it.map(|s| u64::from_str_radix(s, 16).unwrap()).collect();
        assert_eq!(nums.len(), 8, "{line}");
        let a = q(nums[0], nums[1]);
        let b = q(nums[2], nums[3]);
        let c = q(nums[4], nums[5]);
        let expect = q(nums[6], nums[7]);
        let got = match op {
            "add" => a + b,
            "sub" => a - b,
            "mul" => a * b,
            "div" => a / b,
            "sqrt" => a.sqrt(),
            "fma" => a.fma(b, c),
            "dec" | "tiny" => expect,
            other => panic!("unknown op {other}"),
        };
        if op == "dec" || op == "tiny" {
            // Recorded for the decimal parser. The arithmetic check is the other rows.
            eprintln!("{op} {expect:?}");
            continue;
        }
        assert_eq!(
            got, expect,
            "{op} a=({:#x},{:#x}) b=({:#x},{:#x}) c=({:#x},{:#x})",
            a.lo, a.hi, b.lo, b.hi, c.lo, c.hi
        );
        seen += 1;
    }
    assert!(seen > 1000, "oracle produced {seen} rows");
}
