// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! What the library takes from its process and gives back to it: the mode in
//! `RGSAFEMATH_BLAS`, and a report on the standard error stream where the process has no
//! error routine.
//!
//! The library reads the variable once, so each value needs a process of its own. A test
//! here starts this program again with one test selected, [`child_mode`] or
//! [`child_reports`], and compares what that process prints.
//!
//! The vectors of [`child_mode`] have results that tell the modes apart:
//!
//! - The dot product has the three products `(1 + e) * (1 - e)`, `(1 - e) * (1 + e)` and
//!   `-1 * 2` with `e = 2^-30`. Each product rounds to a whole number, so rounded products
//!   add up to 0 in every order, and the exact sum is `-2^-59`.
//! - The sum has four numbers of magnitude `2^60` that cancel and four ones. A sum that
//!   first adds a one to a large number loses the one. Lanes at the distances 1, 2 and 4
//!   and a single running sum all do that, and the exact sum is 4.
//! - The sum of magnitudes has four numbers of magnitude `2^53` and the numbers 5, 1, 1
//!   and 1 at the same places, with the exact sum `2^55 + 8`. The same four orders give
//!   `2^55`.
//! - The norm has a one, forty numbers `2^-27` at the multiples of 64, and zeros. The
//!   square `2^-54` is half a unit in the last place of 1, so a partial sum that holds the
//!   one drops each of them. The exact sum of squares is `1 + 10 * 2^-52`, whose root
//!   rounds to `1 + 5 * 2^-52`.

use core::ffi::{CStr, c_char};
use std::process::{Command, Output, Stdio};

use rgsafemath_blas::{cblas, config, fortran};

/// The variable that marks a process as the child of a test here.
const CHILD: &str = "RGSAFEMATH_BLAS_TEST_CHILD";

/// The start of each line that a child prints for its test.
const MARK: &str = "probe ";

/// The line that an unknown value of the variable `value` brings.
fn unknown_mode(value: &str) -> String {
    format!(
        "rgsafemath-blas: RGSAFEMATH_BLAS={value} names no mode (plain, comp, repro); the mode \
         is plain"
    )
}

/// `2^e` for an exponent in the normal range.
fn pow2(e: i32) -> f64 {
    f64::from_bits(((1023 + e) as u64) << 52)
}

/// The operands of the dot product.
fn dot_operands() -> ([f64; 3], [f64; 3]) {
    let e = pow2(-30);
    ([1.0 + e, 1.0 - e, -1.0], [1.0 - e, 1.0 + e, 2.0])
}

/// The vector of the sum.
fn sum_operand() -> [f64; 8] {
    let big = pow2(60);
    [big, 1.0, 1.0, -big, 1.0, big, -big, 1.0]
}

/// The vector of the sum of magnitudes.
fn asum_operand() -> [f64; 8] {
    let big = pow2(53);
    [-big, 5.0, -1.0, big, 1.0, -big, big, -1.0]
}

/// How many numbers `2^-27` the vector of the norm holds.
const SMALL_SQUARES: usize = 40;

/// The vector of the norm.
fn norm_operand() -> Vec<f64> {
    let mut x = vec![0.0; 64 * SMALL_SQUARES + 1];
    x[0] = 1.0;
    for j in 1..=SMALL_SQUARES {
        x[64 * j] = pow2(-27);
    }
    x
}

/// The child of [`each_value_of_the_variable_selects_its_mode`]: prints the description of
/// the library and the four results. Without the variable [`CHILD`] it does nothing, which
/// is how it runs next to the other tests.
#[test]
fn child_mode() {
    if std::env::var_os(CHILD).is_none() {
        return;
    }
    // SAFETY: `config` returns a C string that lives as long as the process.
    let text = unsafe { CStr::from_ptr(config()) }
        .to_str()
        .expect("an ASCII description");
    let (x, y) = dot_operands();
    let (sum, asum, norm) = (sum_operand(), asum_operand(), norm_operand());
    // SAFETY: each vector holds the count of numbers that its call names.
    let results = unsafe {
        [
            ("dot", fortran::ddot_(&3, x.as_ptr(), &1, y.as_ptr(), &1)),
            ("sum", cblas::cblas_dsum(8, sum.as_ptr(), 1)),
            ("asum", fortran::dasum_64_(&8, asum.as_ptr(), &1)),
            (
                "norm",
                cblas::cblas_dnrm2(norm.len() as i32, norm.as_ptr(), 1),
            ),
        ]
    };
    // The test harness may have left the start of a line.
    println!();
    println!("{MARK}config {text}");
    for (name, value) in results {
        println!("{MARK}{name} {:016x}", value.to_bits());
    }
}

/// The child of the tests of the error stream: calls with one wrong argument each, in a
/// process without an error routine and without a handler. Without the variable [`CHILD`]
/// it does nothing.
#[test]
fn child_reports() {
    if std::env::var_os(CHILD).is_none() {
        return;
    }
    let a = [1.0_f64; 16];
    let mut out = [0.0_f64; 16];
    let (ap, cp) = (a.as_ptr(), out.as_mut_ptr());
    let (plain, wrong) = (b'N' as c_char, b'X' as c_char);
    let (rows, cols) = (cblas::ROW_MAJOR, cblas::COL_MAJOR);
    let (keep, upper) = (cblas::NO_TRANS, cblas::UPPER);
    let (one, minus) = (1_i64, -1_i64);
    // SAFETY: each call below has one wrong argument, and the routine returns at it
    // before it reads or writes a vector or a matrix.
    unsafe {
        fortran::dgemm_(
            &plain, &plain, &-1, &1, &1, &1.0, ap, &1, ap, &1, &0.0, cp, &1,
        );
        fortran::dgemv_(&plain, &1, &1, &1.0, ap, &1, ap, &0, &0.0, cp, &1);
        fortran::dsyrk_(&wrong, &plain, &1, &1, &1.0, ap, &1, &0.0, cp, &1);
        fortran::dgemm_64_(
            &plain, &plain, &one, &minus, &one, &1.0, ap, &one, ap, &one, &0.0, cp, &one,
        );
        cblas::cblas_dgemv(cols, keep, -1, 1, 1.0, ap, 1, ap, 1, 0.0, cp, 1);
        cblas::cblas_dgemm(0, keep, keep, 1, 1, 1, 1.0, ap, 1, ap, 1, 0.0, cp, 1);
        cblas::cblas_dgemv(rows, keep, -1, 1, 1.0, ap, 1, ap, 1, 0.0, cp, 1);
        cblas::cblas_dsyrk(rows, upper, keep, 2, 1, 1.0, ap, 1, 0.0, cp, 1);
        cblas::cblas_dgemm_64(
            cols, keep, keep, one, one, minus, 1.0, ap, one, ap, one, 0.0, cp, one,
        );
    }
    assert!(out.iter().all(|&entry| entry == 0.0));
    println!();
    println!("{MARK}untouched");
}

/// Runs the test `name` of this program in a process of its own, with `mode` as the value
/// of `RGSAFEMATH_BLAS` or without the variable, and with `errors` as its standard error
/// stream.
fn child(name: &str, mode: Option<&str>, errors: Stdio) -> Output {
    let program = std::env::current_exe().expect("the path of this program");
    let mut command = Command::new(program);
    command
        .args(["--exact", name, "--nocapture", "--test-threads=1"])
        .env(CHILD, "1")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(errors);
    match mode {
        Some(value) => command.env("RGSAFEMATH_BLAS", value),
        None => command.env_remove("RGSAFEMATH_BLAS"),
    };
    command.output().expect("the child runs")
}

/// The two streams of a child as text, after a check that it exited with 0.
fn streams(output: &Output, what: &str) -> (String, String) {
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    assert!(
        output.status.success(),
        "{what}: the child ended with {:?}\n--- stdout\n{stdout}\n--- stderr\n{stderr}",
        output.status
    );
    (stdout, stderr)
}

/// The text after `key` on the one line that a child printed for it.
fn line<'a>(stdout: &'a str, key: &str) -> &'a str {
    let start = format!("{MARK}{key}");
    let mut found = stdout.lines().filter_map(|line| {
        let rest = line.strip_prefix(start.as_str())?;
        if rest.is_empty() {
            Some(rest)
        } else {
            rest.strip_prefix(' ')
        }
    });
    let text = found
        .next()
        .unwrap_or_else(|| panic!("no line for {key} in:\n{stdout}"));
    assert!(found.next().is_none(), "two lines for {key} in:\n{stdout}");
    text
}

/// The number that a child printed for `key`.
fn number(stdout: &str, key: &str) -> f64 {
    let digits = line(stdout, key);
    assert_eq!(digits.len(), 16, "the bits of {key}: {digits}");
    f64::from_bits(u64::from_str_radix(digits, 16).expect("sixteen hexadecimal digits"))
}

/// The value of the one word `key=value` of a description.
fn word<'a>(text: &'a str, key: &str) -> &'a str {
    let mut found = text
        .split(' ')
        .filter_map(|word| word.strip_prefix(key)?.strip_prefix('='));
    let value = found
        .next()
        .unwrap_or_else(|| panic!("no {key} in: {text}"));
    assert!(found.next().is_none(), "two words {key} in: {text}");
    value
}

#[test]
fn each_value_of_the_variable_selects_its_mode() {
    let cases = [
        (None, "plain", false),
        (Some(""), "plain", false),
        (Some("plain"), "plain", false),
        (Some("comp"), "comp", false),
        (Some("repro"), "repro", false),
        (Some("fast"), "plain", true),
        (Some("COMP"), "plain", true),
        (Some("comp "), "plain", true),
    ];
    let norm_len = (64 * SMALL_SQUARES + 1) as f64;
    for (value, mode, unknown) in cases {
        let what = format!("RGSAFEMATH_BLAS={value:?}");
        let (stdout, stderr) = streams(&child("child_mode", value, Stdio::piped()), &what);

        let text = line(&stdout, "config");
        let version = concat!("rgsafemath-blas ", env!("CARGO_PKG_VERSION"), " ");
        assert!(text.starts_with(version), "{what}: {text}");
        assert_eq!(word(text, "mode"), mode, "{what}: {text}");
        assert_eq!(word(text, "threads"), "1", "{what}: {text}");
        let kernels = word(text, "kernels");
        assert!(
            kernels == "avx512f" || kernels == "portable",
            "{what}: {text}"
        );
        for key in ["kc", "mc", "nc"] {
            let size: usize = word(text, key).parse().expect("a block size");
            assert!(size >= 1, "{what}: {text}");
        }

        let warnings: Vec<&str> = stderr
            .lines()
            .filter(|line| line.contains("RGSAFEMATH_BLAS"))
            .collect();
        if unknown {
            let value = value.expect("an unknown value is a value");
            assert_eq!(warnings, [unknown_mode(value)], "{what}");
        } else {
            assert!(warnings.is_empty(), "{what}: {warnings:?}");
        }

        let dot = number(&stdout, "dot");
        let sum = number(&stdout, "sum");
        let asum = number(&stdout, "asum");
        let norm = number(&stdout, "norm");
        let exact_norm = 1.0 + 5.0 * f64::EPSILON;
        if mode == "plain" {
            // Each product is rounded on its own in this mode.
            assert_eq!(dot.to_bits(), 0.0_f64.to_bits(), "{what}: dot {dot:e}");
            assert_ne!(sum, 4.0, "{what}: the plain sum is exact");
            assert_ne!(
                asum,
                pow2(55) + 8.0,
                "{what}: the plain sum of magnitudes is exact"
            );
            if kernels == "avx512f" {
                // The partial sum that holds the one drops every other square.
                assert_eq!(norm, 1.0, "{what}: norm {norm:e}");
            } else {
                let bound = (norm_len + 5.0) / 2.0 * (f64::EPSILON / 2.0) * exact_norm;
                assert!((norm - exact_norm).abs() <= bound, "{what}: norm {norm:e}");
            }
        } else {
            assert_eq!(dot, -pow2(-59), "{what}: dot {dot:e}");
            assert_eq!(sum, 4.0, "{what}: sum {sum:e}");
            assert_eq!(asum, pow2(55) + 8.0, "{what}: asum {asum:e}");
            assert_eq!(norm, exact_norm, "{what}: norm {norm:e}");
        }
    }
}

#[test]
fn a_report_without_an_error_routine_goes_to_the_error_stream() {
    let what = "reports";
    let (stdout, stderr) = streams(&child("child_reports", None, Stdio::piped()), what);
    assert_eq!(line(&stdout, "untouched"), "", "{what}");
    let reports: Vec<&str> = stderr
        .lines()
        .filter(|line| line.contains("parameter"))
        .collect();
    assert_eq!(
        reports,
        [
            " ** On entry to DGEMM parameter number 3 had an illegal value",
            " ** On entry to DGEMV parameter number 8 had an illegal value",
            " ** On entry to DSYRK parameter number 1 had an illegal value",
            " ** On entry to DGEMM parameter number 4 had an illegal value",
            "rgsafemath-blas: parameter 3 to routine cblas_dgemv was incorrect",
            "rgsafemath-blas: parameter 1 to routine cblas_dgemm was incorrect",
            "rgsafemath-blas: parameter 3 to routine cblas_dgemv was incorrect",
            "rgsafemath-blas: parameter 11 to routine cblas_dsyrk was incorrect",
            "rgsafemath-blas: parameter 6 to routine cblas_dgemm was incorrect",
        ],
        "{what}"
    );
}

/// Each write to `/dev/full` fails. The routines are `extern "C"`, so a panic in one of
/// them would end the child with a signal.
#[cfg(target_os = "linux")]
#[test]
fn a_report_to_a_full_error_stream_is_dropped() {
    let full = std::fs::OpenOptions::new()
        .write(true)
        .open("/dev/full")
        .expect("/dev/full opens for writing");
    let output = child("child_reports", None, Stdio::from(full));
    let (stdout, _) = streams(&output, "a full error stream");
    assert_eq!(line(&stdout, "untouched"), "");
}
