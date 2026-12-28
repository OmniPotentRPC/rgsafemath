//! A second static library with its own copy of the Rust standard library.

/// Returns `n`. The unwinding guard needs the personality function of Rust.
#[no_mangle]
pub extern "C" fn second_archive_length(n: usize) -> usize {
    std::panic::catch_unwind(|| vec![0u8; n].len()).unwrap_or(0)
}
