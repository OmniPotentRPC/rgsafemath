// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Optional placement of a buffer on the calling thread's memory node.
//!
//! The values in the buffer stay as they were.
//! The call returns false when this host cannot place the pages.

/// Place the fully covered pages of `buf` on the calling thread's node, then read each one.
///
/// Returns false when the host has no node list, the range covers no whole page, or the
/// placement call fails.
/// A single-node host can still touch the pages.
/// The values in `buf` are left as they were.
pub fn place_local(buf: &mut [f64]) -> bool {
    #[cfg(all(feature = "std", target_os = "linux", target_arch = "x86_64"))]
    {
        place_linux(buf)
    }
    #[cfg(not(all(feature = "std", target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = buf;
        false
    }
}

#[cfg(all(feature = "std", target_os = "linux", target_arch = "x86_64"))]
fn place_linux(buf: &mut [f64]) -> bool {
    if !std::path::Path::new("/sys/devices/system/node").is_dir() {
        return false;
    }
    let page = 4096usize;
    let start = buf.as_ptr() as usize;
    let end = start + core::mem::size_of_val(buf);
    let lo = start.saturating_add(page - 1) & !(page - 1);
    let hi = end & !(page - 1);
    if hi <= lo {
        return false;
    }
    let mut cpu = 0u32;
    let mut node = 0u32;
    let got = unsafe {
        syscall3(
            309,
            &mut cpu as *mut u32 as usize,
            &mut node as *mut u32 as usize,
            0,
        )
    };
    if got != 0 || node >= 64 {
        return false;
    }
    let mut mask = 0u64;
    mask |= 1u64 << node;
    let bound = unsafe { syscall6(237, lo, hi - lo, 1, &mut mask as *mut u64 as usize, 64, 2) };
    if bound != 0 {
        return false;
    }
    let mut acc = 0u64;
    let mut addr = lo;
    while addr < hi {
        acc |= unsafe { (addr as *const u64).read_volatile() };
        addr += page;
    }
    core::hint::black_box(acc);
    true
}

#[cfg(all(feature = "std", target_os = "linux", target_arch = "x86_64"))]
unsafe fn syscall3(n: usize, a: usize, b: usize, c: usize) -> isize {
    let ret: isize;
    unsafe {
        core::arch::asm!(
            "syscall",
            inlateout("rax") n => ret,
            in("rdi") a,
            in("rsi") b,
            in("rdx") c,
            lateout("rcx") _,
            lateout("r11") _,
            options(nostack)
        );
    }
    ret
}

#[cfg(all(feature = "std", target_os = "linux", target_arch = "x86_64"))]
unsafe fn syscall6(n: usize, a: usize, b: usize, c: usize, d: usize, e: usize, f: usize) -> isize {
    let ret: isize;
    unsafe {
        core::arch::asm!(
            "syscall",
            inlateout("rax") n => ret,
            in("rdi") a,
            in("rsi") b,
            in("rdx") c,
            in("r10") d,
            in("r8") e,
            in("r9") f,
            lateout("rcx") _,
            lateout("r11") _,
            options(nostack)
        );
    }
    ret
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;

    #[test]
    fn place_local_keeps_values() {
        assert!(!place_local(&mut []));
        let mut one = [-0.0];
        assert!(!place_local(&mut one));
        assert_eq!(one[0].to_bits(), (-0.0f64).to_bits());
        let mut buf = vec![0.0; 8192];
        for (i, v) in buf.iter_mut().enumerate() {
            *v = if i % 2 == 0 { -0.0 } else { i as f64 };
        }
        let before: Vec<u64> = buf.iter().map(|v| v.to_bits()).collect();
        let _placed = place_local(&mut buf);
        let after: Vec<u64> = buf.iter().map(|v| v.to_bits()).collect();
        assert_eq!(before, after);
    }
}
