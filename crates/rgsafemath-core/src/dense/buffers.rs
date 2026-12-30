// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Packing buffers of the blocked matrix product.

use alloc::alloc::{Layout, alloc, dealloc, handle_alloc_error};
use core::cell::RefCell;

/// A block of numbers on a page boundary, grown on demand.
struct Aligned {
    ptr: *mut f64,
    len: usize,
}

impl Aligned {
    const ALIGN: usize = 4096;

    const fn new() -> Self {
        Self {
            ptr: core::ptr::null_mut(),
            len: 0,
        }
    }

    /// At least `len` numbers. The contents are unspecified.
    fn ensure(&mut self, len: usize) -> *mut f64 {
        if self.len < len {
            self.release();
            let Some(layout) = len
                .checked_mul(8)
                .and_then(|bytes| Layout::from_size_align(bytes, Self::ALIGN).ok())
            else {
                panic!("dense: a packing buffer of {len} numbers is too large");
            };
            // SAFETY: `len > self.len >= 0`, so the layout has a size above zero.
            let ptr = unsafe { alloc(layout) }.cast::<f64>();
            if ptr.is_null() {
                handle_alloc_error(layout);
            }
            self.ptr = ptr;
            self.len = len;
        }
        self.ptr
    }

    fn release(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `ensure` allocated `ptr` with this size and alignment.
            unsafe {
                dealloc(
                    self.ptr.cast(),
                    Layout::from_size_align_unchecked(self.len * 8, Self::ALIGN),
                );
            }
            self.ptr = core::ptr::null_mut();
            self.len = 0;
        }
    }
}

impl Drop for Aligned {
    fn drop(&mut self) {
        self.release();
    }
}

/// The packed blocks of `A` and of `B` of one thread.
pub(super) struct Buffers {
    a: Aligned,
    b: Aligned,
}

impl Buffers {
    const fn new() -> Self {
        Self {
            a: Aligned::new(),
            b: Aligned::new(),
        }
    }

    /// Room for `a_len` and `b_len` numbers.
    pub(super) fn ensure(&mut self, a_len: usize, b_len: usize) -> (*mut f64, *mut f64) {
        (self.a.ensure(a_len), self.b.ensure(b_len))
    }
}

/// Runs `f` with the buffers of this thread. They stay allocated until the thread ends.
pub(super) fn with_buffers<R>(f: impl FnOnce(&mut Buffers) -> R) -> R {
    std::thread_local! {
        static BUFFERS: RefCell<Buffers> = const { RefCell::new(Buffers::new()) };
    }
    let mut f = Some(f);
    let done = BUFFERS.try_with(|cell| {
        let mut buffers = cell.try_borrow_mut().ok()?;
        f.take().map(|f| f(&mut buffers))
    });
    match done {
        Ok(Some(result)) => result,
        // The thread is ending or the buffers are in use further up the stack.
        _ => match f.take() {
            Some(f) => f(&mut Buffers::new()),
            None => unreachable!("dense: the product ran without returning"),
        },
    }
}
