// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Algorithms that sit beside `rgsafemath-core`.
//!
//! [`assignment`] solves a dense bipartite cost matrix. The crate is the place for later
//! algorithms that do not belong in the numeric core.

#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

pub mod assignment;
