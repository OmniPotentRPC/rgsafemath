// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Sums by exponent, for numbers of very different sizes.
//!
//! A digit of a [`ReproAcc`] has 32 bits, and a number touches three of them. Here, all numbers
//! whose last bit belongs to the same digit share a slot that has room for all of their bits. So
//! a number takes one addition to the two integers of its slot. At the end the slots go to the
//! digits.

use super::ReproAcc;

/// The last bit of a finite number belongs to one of the lowest 64 digits.
const SLOTS: usize = 64;

/// Numbers next to each other go to different tables, so that an addition seldom waits for the
/// one before it.
const TABLES: usize = 4;

type Tables = [[[i64; 2]; SLOTS]; TABLES];

/// Counted from the last bit of its digit, a number has up to 84 bits. The first integer of a
/// slot gets this many of them, and the second one the bits above.
const LOW_BITS: u32 = 42;

/// After this many numbers, the integers of a slot are below `2^62`.
pub(super) const MOST: usize = 1 << 20;

/// So few numbers take less time one by one.
const FEW: usize = 32;

/// Adds eight numbers to their slots. An infinity or a NaN adds a wrong number, and sets bit 11 in
/// its place of `seen`.
#[inline(always)]
fn add_eight(tables: &mut Tables, seen: &mut [u64; 8], x: &[f64; 8]) {
    let (mut slots, mut parts) = ([0; 8], [[0; 2]; 8]);
    for (((slot, part), seen), x) in slots.iter_mut().zip(&mut parts).zip(seen).zip(x) {
        let bits = x.to_bits();
        let field = bits << 1 >> 53;
        *seen |= field + 1;
        // A subnormal number has the unit of the smallest normal ones, but not their first bit.
        let first = field.min(1);
        let place = field - first;
        let sign = bits as i64 >> 63;
        let number = ((bits & ((1 << 52) - 1) | first << 52) as i64 ^ sign) - sign;
        let shift = place % 32;
        *slot = place / 32;
        *part = [
            number << shift & ((1 << LOW_BITS) - 1),
            number >> (u64::from(LOW_BITS) - shift),
        ];
    }
    for i in 0..8 {
        let slot = &mut tables[i % TABLES][slots[i] as usize % SLOTS];
        slot[0] += parts[i][0];
        slot[1] += parts[i][1];
    }
}

/// Adds at most [`MOST`] numbers to `acc`. Zeros change nothing there. An infinity or a NaN sets
/// its flag, and then the digits do not matter.
#[inline(always)]
pub(super) fn deposit(acc: &mut ReproAcc, x: &[f64]) {
    debug_assert!(x.len() <= MOST);
    if x.len() < FEW {
        for &x in x {
            if x != 0.0 {
                acc.add(x);
            }
        }
        return;
    }
    let (mut tables, mut seen) = ([[[0; 2]; SLOTS]; TABLES], [0; 8]);
    let (blocks, rest) = x.as_chunks();
    for block in blocks {
        add_eight(&mut tables, &mut seen, block);
    }
    let mut last = [0.0; 8];
    last[..rest.len()].copy_from_slice(rest);
    add_eight(&mut tables, &mut seen, &last);
    if seen.iter().any(|seen| seen >> 11 != 0) {
        for &x in x.iter().filter(|x| !x.is_finite()) {
            acc.add(x);
        }
    }

    let (mut low, mut high) = ([0; SLOTS], [0; SLOTS]);
    for table in &tables {
        for (k, slot) in table.iter().enumerate() {
            low[k] += slot[0];
            high[k] += slot[1];
        }
    }
    const DIGIT: i64 = (1 << 32) - 1;
    for k in 0..SLOTS {
        acc.bins[k] += low[k] & DIGIT;
        acc.bins[k + 1] += (low[k] >> 32) + (high[k] << (LOW_BITS - 32) & DIGIT);
        acc.bins[k + 2] += high[k] >> (64 - LOW_BITS) & DIGIT;
        acc.bins[k + 3] += high[k] >> (96 - LOW_BITS);
    }
    acc.count();
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn a_slot_has_room_for_the_most_numbers() {
        // All bits of the numbers are ones, in the lowest and the highest place of their slots.
        for (field, sign) in [(1, 1.0), (32, -1.0), (2015, 1.0), (2046, -1.0)] {
            let x = sign * f64::from_bits((field << 52) | ((1 << 52) - 1));
            let (mut acc, mut want) = (ReproAcc::new(), ReproAcc::new());
            deposit(&mut acc, &vec![x; MOST]);
            (0..MOST).for_each(|_| want.add(x));
            acc.normalize();
            want.normalize();
            assert_eq!(acc.bins, want.bins, "{field}");
        }
    }
}
