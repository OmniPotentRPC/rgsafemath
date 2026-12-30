// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Binary64 stream for scripts/certify/interval_oracle.py. Each little-endian
//! argument produces two little-endian bounds, in input order.

use rgsafemath_core::Interval;
use std::io::{self, Read, Write};

fn main() -> io::Result<()> {
    let map = match std::env::args().nth(1).as_deref() {
        Some("log") => Interval::ln,
        Some("exp") => Interval::exp,
        _ => return Err(io::Error::other("expected log or exp")),
    };
    let mut input = Vec::new();
    io::stdin().read_to_end(&mut input)?;
    if input.is_empty() || input.len() % 8 != 0 {
        return Err(io::Error::other("expected whole binary64 values"));
    }
    let mut output = io::BufWriter::new(io::stdout().lock());
    for chunk in input.chunks_exact(8) {
        let mut bytes = [0u8; 8];
        bytes.copy_from_slice(chunk);
        let y = map(Interval::point(f64::from_le_bytes(bytes)));
        output.write_all(&y.lo.to_le_bytes())?;
        output.write_all(&y.hi.to_le_bytes())?;
    }
    output.flush()
}
