#!/usr/bin/env bash
# Fresh-machine check for the optional IEEE binary128 path.
# Uses the pixi tasks when pixi is installed, and the same cargo commands otherwise.
# Rust 1.89, gcc, and g++ are the project's toolchain. Pass --bench for timings.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"

export RUSTUP_TOOLCHAIN="${RUSTUP_TOOLCHAIN:-1.89.0}"
export CC="${CC:-gcc}"
export CXX="${CXX:-g++}"
libdir="${CARGO_TARGET_DIR:-$root/target}/release"

bench=0
if [[ "${1:-}" == "--bench" ]]; then
  bench=1
fi

run_cargo() {
  if command -v pixi >/dev/null 2>&1; then
    pixi run -- cargo "$@"
  else
    cargo "$@"
  fi
}

echo "binary128 reproducer"
echo "toolchain=${RUSTUP_TOOLCHAIN} cc=${CC} cxx=${CXX}"
rustc --version
"${CC}" --version | head -n 1

if command -v pixi >/dev/null 2>&1; then
  echo "pixi tasks"
  pixi run test-rust
  pixi run test-nostd
  pixi run lint
  pixi run fmt-check
else
  echo "pixi is not installed; running the pixi task commands directly"
  cargo test --workspace
  cargo test -p rgsafemath-core --no-default-features
  cargo clippy --workspace --all-targets -- -D warnings
  cargo fmt --all -- --check
fi

echo "core with par and with every feature"
run_cargo test -p rgsafemath-core --features par
run_cargo test -p rgsafemath-core --all-features

echo "python crate format and clippy"
run_cargo fmt --manifest-path crates/rgsafemath-python/Cargo.toml -- --check
PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1 run_cargo clippy --manifest-path crates/rgsafemath-python/Cargo.toml --lib -- -D warnings

echo "C and C++ ABI, matching .github/workflows/ci.yml"
run_cargo build --release -p rgsafemath-capi
"${CC}" -std=c11 -Wall -Wextra -Werror -fsanitize=address,undefined -Iinclude tests/c_abi_test.c \
  -L"$libdir" -lrgsafemath -Wl,-rpath,"$libdir" -lm -ldl -lpthread -o /tmp/c_abi_test
/tmp/c_abi_test
"${CXX}" -std=c++20 -Wall -Wextra -Werror -O3 -ffp-contract=fast -fsanitize=address,undefined -Iinclude \
  tests/cpp_api_test.cpp -L"$libdir" -lrgsafemath -Wl,-rpath,"$libdir" \
  -lm -ldl -lpthread -o /tmp/cpp_api_test
/tmp/cpp_api_test

echo "header linkage across two translation units"
LIBDIR="$libdir" scripts/header_linkage_test.sh

if pkg-config --exists mpfr 2>/dev/null || [[ -f /usr/include/mpfr.h ]]; then
  echo "MPFR bit oracle, 12000 operations"
  "${CC}" -std=c11 -Wall -Wextra -Werror -O2 -Iinclude tests/b128_mpfr_oracle.c \
    -L"$libdir" -lrgsafemath -Wl,-rpath,"$libdir" -lmpfr -lgmp -lm -ldl -lpthread \
    -o /tmp/b128_mpfr_oracle
  /tmp/b128_mpfr_oracle
else
  echo "MPFR headers are absent; the random oracle was not compiled"
fi

if command -v gfortran >/dev/null 2>&1; then
  echo "Fortran binary128 check"
  gfortran -J/tmp -c fortran/src/rgsafemath_ffi.f90 -o /tmp/rgsafemath_ffi.o
  gfortran -I/tmp -J/tmp -c fortran/src/rgsafemath.f90 -o /tmp/rgsafemath.o
  gfortran -I/tmp tests/b128_fortran_check.f90 /tmp/rgsafemath.o /tmp/rgsafemath_ffi.o \
    -L"$libdir" -lrgsafemath -Wl,-rpath,"$libdir" -lm -ldl -lpthread \
    -o /tmp/b128_fortran_check
  /tmp/b128_fortran_check
else
  echo "gfortran is absent; the Fortran wrappers were not compiled"
fi

echo "short binary128 self-check"
run_cargo run --release -p rgsafemath-core --example binary128_repro

if [[ "$bench" -eq 1 ]]; then
  echo "timings on one pinned thread"
  if command -v taskset >/dev/null 2>&1; then
    taskset -c 0 cargo run --release -p rgsafemath-core --example binary128_repro -- --bench
  else
    cargo run --release -p rgsafemath-core --example binary128_repro -- --bench
  fi
fi

echo "binary128 reproducer finished"
