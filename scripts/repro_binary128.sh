#!/usr/bin/env bash
# Fresh-machine check for the certified kernels and the optional binary128 path.
# Pixi (pixi.toml) is the project environment.
# Rust 1.89.0 stays ahead of the Rust that Pixi solves.
# Pass `--bench` to time one thread and four threads.
# The bench builds with `--features par`.
# `OMP_PROC_BIND` is unset so a binding in the environment cannot pin the caller.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"

export RUSTUP_TOOLCHAIN="${RUSTUP_TOOLCHAIN:-1.89.0}"
export CC="${CC:-gcc}"
export CXX="${CXX:-g++}"
export PIXI_NO_TELEMETRY=1
export DO_NOT_TRACK=1
unset OMP_PROC_BIND || true
libdir="${CARGO_TARGET_DIR:-$root/target}/release"
USE_PIXI=0

bench=0
if [[ "${1:-}" == "--bench" ]]; then
  bench=1
fi

ensure_gate_packages() {
  local -a pkgs=()
  local -A seen=()
  local -a uniq=()
  local p
  command -v gfortran >/dev/null 2>&1 || pkgs+=(gfortran)
  command -v qemu-aarch64 >/dev/null 2>&1 || pkgs+=(qemu-user)
  command -v qemu-x86_64 >/dev/null 2>&1 || pkgs+=(qemu-user)
  command -v aarch64-linux-gnu-gcc >/dev/null 2>&1 || pkgs+=(gcc-aarch64-linux-gnu libc6-dev-arm64-cross)
  [[ -f /usr/include/mpfr.h ]] || pkgs+=(libmpfr-dev libgmp-dev)
  command -v pkg-config >/dev/null 2>&1 || pkgs+=(pkg-config)
  command -v musl-gcc >/dev/null 2>&1 || pkgs+=(musl-tools)
  command -v clang++ >/dev/null 2>&1 || pkgs+=(clang)
  command -v g++ >/dev/null 2>&1 || pkgs+=(g++)
  if [[ ${#pkgs[@]} -eq 0 ]]; then
    return 0
  fi
  for p in "${pkgs[@]}"; do
    if [[ -z "${seen[$p]:-}" ]]; then
      seen[$p]=1
      uniq+=("$p")
    fi
  done
  if command -v sudo >/dev/null 2>&1 && sudo -n true 2>/dev/null; then
    echo "installing gate packages: ${uniq[*]}"
    sudo apt-get update
    sudo DEBIAN_FRONTEND=noninteractive apt-get install -y "${uniq[@]}"
  else
    echo "these gate packages are absent and sudo cannot install them: ${uniq[*]}"
  fi
}

# Clang 18 prefers the newest GCC directory.
# libgcc-14-dev creates that directory without C++ headers.
# Ubuntu 24.04 does not ship libstdc++-14-dev.
# The g++ that owns libgcc.a has the headers Clang needs.
clang_cmath() {
  local -a cmd=(clang++)
  if [[ -n "${CLANG_GCC_INSTALL:-}" ]]; then
    cmd+=(--gcc-install-dir="${CLANG_GCC_INSTALL}")
  fi
  printf '#include <cmath>\nint main(){return 0;}\n' \
    | "${cmd[@]}" -std=c++20 -x c++ -fsyntax-only - >/dev/null 2>&1
}

select_clang_gcc() {
  CLANG_GCC_INSTALL=""
  if ! command -v clang++ >/dev/null 2>&1; then
    return 0
  fi
  if clang_cmath; then
    return 0
  fi
  if ! command -v g++ >/dev/null 2>&1; then
    echo "Clang cannot see the C++ headers and g++ is absent" >&2
    return 1
  fi
  local dir
  dir="$(dirname "$(g++ -print-file-name=libgcc.a)")"
  CLANG_GCC_INSTALL="${dir}"
  if clang_cmath; then
    echo "Clang uses the C++ headers from ${dir}"
    return 0
  fi
  CLANG_GCC_INSTALL=""
  echo "Clang cannot see the C++ headers of ${dir}" >&2
  return 1
}

load_rustup() {
  if [[ -f "${HOME}/.cargo/env" ]]; then
    # shellcheck disable=SC1091
    source "${HOME}/.cargo/env"
  fi
  if [[ -x /usr/local/cargo/bin/rustup ]]; then
    export PATH="/usr/local/cargo/bin:${PATH}"
  fi
}

ensure_gate_packages
select_clang_gcc

if ! command -v rustup >/dev/null 2>&1; then
  echo "rustup is absent; installing it"
  curl --proto '=https' --tlsv1.2 -fsSL https://sh.rustup.rs \
    | sh -s -- -y --default-toolchain none --profile minimal
  load_rustup
fi
load_rustup
if ! command -v rustup >/dev/null 2>&1; then
  echo "rustup is still absent" >&2
  exit 1
fi
if ! rustup toolchain list | awk '{print $1}' | grep -q "^${RUSTUP_TOOLCHAIN}"; then
  echo "installing toolchain ${RUSTUP_TOOLCHAIN}"
  rustup toolchain install "${RUSTUP_TOOLCHAIN}" --profile minimal \
    --component rustfmt,clippy
fi
rustup component add rustfmt clippy --toolchain "${RUSTUP_TOOLCHAIN}"
rustup target add aarch64-unknown-linux-gnu wasm32-unknown-unknown \
  x86_64-unknown-linux-musl --toolchain "${RUSTUP_TOOLCHAIN}"

if ! command -v pixi >/dev/null 2>&1 && [[ -x "${HOME}/.pixi/bin/pixi" ]]; then
  export PATH="${HOME}/.pixi/bin:${PATH}"
fi
if ! command -v pixi >/dev/null 2>&1; then
  echo "pixi is absent; installing the project environment"
  curl -fsSL https://pixi.sh/install.sh | bash
  export PATH="${HOME}/.pixi/bin:${PATH}"
fi
if command -v pixi >/dev/null 2>&1; then
  echo "pixi $(pixi --version)"
  if pixi install; then
    USE_PIXI=1
  else
    echo "pixi install failed; cargo uses the Rust toolchain"
  fi
else
  echo "pixi is unavailable; the same cargo commands run on the toolchain"
fi

cargo_bin="$(rustup which cargo)"
# Pixi solves `rust >= 1.89` to a newer compiler. This tree is built with 1.89.0.
tool_bin="$(dirname "${cargo_bin}")"

run_cargo() {
  if [[ "${USE_PIXI}" -eq 1 ]]; then
    # Keep Pixi's PATH, and put the 1.89.0 toolchain ahead of Pixi's Rust.
    TOOL_BIN="${tool_bin}" CARGO_BIN="${cargo_bin}" \
      RUSTUP_TOOLCHAIN="${RUSTUP_TOOLCHAIN}" CC="${CC}" CXX="${CXX}" \
      pixi run -- bash -c \
      'export PATH="$TOOL_BIN:$PATH"; export CC="${CC}"; export CXX="${CXX}"; exec "$CARGO_BIN" "$@"' \
      bash "$@"
  else
    "${cargo_bin}" "$@"
  fi
}

echo "reproducer"
echo "toolchain=${RUSTUP_TOOLCHAIN} cc=${CC} cxx=${CXX} pixi=${USE_PIXI}"
"${tool_bin}/rustc" --version
"${CC}" --version | head -n 1
if command -v lscpu >/dev/null 2>&1; then
  lscpu | awk -F: '
    /Model name|Vendor ID|CPU\(s\)|Thread\(s\) per core|Core\(s\) per socket|L1d|L1i|^L2|^L3/ {
      gsub(/^[ \t]+|[ \t]+$/, "", $2)
      print $1 ": " $2
    }
  '
fi

echo "workspace, no-std, clippy, and format"
run_cargo fmt --all -- --check
run_cargo fmt --manifest-path crates/rgsafemath-python/Cargo.toml -- --check
run_cargo clippy --workspace --all-targets -- -D warnings
run_cargo test --workspace
run_cargo test -p rgsafemath-core --no-default-features
run_cargo test -p rgsafemath-core --features par

echo "aarch64 cargo check"
run_cargo check -p rgsafemath-core --target aarch64-unknown-linux-gnu

echo "wasm32 build of the core"
run_cargo build -p rgsafemath-core --target wasm32-unknown-unknown
run_cargo build -p rgsafemath-core --target wasm32-unknown-unknown --no-default-features

echo "docs reference"
grep -q 'batchgeom' docs/orgmode/reference/kernels.org
grep -q 'erfcx_deriv_certified_slice' docs/orgmode/reference/kernels.org
grep -q 'blue_norm2_tuned' docs/orgmode/reference/kernels.org
grep -q 'dot2_tuned' docs/orgmode/reference/kernels.org

echo "certified float64 bits"
run_cargo test -p rgsafemath-core --lib integrator_fill_keeps_recorded_bits -- --nocapture
run_cargo run --release -p rgsafemath-core --example float64_repro

echo "the norm keeps an exact zero and a proved chunk"
echo "the default AVX-512 dot uses one product step on a proved tail"
echo "ReduceProof::Knuth keeps the previous two-sum tail"
echo "pass --bench to measure this machine against develop"

echo "python crate clippy"
PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1 \
  run_cargo clippy --manifest-path crates/rgsafemath-python/Cargo.toml --lib -- -D warnings
if [[ "${USE_PIXI}" -eq 1 ]]; then
  echo "python tests from the pixi environment"
  # A fresh Pixi Python has pip3 and no pip command. Maturin calls pip.
  TOOL_BIN="${tool_bin}" pixi run -- bash -c '
    bindir="$(dirname "$(command -v python)")"
    if [[ ! -x "${bindir}/pip" ]]; then
      python -m ensurepip --upgrade
      ln -sfn pip3 "${bindir}/pip"
    fi
    export PATH="$TOOL_BIN:$PATH"
    export CC="${CC}"
    export CXX="${CXX}"
    export PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1
    maturin develop --release
    pytest -q tests/python
  ' bash
fi

echo "C and C++ ABI"
run_cargo build --release -p rgsafemath-capi
"${CC}" -std=c11 -Wall -Wextra -Werror -fsanitize=address,undefined -Iinclude \
  tests/c_abi_test.c -L"$libdir" -lrgsafemath -Wl,-rpath,"$libdir" \
  -lm -ldl -lpthread -o /tmp/c_abi_test
/tmp/c_abi_test

echo "independent bit harness"
make -C verify/harness bit_f64 bit_b128
(
  cd verify/harness
  ./bit_f64 "${libdir}/librgsafemath.so"
  ./bit_b128 "${libdir}/librgsafemath.so"
)
"${CXX}" -std=c++20 -Wall -Wextra -Werror -O3 -ffp-contract=fast \
  -fsanitize=address,undefined -Iinclude tests/cpp_api_test.cpp \
  -L"$libdir" -lrgsafemath -Wl,-rpath,"$libdir" \
  -lm -ldl -lpthread -o /tmp/cpp_api_test
/tmp/cpp_api_test

if command -v clang++ >/dev/null 2>&1; then
  echo "Clang C++ header"
  clang_cxx=(clang++)
  if [[ -n "${CLANG_GCC_INSTALL:-}" ]]; then
    clang_cxx+=(--gcc-install-dir="${CLANG_GCC_INSTALL}")
  fi
  "${clang_cxx[@]}" -std=c++20 -Wall -Wextra -Werror -O3 -ffp-contract=fast -Iinclude \
    tests/cpp_api_test.cpp -L"$libdir" -lrgsafemath -Wl,-rpath,"$libdir" \
    -lm -ldl -lpthread -o /tmp/cpp_api_test_clang
  /tmp/cpp_api_test_clang
else
  echo "clang++ is absent; the C++ header was not rechecked"
fi

echo "header linkage across two translation units"
LIBDIR="$libdir" scripts/header_linkage_test.sh

if pkg-config --exists mpfr 2>/dev/null || [[ -f /usr/include/mpfr.h ]]; then
  echo "MPFR bit oracle"
  "${CC}" -std=c11 -Wall -Wextra -Werror -O2 -Iinclude tests/b128_mpfr_oracle.c \
    -L"$libdir" -lrgsafemath -Wl,-rpath,"$libdir" -lmpfr -lgmp -lm -ldl -lpthread \
    -o /tmp/b128_mpfr_oracle
  /tmp/b128_mpfr_oracle
else
  echo "MPFR headers are absent; install libmpfr-dev to compile the oracle"
fi

if command -v gfortran >/dev/null 2>&1; then
  echo "Fortran binary128 check"
  gfortran -J/tmp -c fortran/src/rgsafemath_ffi.f90 -o /tmp/rgsafemath_ffi.o
  gfortran -I/tmp -J/tmp -c fortran/src/rgsafemath.f90 -o /tmp/rgsafemath.o
  gfortran -I/tmp tests/b128_fortran_check.f90 /tmp/rgsafemath.o /tmp/rgsafemath_ffi.o \
    -L"$libdir" -lrgsafemath -Wl,-rpath,"$libdir" -lm -ldl -lpthread \
    -o /tmp/b128_fortran_check
  /tmp/b128_fortran_check
  echo "Fortran module test, including the prefix and the norm tail"
  gfortran -I/tmp fortran/test/test_rgsafemath.f90 \
    /tmp/rgsafemath.o /tmp/rgsafemath_ffi.o \
    -L"$libdir" -lrgsafemath -Wl,-rpath,"$libdir" -lm -ldl -lpthread \
    -o /tmp/test_rgsafemath
  /tmp/test_rgsafemath
else
  echo "gfortran is absent; the Fortran wrappers were not compiled"
fi

echo "binary128 self-check"
run_cargo run --release -p rgsafemath-core --example binary128_repro

pinned() {
  local threads="$1"
  local cpus="$2"
  shift 2
  local -a prefix=()
  if command -v taskset >/dev/null 2>&1; then
    prefix=(taskset -c "${cpus}")
  fi
  if [[ "${USE_PIXI}" -eq 1 ]]; then
    "${prefix[@]}" env -u OMP_PROC_BIND \
      BENCH_THREADS="${threads}" RAYON_NUM_THREADS="${threads}" \
      TOOL_BIN="${tool_bin}" CARGO_BIN="${cargo_bin}" \
      RUSTUP_TOOLCHAIN="${RUSTUP_TOOLCHAIN}" CC="${CC}" CXX="${CXX}" \
      pixi run -- bash -c \
      'export PATH="$TOOL_BIN:$PATH"; export CC="${CC}"; export CXX="${CXX}"; exec "$CARGO_BIN" "$@"' \
      bash "$@"
  else
    "${prefix[@]}" env -u OMP_PROC_BIND \
      BENCH_THREADS="${threads}" RAYON_NUM_THREADS="${threads}" \
      RUSTUP_TOOLCHAIN="${RUSTUP_TOOLCHAIN}" CC="${CC}" CXX="${CXX}" \
      "${cargo_bin}" "$@"
  fi
}

fetch_eigen() {
  local dest="${EIGEN_DIR:-}"
  local prefix
  if [[ -z "${dest}" && -f "${root}/.pixi/envs/default/include/eigen3/Eigen/Core" ]]; then
    dest="${root}/.pixi/envs/default/include/eigen3"
  fi
  if [[ -z "${dest}" && "${USE_PIXI}" -eq 1 ]]; then
    prefix="$(pixi run -- bash -c 'printf %s "${CONDA_PREFIX:-}"')"
    if [[ -n "${prefix}" && -f "${prefix}/include/eigen3/Eigen/Core" ]]; then
      dest="${prefix}/include/eigen3"
    fi
  fi
  dest="${dest:-/tmp/deps/eigen-3.4.0}"
  if [[ ! -f "${dest}/Eigen/Core" ]]; then
    echo "fetching Eigen 3.4.0" >&2
    mkdir -p "$(dirname "${dest}")"
    curl -fsSL -o /tmp/eigen-3.4.0.tar.gz \
      https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz
    tar -xzf /tmp/eigen-3.4.0.tar.gz -C "$(dirname "${dest}")"
  fi
  if [[ ! -f "${dest}/Eigen/Core" ]]; then
    echo "Eigen 3.4.0 headers are absent" >&2
    return 1
  fi
  printf '%s\n' "${dest}"
}

harness_rows() {
  local kitlib="${CARGO_TARGET_DIR:-$root/target}/release/librgsafemath.so"
  local dtarget="${RGSAFEMATH_DEVELOP_TARGET:-/tmp/rgsafemath-develop-target}"
  local base_so="${dtarget}/release/librgsafemath.so"
  local eigen
  local out="${RGSAFEMATH_HARNESS_LOG:-/tmp/rgsafemath-harness}"
  if [[ ! -e "${base_so}" ]]; then
    echo "develop library is absent; the harness comparison was skipped"
    return 0
  fi
  eigen="$(fetch_eigen)"
  echo "building verify/harness against Eigen 3.4.0"
  make -C verify/harness EIGEN="${eigen}"
  echo "bit harness"
  (
    cd verify/harness
    ./bit_f64 "${kitlib}"
    ./bit_b128 "${kitlib}"
    ./bit_f64 "${base_so}"
    # Develop before this change dropped the exponent of a wide plain product.
    # Its mismatch is printed and does not stop the comparison.
    if ! ./bit_b128 "${base_so}"; then
      echo "develop binary128 bits disagree with the recorded values"
    fi
  )
  echo "timing harness; library and references are separate processes"
  echo "OMP_PROC_BIND is unset"
  ROUNDS="${ROUNDS:-5}" sh verify/harness/run_measure.sh \
    "${kitlib}" "${base_so}" "${out}"
  echo "harness ratios"
  cat "${out}/ratios.txt"
}

develop_rows() {
  local base="${RGSAFEMATH_DEVELOP_BASE:-b44a3526933ade55cf7a25950a42a6601687045d}"
  if ! git cat-file -e "${base}^{commit}" 2>/dev/null; then
    echo "develop ${base} is not in this clone" >&2
    return 1
  fi
  local dwork="${RGSAFEMATH_DEVELOP_WORKTREE:-/tmp/rgsafemath-develop-rows}"
  local dtarget="${RGSAFEMATH_DEVELOP_TARGET:-/tmp/rgsafemath-develop-target}"
  if [[ ! -d "${dwork}/.git" && ! -f "${dwork}/.git" ]]; then
    git worktree add --detach "${dwork}" "${base}"
  fi
  if [[ ! -e "${dtarget}/release/librgsafemath.so" ]]; then
    echo "building develop ${base}"
    CARGO_TARGET_DIR="${dtarget}" run_cargo build --release -p rgsafemath-capi \
      --manifest-path "${dwork}/Cargo.toml"
  fi
  local kitlib="${CARGO_TARGET_DIR:-$root/target}/release"
  "${CC}" -O2 -std=c11 -Wall -Wextra -Iinclude -o /tmp/develop_rows_kit \
    scripts/develop_rows.c -L"${kitlib}" -lrgsafemath -Wl,-rpath,"${kitlib}" \
    -lm -ldl -lpthread
  "${CC}" -O2 -std=c11 -Wall -Wextra -I"${dwork}/include" -o /tmp/develop_rows_old \
    scripts/develop_rows.c -L"${dtarget}/release" -lrgsafemath \
    -Wl,-rpath,"${dtarget}/release" -lm -ldl -lpthread
  echo "measured rows at n = 100000, one thread, new over develop"
  local pin=()
  if command -v taskset >/dev/null 2>&1; then
    pin=(taskset -c 0)
  fi
  "${pin[@]}" /tmp/develop_rows_kit > /tmp/develop_rows_kit.txt
  "${pin[@]}" /tmp/develop_rows_old > /tmp/develop_rows_old.txt
  python3 - /tmp/develop_rows_kit.txt /tmp/develop_rows_old.txt <<'PY'
import sys
def load(path):
    rows = {}
    for line in open(path):
        parts = line.split()
        if len(parts) >= 4 and parts[1] in ("norm", "dot"):
            rows[(parts[0], parts[1])] = float(parts[2])
    return rows
kit, old = load(sys.argv[1]), load(sys.argv[2])
for key in (("positive", "norm"), ("zero-third", "norm"), ("positive", "dot"), ("zero-third", "dot")):
    ratio = kit[key] / old[key]
    print(f"{key[0]} {key[1]} {kit[key]:.3f} ns/elem  develop {old[key]:.3f} ns/elem  ratio {ratio:.3f}")
PY
}

if command -v aarch64-linux-gnu-gcc >/dev/null 2>&1 \
  && command -v qemu-aarch64 >/dev/null 2>&1 \
  && [[ -d /usr/aarch64-linux-gnu ]]; then
  echo "scheduler tests under qemu-aarch64"
  CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc \
    CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUNNER="qemu-aarch64 -L /usr/aarch64-linux-gnu" \
    run_cargo test -p rgsafemath-core --features par \
      --target aarch64-unknown-linux-gnu --lib sched:: -- --test-threads=1
else
  echo "the aarch64 cross compiler is absent; qemu-aarch64 scheduler tests were skipped"
fi

if command -v musl-gcc >/dev/null 2>&1; then
  export CARGO_TARGET_X86_64_UNKNOWN_LINUX_MUSL_LINKER=musl-gcc
fi
if command -v qemu-x86_64 >/dev/null 2>&1 && rustup target list \
  --toolchain "${RUSTUP_TOOLCHAIN}" --installed \
  | grep -q '^x86_64-unknown-linux-musl'; then
  echo "no-FMA path under qemu-x86_64 -cpu Nehalem"
  CARGO_TARGET_X86_64_UNKNOWN_LINUX_MUSL_RUNNER="qemu-x86_64 -cpu Nehalem" \
    run_cargo test -p rgsafemath-core --target x86_64-unknown-linux-musl \
      --test kernel_bits --test certified_hard_cases
else
  echo "the musl target is absent; the Nehalem run was skipped"
fi

opts_rows() {
  local kitlib="${CARGO_TARGET_DIR:-$root/target}/release/librgsafemath.so"
  local out="${RGSAFEMATH_HARNESS_LOG:-/tmp/rgsafemath-harness}"
  local r=0
  local order
  mkdir -p "${out}"
  make -C verify/harness time_f64_opts
  echo "prefix and norm-tail comparison, five rounds, one thread"
  while [[ "${r}" -lt 5 ]]; do
    order="forward"
    if [[ $((r % 2)) -eq 1 ]]; then
      order="flip"
    fi
    if command -v taskset >/dev/null 2>&1; then
      taskset -c 0 ./verify/harness/time_f64_opts "${kitlib}" "${order}" \
        >"${out}/f64-opts-r${r}.txt"
    else
      ./verify/harness/time_f64_opts "${kitlib}" "${order}" \
        >"${out}/f64-opts-r${r}.txt"
    fi
    r=$((r + 1))
  done
  python3 - "${out}" <<'PY'
import pathlib, statistics, sys
root = pathlib.Path(sys.argv[1])
rows = []
for path in sorted(root.glob("f64-opts-r*.txt")):
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 12 or parts[0] != "opts" or parts[1] != "name":
            continue
        rec = {}
        rec["round"] = path.stem
        i = 0
        while i < len(parts) - 1:
            key, val = parts[i], parts[i + 1]
            if key in {"name", "n", "prefix", "tail", "median_ns", "ns_per_elem", "bytes_per_s", "bits", "match"}:
                rec[key] = val
            i += 1
        rows.append(rec)
keys = sorted({(r["name"], r["n"]) for r in rows})
def series(name, n, prefix, tail):
    return [float(r["median_ns"]) for r in rows if r["name"] == name and r["n"] == n and r["prefix"] == prefix and r["tail"] == tail]
print("option ratios, one-step over two-step, and 2048 over 256")
for name, n in keys:
    two = series(name, n, "256", "1")
    one = series(name, n, "256", "0")
    long = series(name, n, "2048", "1")
    if len(two) == len(one) and two:
        pairs = [a / b for a, b in zip(one, two)]
        print(f"tail {name} n {n} quotient {statistics.median(one) / statistics.median(two):.3f} paired {statistics.median(pairs):.3f}")
    if len(two) == len(long) and two:
        pairs = [a / b for a, b in zip(long, two)]
        print(f"prefix {name} n {n} quotient {statistics.median(long) / statistics.median(two):.3f} paired {statistics.median(pairs):.3f}")
bits = sorted({(r["name"], r["n"], r["prefix"], r["tail"], r["bits"], r["match"]) for r in rows})
for item in bits:
    print("bits", *item)
PY
}

if [[ "$bench" -eq 1 ]]; then
  echo "library timings; an OpenMP reference stays in its own process"
  echo "OMP_PROC_BIND is unset"
  develop_rows
  harness_rows
  opts_rows
  echo "one thread on cpu 0"
  pinned 1 0 run --release -p rgsafemath-core --features par \
    --example float64_repro -- --bench
  pinned 1 0 run --release -p rgsafemath-core --features par \
    --example binary128_repro -- --bench
  cores="$(nproc)"
  if [[ "${cores}" -ge 4 ]]; then
    echo "four threads on cpus 0-3"
    pinned 4 0-3 run --release -p rgsafemath-core --features par \
      --example float64_repro -- --bench
    pinned 4 0-3 run --release -p rgsafemath-core --features par \
      --example binary128_repro -- --bench
  else
    last="$((cores - 1))"
    echo "this host has ${cores} cpus; pinning 0-${last}"
    pinned "${cores}" "0-${last}" run --release -p rgsafemath-core --features par \
      --example float64_repro -- --bench
    pinned "${cores}" "0-${last}" run --release -p rgsafemath-core --features par \
      --example binary128_repro -- --bench
  fi
fi

echo "reproducer finished"
