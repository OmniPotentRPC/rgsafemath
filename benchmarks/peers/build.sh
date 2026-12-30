#!/usr/bin/env bash
# Builds the peer benchmark driver and one arm for each library into OUT.
#
#   benchmarks/peers/build.sh OUT
#
# Run it from the repository root, inside a job. The variables below come from the job
# configuration. An arm whose module does not load is left out with a line on stderr.
# OUT/arms.txt lists the arms that were built and OUT/toolchain.txt the compilers.
#
#   PEER_MODULE_INIT     script that defines `module`, read when the shell has none
#   PEER_GCC_MODULE      compiler module
#   PEER_RUST_MODULE     Rust module, or empty to take cargo from PATH
#   PEER_EIGEN_MODULES   Eigen modules, one arm each
#   PEER_CBLAS           entries "name|module|library|defines", one arm each; the defines
#                        are those of arm_cblas.c, separated by commas
#   PEER_CARGO_TARGET    Cargo target directory
#   PEER_RUST_CRATES     features of rust/Cargo.toml, one Rust arm each; empty builds none
#   PEER_RUST_VARIANTS   lines "suffix|rustflags", one set of Rust arms each
set -euo pipefail

OUT="${1:?usage: build.sh OUT}"
HERE="benchmarks/peers"
mkdir -p "${OUT}"
OUT="$(cd "${OUT}" && pwd)"
ARMS=()

if ! command -v module >/dev/null 2>&1; then
  set +eu
  # shellcheck source=/dev/null
  source "${PEER_MODULE_INIT:?no module command and no PEER_MODULE_INIT}"
  set -eu
fi

# The module command reads variables that may be unset.
mod() {
  local status=0
  set +u
  module "$@" || status=$?
  set -u
  return "${status}"
}

mod load "${PEER_GCC_MODULE}"
if [[ -n "${PEER_RUST_MODULE:-}" ]]; then
  mod load "${PEER_RUST_MODULE}"
fi
{
  gcc --version | head -1
  g++ --version | head -1
  rustc --version
  cargo --version
} >"${OUT}/toolchain.txt"

CFLAGS=(-O3 -march=native -std=gnu11 -fPIC -fvisibility=hidden -Wall -Wextra -I"${HERE}")

gcc -O2 -std=gnu11 -Wall -Wextra -I"${HERE}" "${HERE}/bench_peers.c" -ldl -lm -o "${OUT}/bench_peers"

# The library itself, for this CPU and for any x86-64 CPU with detection at run time. Its
# BLAS symbols are a second arm from the source of every other CBLAS peer. -Bsymbolic
# binds the calls of each arm to the copy of the library inside it.
build_library() {
  local name="$1" flags="$2" suffix="$3"
  local target="${PEER_CARGO_TARGET}/${name}"
  RUSTFLAGS="${flags}" CARGO_TARGET_DIR="${target}" cargo build --release --locked \
    -p rgsafemath-capi -p rgsafemath-blas
  gcc "${CFLAGS[@]}" -Iinclude -DPEER_SUFFIX="\"${suffix}\"" -shared -Wl,-Bsymbolic \
    "${HERE}/arm_rgsafemath.c" "${target}/release/librgsafemath.a" -lm -lpthread -ldl \
    -o "${OUT}/arm_rgsafemath${suffix}.so"
  gcc "${CFLAGS[@]}" -DPEER_NAME="\"rgsafemath-blas${suffix}\"" -DPEER_DSUM -shared \
    -Wl,-Bsymbolic "${HERE}/arm_cblas.c" "${target}/release/librgsafemath_blas.a" -lm -lpthread \
    -ldl -o "${OUT}/arm_rgsafemath-blas${suffix}.so"
  ARMS+=("${OUT}/arm_rgsafemath${suffix}.so" "${OUT}/arm_rgsafemath-blas${suffix}.so")
}
build_library native "-C target-cpu=native -C linker=gcc" ""
build_library generic "-C linker=gcc" "-generic"

gcc "${CFLAGS[@]}" -DPEER_NAME='"loops-o3"' -shared "${HERE}/arm_loops.c" -lm -o "${OUT}/arm_loops-o3.so"
gcc "${CFLAGS[@]}" -ffast-math -DPEER_NAME='"loops-fast"' -shared "${HERE}/arm_loops.c" -lm \
  -o "${OUT}/arm_loops-fast.so"
ARMS+=("${OUT}/arm_loops-o3.so" "${OUT}/arm_loops-fast.so")

# The Rust peers. Each crate is its own arm, so one that does not build leaves the others.
while IFS='|' read -r suffix flags; do
  for crate in ${PEER_RUST_CRATES:-}; do
    target="${PEER_CARGO_TARGET}/rust${suffix:--base}"
    if PEER_SUFFIX="${suffix}" PEER_RUSTFLAGS="${flags}" RUSTFLAGS="${flags} -C linker=gcc" \
      CARGO_TARGET_DIR="${target}" cargo build --release --locked \
      --manifest-path "${HERE}/rust/Cargo.toml" --no-default-features --features "${crate}"; then
      cp "${target}/release/libpeer_rust.so" "${OUT}/arm_rust-${crate}${suffix}.so"
      ARMS+=("${OUT}/arm_rust-${crate}${suffix}.so")
    else
      echo "skipped rust ${crate}${suffix}: the build failed" >&2
    fi
  done
done <<<"${PEER_RUST_VARIANTS:-|}"

for entry in ${PEER_CBLAS:-}; do
  IFS='|' read -r name module_name library defines <<<"${entry}"
  if ! mod load "${module_name}"; then
    echo "skipped ${name}: module ${module_name} did not load" >&2
    continue
  fi
  root_var="EBROOT$(echo "${module_name%%/*}" | tr '[:lower:]' '[:upper:]' | sed 's/-/MIN/g')"
  root="${!root_var}"
  read -r -a define_list <<<"${defines//,/ }"
  gcc "${CFLAGS[@]}" -DPEER_NAME="\"${name}\"" "${define_list[@]}" -shared "${HERE}/arm_cblas.c" \
    -L"${root}/lib" -Wl,-rpath,"${root}/lib" -l"${library}" -o "${OUT}/arm_${name}.so"
  ARMS+=("${OUT}/arm_${name}.so")
  mod unload "${module_name}"
done

for module_name in ${PEER_EIGEN_MODULES:-}; do
  if ! mod load "${module_name}"; then
    echo "skipped ${module_name}: the module did not load" >&2
    continue
  fi
  version="${module_name#*/}"
  version="${version%%-*}"
  g++ -O3 -march=native -DNDEBUG -std=c++20 -fPIC -fvisibility=hidden -Wall -Wextra -I"${HERE}" \
    -I"${EBROOTEIGEN}/include" -DPEER_NAME="\"eigen-${version}\"" -shared "${HERE}/arm_eigen.cpp" \
    -o "${OUT}/arm_eigen-${version}.so"
  ARMS+=("${OUT}/arm_eigen-${version}.so")
  mod unload "${module_name}"
done

printf '%s\n' "${ARMS[@]}" >"${OUT}/arms.txt"
echo "built: ${ARMS[*]}"
