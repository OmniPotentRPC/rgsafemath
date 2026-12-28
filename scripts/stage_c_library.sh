#!/usr/bin/env bash
# Build the C library and collect it, its headers, its pkg-config file and the license in
# one directory, then compile the C and the C++ test against that directory and run them,
# once with the shared and once with the static library.
# Usage: stage_c_library.sh <directory>
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$1"
stage="$(cd "$1" && pwd)"

if [ "$(uname -s)" = Darwin ]; then
  (cd "${root}" && cargo build --release -p rgsafemath-capi)
  built="${root}/target/release"
  shared=librgsafemath.dylib
  libs_private="-lm"
else
  # Cargo alone leaves the symbols of the Rust standard library global in the archive.
  # They clash with a static library that another Rust version built.
  build="${root}/target/c-library"
  cmake -S "${root}" -B "${build}" -DCMAKE_BUILD_TYPE=Release \
    -DRGSAFEMATH_BUILD_TESTS=OFF -DRGSAFEMATH_BUILD_FORTRAN=OFF
  cmake --build "${build}"
  built="${build}/rgsafemath-stage"
  shared=librgsafemath.so
  libs_private="-lm -ldl -lpthread"
fi
cp "${built}/${shared}" "${built}/librgsafemath.a" "${root}"/include/*.h* "${root}/LICENSE" "${stage}/"
if [ "$(uname -s)" = Darwin ]; then
  install_name_tool -id "@rpath/${shared}" "${stage}/${shared}"
fi
version="$(cd "${root}" && python3 -c 'import tomllib
print(tomllib.load(open("Cargo.toml", "rb"))["workspace"]["package"]["version"])')"
cat >"${stage}/rgsafemath.pc" <<EOF
prefix=\${pcfiledir}
libdir=\${prefix}
includedir=\${prefix}

Name: rgsafemath
Description: Certified IEEE-754 numerical kernels
Version: ${version}
Libs: -L\${libdir} -lrgsafemath
Libs.private: ${libs_private}
Cflags: -I\${includedir}
EOF

work="$(mktemp -d)"
trap 'rm -rf "${work}"' EXIT
# The linker prefers the shared library, so the static one is tested from a copy without it.
cp -R "${stage}" "${work}/static"
rm "${work}/static/${shared}"

check() {
  local kind="$1" dir="$2"
  shift 2
  local cflags libs
  read -ra cflags <<<"$(PKG_CONFIG_PATH="${dir}" pkg-config --cflags rgsafemath)"
  read -ra libs <<<"$(PKG_CONFIG_PATH="${dir}" pkg-config "$@" --libs rgsafemath)"
  "${CC:-cc}" -std=c11 -Wall -Wextra -Werror "${cflags[@]}" "${root}/tests/c_abi_test.c" \
    "${libs[@]}" -Wl,-rpath,"${dir}" -lm -o "${work}/c_${kind}"
  "${work}/c_${kind}"
  "${CXX:-c++}" -std=c++20 -Wall -Wextra -Werror -O3 -ffp-contract=fast "${cflags[@]}" \
    "${root}/tests/cpp_api_test.cpp" "${libs[@]}" -Wl,-rpath,"${dir}" -lm -o "${work}/cpp_${kind}"
  "${work}/cpp_${kind}"
  echo "the ${kind} C library passes the C and the C++ test"
}
check shared "${stage}"
check static "${work}/static" --static
if [ "$(uname -s)" != Darwin ]; then
  python3 "${root}/scripts/check_archive_symbols.py" nm "${stage}/librgsafemath.a"
  python3 "${root}/scripts/check_archive_link.py" "${stage}/librgsafemath.a" "${CC:-cc}"
fi
