#!/usr/bin/env bash
# Collect the C library of a release build, its headers and its pkg-config file in one
# directory, then compile the C and the C++ test against that directory and run them,
# once with the shared and once with the static library.
# Build the library first: cargo build --release -p rgsafemath-capi
# Usage: stage_c_library.sh <directory>
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$1"
stage="$(cd "$1" && pwd)"
built="${root}/target/release"

if [ "$(uname -s)" = Darwin ]; then
  shared=librgsafemath.dylib
  libs_private="-lm"
else
  shared=librgsafemath.so
  libs_private="-lm -ldl -lpthread"
fi
cp "${built}/${shared}" "${built}/librgsafemath.a" "${root}"/include/*.h* "${stage}/"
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
