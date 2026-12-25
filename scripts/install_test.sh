#!/usr/bin/env bash
# Install the library with CMake and with Meson, static and shared, each time into an empty prefix,
# and build the programs of examples/consumer against it: through find_package, pkg-config, a
# subdirectory of a CMake project and a subproject of a Meson project.
# Usage: scripts/install_test.sh
# CARGO_BUILD_TARGET selects the Rust target. CMAKE_TOOLCHAIN_FILE and MESON_CROSS_FILE hold the
# cross compiler for it, and RUNNER a program that starts the results.
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export CMAKE_GENERATOR=${CMAKE_GENERATOR:-Ninja}
export CMAKE_CROSSCOMPILING_EMULATOR=${RUNNER:-}
cross=()
if [ -n "${MESON_CROSS_FILE:-}" ]; then
  cross=(--cross-file "$MESON_CROSS_FILE")
fi

consumer=$work/consumer
cp -r "$root/examples/consumer" "$consumer"

cmake_consumer() { # name, cmake arguments
  local build=$work/$1
  shift
  cmake -S "$consumer" -B "$build" -DCMAKE_BUILD_TYPE=Release "$@" >"$work/log" 2>&1 &&
    cmake --build "$build" >"$work/log" 2>&1 &&
    ctest --test-dir "$build" --output-on-failure >"$work/log" 2>&1 || fail
}

meson_consumer() { # name, meson arguments
  local build=$work/$1
  shift
  meson setup "$build" "$consumer" "${cross[@]}" "$@" >"$work/log" 2>&1 &&
    meson test -C "$build" >"$work/log" 2>&1 || fail
}

fail() {
  cat "$work/log"
  exit 1
}

for kind in static shared; do
  shared=OFF
  if [ "$kind" = shared ]; then
    shared=ON
  fi

  echo "CMake, $kind"
  cmake -S "$root" -B "$work/cmake-$kind" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=$shared \
    -DRGSAFEMATH_BUILD_TESTS=OFF -DCMAKE_INSTALL_PREFIX=/nonexistent >"$work/log" 2>&1 &&
    cmake --build "$work/cmake-$kind" >"$work/log" 2>&1 &&
    cmake --install "$work/cmake-$kind" --prefix "$work/installed" >"$work/log" 2>&1 || fail
  # The package files hold no absolute path, so the tree can move.
  prefix=$work/cmake-prefix-$kind
  mv "$work/installed" "$prefix"
  (cd "$prefix" && find . -type f -o -type l | sort)
  cmake_consumer "cmake-$kind-find-package" -DCMAKE_PREFIX_PATH="$prefix"
  pc=$(dirname "$(find "$prefix" -name rgsafemath.pc)")
  PKG_CONFIG_PATH=$pc LD_LIBRARY_PATH=$(dirname "$pc") meson_consumer "cmake-$kind-pkg-config"
  cmake_consumer "cmake-$kind-subdirectory" -DRGSAFEMATH_SOURCE="$root" -DBUILD_SHARED_LIBS=$shared

  echo "Meson, $kind"
  prefix=$work/meson-prefix-$kind
  meson setup "$work/meson-$kind" "$root" "${cross[@]}" --buildtype=release --prefix="$prefix" \
    -Ddefault_library=$kind -Dbuild_tests=false >"$work/log" 2>&1 &&
    meson install -C "$work/meson-$kind" >"$work/log" 2>&1 || fail
  (cd "$prefix" && find . -type f -o -type l | sort)
  pc=$(dirname "$(find "$prefix" -name rgsafemath.pc)")
  PKG_CONFIG_PATH=$pc LD_LIBRARY_PATH=$(dirname "$pc") meson_consumer "meson-$kind-pkg-config"
done

mkdir "$consumer/subprojects"
ln -s "$root" "$consumer/subprojects/rgsafemath"
for kind in static shared; do
  echo "Meson subproject, $kind"
  meson_consumer "subproject-$kind" --force-fallback-for=rgsafemath,rgsafemath_f90 \
    -Drgsafemath:default_library=$kind
done
echo "all consumers pass"
