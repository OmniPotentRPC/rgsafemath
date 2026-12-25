#!/bin/sh
# Compile the C++ headers with many sets of flags and compare the bits of the
# code that they put into the caller with the compiled library.
# Usage: header_bits_test.sh [compiler...]
# CXXFLAGS goes to every build, for example to choose the C++ library.
# A row prints the number of functions with other bits, or that the build failed.
set -eu
root=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
lib=${RGSAFEMATH_LIBDIR:-"$root/target/release"}
std=${RGSAFEMATH_CXX_STD:-c++20}
[ "$#" -gt 0 ] || set -- "${CXX:-c++}"
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT

machine='-DBASELINE'
case $(uname -m) in
x86_64)
    if grep -q ' fma ' /proc/cpuinfo; then machine="$machine
-march=haswell"; fi
    if grep -q ' avx512dq ' /proc/cpuinfo; then machine="$machine
-march=skylake-avx512"; fi
    ;;
esac

bad=0
for cxx in "$@"; do
    while read -r math; do
        while read -r cpu; do
            # shellcheck disable=SC2086
            if ! "$cxx" -std="$std" ${CXXFLAGS:-} $math $cpu -I"$root/include" "$root/tests/cpp_header_bits_test.cpp" \
                -L"$lib" -lrgsafemath -Wl,-rpath,"$lib" -lm -o "$out/bits" 2>"$out/errors"; then
                echo "$cxx $math $cpu: does not compile"
                grep -m 3 "error" "$out/errors"
                bad=1
            elif "$out/bits" >"$out/report"; then
                echo "$cxx $math $cpu: same bits"
            else
                echo "$cxx $math $cpu: other bits"
                grep -v ' 0 differ$' "$out/report" | sed 's/^/    /'
                bad=1
            fi
        done <<MACHINE
$machine
MACHINE
    done <<'MATH'
-O0 -ffp-contract=off
-O2
-O3 -ffp-contract=off
-O3 -ffp-contract=fast
-O3 -ffast-math
-Ofast
-O2 -funsafe-math-optimizations
-O2 -frounding-math
MATH
done
exit $bad
