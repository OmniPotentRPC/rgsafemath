#!/bin/sh
# Link an AVX-512 translation unit ahead of a baseline translation unit.
# Then compile one C translation unit and one C++ translation unit against the
# public headers. Each of those calls one existing float64 symbol and one
# binary128 symbol.
# Usage: header_linkage_test.sh [runner...]
# The runner is a CPU emulator such as `qemu-x86_64 -cpu Nehalem`.
set -eu
root=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
lib=${RGSAFEMATH_LIBDIR:-"${LIBDIR:-$root/target/release}"}
cc=${CC:-gcc}
cxx=${CXX:-c++}
static=
if [ "${RGSAFEMATH_STATIC:-0}" = 1 ]; then
    static=-static
fi
# Optional architecture flag for the C and C++ linkage units.
# The no-FMA emulator job sets `-march=x86-64`.
march=${RGSAFEMATH_MARCH:-}
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
"$cxx" -std=c++20 -O0 -march=x86-64 -mavx512f -mfma -ffp-contract=off -I"$root/include" \
    -c "$root/tests/header_linkage_wide.cpp" -o "$out/wide.o"
"$cxx" -std=c++20 -O0 -march=x86-64 -ffp-contract=off -I"$root/include" \
    -c "$root/tests/header_linkage_base.cpp" -o "$out/base.o"
"$cxx" $static "$out/wide.o" "$out/base.o" -L"$lib" -lrgsafemath -Wl,-rpath,"$lib" \
    -lm -ldl -lpthread -o "$out/header_linkage"
"$@" "$out/header_linkage"

# A plugin can include the table kernel without adding it to its dynamic ABI.
cat >"$out/consumer.cpp" <<'EOF'
#include "rgsafemath_scalar.hpp"
extern "C" double consumer_exp(double x) {
    return rgsafemath::exp_table(x);
}
EOF
"$cxx" -std=c++20 -O0 -fPIC -shared $march -I"$root/include" "$out/consumer.cpp" -o "$out/consumer.so"
case $(uname -s) in
    Darwin) nm -gU -C "$out/consumer.so" ;;
    *) nm -D -C --defined-only "$out/consumer.so" ;;
esac >"$out/exports"
grep -q 'consumer_exp$' "$out/exports"
if grep -E 'rgsafemath::(detail::table_exp::|exp_table)' "$out/exports"; then
    echo "table exponential leaked into the consumer ABI" >&2
    exit 1
fi

cat >"$out/link.c" <<'EOF'
#include "rgsafemath.h"
int link_c(void) {
    rgsafemath_binary128_t one = {0, 0x3fff000000000000ULL};
    rgsafemath_binary128_t out;
    double roundoff = rgsafemath_unit_roundoff();
    int rc = rgsafemath_binary128_add(&one, &one, &out);
    return rc == 0 && out.hi == 0x4000000000000000ULL && roundoff > 0.0;
}
EOF

cat >"$out/link.cpp" <<'EOF'
#include "rgsafemath.hpp"
extern "C" int link_c(void);
int main() {
    if (!link_c()) return 1;
    rgsafemath_binary128_t one{0, 0x3fff000000000000ULL};
    auto two = rgsafemath::binary128_add(one, one);
    double roundoff = rgsafemath::unit_roundoff();
    return two.hi == 0x4000000000000000ULL && roundoff > 0.0 ? 0 : 1;
}
EOF

"$cc" -std=c11 -Wall -Wextra -Werror $march -I"$root/include" -c "$out/link.c" -o "$out/link.o"
# `$static` follows `RGSAFEMATH_STATIC`.
# An emulated CPU then does not load the runner loader.
"$cxx" -std=c++20 -Wall -Wextra -Werror $march $static -I"$root/include" "$out/link.cpp" "$out/link.o" \
    -L"$lib" -lrgsafemath -Wl,-rpath,"$lib" -ldl -lpthread -lm -o "$out/link_test"
"$@" "$out/link_test"
echo "header linkage test passed"
