#!/bin/sh
# Compile each public header as the only include of a file, in every language
# standard that it promises, with strict warnings as errors.
# Usage: headers_alone_test.sh [C++ compiler...]
# The C compiler has the name of the C++ compiler: gcc-14 for g++-14.
# CPPFLAGS holds the include paths of Eigen, MPI and UCX. RGSAFEMATH_HEADERS
# names the headers to compile where one of the three is missing. CXXFLAGS goes
# to every C++ compilation, for example to choose the C++ library.
set -eu
root=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
[ "$#" -gt 0 ] || set -- "${CXX:-c++}"
# rgsafemath_lanes.hpp includes these two parts, once for each set of lanes.
parts='-e rgsafemath_lanes_body.hpp -e rgsafemath_lanes_each.hpp'
# shellcheck disable=SC2086
headers=${RGSAFEMATH_HEADERS:-$(cd "$root/include" && ls | grep -v $parts)}
warnings='-Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror'
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
bad=0

# compile NAME COMMAND...: the first lines of the errors follow a failure.
compile() {
    name=$1
    shift
    if ! "$@" 2>"$out/errors"; then
        echo "$name: does not compile"
        grep -m 3 'error' "$out/errors"
        bad=1
    fi
}

# The newest standards have a preliminary name in older compilers.
standard() {
    for name in "$2" "$3"; do
        if echo 'int x;' | "$1" -std="$name" -x "$4" -fsyntax-only - 2>/dev/null; then
            echo "-std=$name"
            return
        fi
    done
}

for cxx in "$@"; do
    cc=$(echo "$cxx" | sed 's/clang++/clang/; s/g++/gcc/; s/c++/cc/')
    c_standards="-std=c11 -std=c17 $(standard "$cc" c23 c2x c)"
    cxx_standards="-std=c++20 $(standard "$cxx" c++23 c++2b c++) $(standard "$cxx" c++26 c++2c c++)"
    for header in $headers; do
        case $header in
        *.hpp) old_cxx= ;;
        *)
            old_cxx='-std=c++11 -std=c++17'
            printf '#include "%s"\nextern int not_empty;\n' "$header" >"$out/alone.c"
            for std in $c_standards; do
                # shellcheck disable=SC2086
                compile "$cc $std $header" "$cc" $std $warnings ${CPPFLAGS:-} \
                    -I"$root/include" -fsyntax-only "$out/alone.c"
            done
            ;;
        esac
        printf '#include "%s"\n' "$header" >"$out/alone.cpp"
        for std in $old_cxx $cxx_standards; do
            for language in '' '-fno-exceptions -fno-rtti'; do
                # shellcheck disable=SC2086
                compile "$cxx $std $language $header" "$cxx" $std $language $warnings \
                    ${CPPFLAGS:-} ${CXXFLAGS:-} -I"$root/include" -fsyntax-only "$out/alone.cpp"
            done
        done
    done
done
[ "$bad" = 0 ] && echo "every header compiles alone"
exit "$bad"
