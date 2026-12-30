#!/usr/bin/env bash
# Writes a FlexiBLAS backend that puts librgsafemath_blas in front of another backend.
#
#   crates/rgsafemath-blas/flexiblas/stack.sh LIBRARY UNDER OUT
#
# LIBRARY is the path of librgsafemath_blas.so. UNDER is the file of a backend of FlexiBLAS,
# such as libflexiblas_openblas.so in the directory `flexiblas` beside libflexiblas. OUT is
# the backend to write.
#
# OUT holds no code. It names LIBRARY and UNDER as its dependencies, in that order.
# FlexiBLAS looks a routine up in a backend and then in the dependencies of that backend, in
# their order. So the routines of this library come from LIBRARY, and every other routine
# comes from UNDER with the settings that UNDER brings. Select the result with FLEXIBLAS=OUT,
# or under a name in a configuration file of FlexiBLAS.
#
# FlexiBLAS can also take LIBRARY by itself as a backend. It then fills each missing
# routine from its reference BLAS. FlexiBLAS 3.4.80 to 3.5.0 also read past the arguments
# of a lookup when a backend has no SDOT, which can stop the program as it starts.
#
# Environment: CC (gcc).

set -euo pipefail

USAGE="usage: stack.sh LIBRARY UNDER OUT"
LIBRARY="${1:?${USAGE}}"
UNDER="${2:?${USAGE}}"
OUT="${3:?${USAGE}}"
CC="${CC:-gcc}"

die() {
  echo "stack: $*" >&2
  exit 1
}

# The path of a file with its directory resolved.
absolute() {
  echo "$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
}

[[ -f "${LIBRARY}" ]] || die "no library at ${LIBRARY}"
[[ -f "${UNDER}" ]] || die "no backend at ${UNDER}"
LIBRARY="$(absolute "${LIBRARY}")"
UNDER="$(absolute "${UNDER}")"

# --no-as-needed keeps both dependencies, though OUT refers to no name of either. The run
# paths let the loader find each one from its own directory.
"${CC}" -shared -o "${OUT}" -Wl,--no-as-needed "${LIBRARY}" "${UNDER}" \
  "-Wl,-rpath,$(dirname "${LIBRARY}")" "-Wl,-rpath,$(dirname "${UNDER}")" ||
  die "the link of ${OUT} failed"
echo "stack: wrote ${OUT}: $(basename "${LIBRARY}") in front of $(basename "${UNDER}")"
