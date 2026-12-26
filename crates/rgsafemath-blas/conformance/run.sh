#!/usr/bin/env bash
# Runs the double precision BLAS and CBLAS testers of the reference LAPACK against
# librgsafemath_blas.
#
#   crates/rgsafemath-blas/conformance/run.sh LAPACK_SOURCE WORK_DIR LIBRARY_DIR
#
# LAPACK_SOURCE is the directory that fetch.sh printed. WORK_DIR receives a copy of the
# reference sources, the reference libraries, the testers and their output. LIBRARY_DIR
# holds librgsafemath_blas.so and librgsafemath_blas.a, which
# `cargo build --release -p rgsafemath-blas` leaves in target/release.
#
# Each tester is linked against the shared library and against the archive, in front of
# the reference libraries, which supply the routines that this library lacks. Each of
# those programs runs once for each mode of the library. The run fails when a routine of
# this library comes from another library, when a tester exits with an error or reports
# a failure, and when the line that reports a pass is absent.
#
# Two programs of this directory run next to the testers. describe.c prints the
# description of the library, which has to name the mode of the run. late.c loads an error
# routine after the library and expects the report of a wrong argument there.
#
# Environment: FC (gfortran), CC (gcc), FFLAGS, CFLAGS, JOBS (the CPU count), and
# STATIC_LIBS, the system libraries behind the archive (-lpthread -ldl).

set -euo pipefail

SOURCE="${1:?usage: run.sh LAPACK_SOURCE WORK_DIR LIBRARY_DIR}"
WORK="${2:?usage: run.sh LAPACK_SOURCE WORK_DIR LIBRARY_DIR}"
LIBRARY_DIR="${3:?usage: run.sh LAPACK_SOURCE WORK_DIR LIBRARY_DIR}"

FC="${FC:-gfortran}"
CC="${CC:-gcc}"
FFLAGS="${FFLAGS:--O2 -frecursive}"
# The C sources of the reference predate C23, which GCC 15 takes as its default.
CFLAGS="${CFLAGS:--O2 -std=gnu17}"
JOBS="${JOBS:-$(nproc)}"
STATIC_LIBS="${STATIC_LIBS:--lpthread -ldl}"
MODES=(plain comp repro)

die() {
  echo "conformance: $*" >&2
  exit 1
}

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOURCE="$(cd "${SOURCE}" && pwd)"
LIBRARY_DIR="$(cd "${LIBRARY_DIR}" && pwd)"
SHARED="${LIBRARY_DIR}/librgsafemath_blas.so"
ARCHIVE="${LIBRARY_DIR}/librgsafemath_blas.a"
[[ -f "${SHARED}" ]] || die "no shared library at ${SHARED}"
[[ -f "${ARCHIVE}" ]] || die "no archive at ${ARCHIVE}"
[[ -f "${SOURCE}/make.inc.example" ]] || die "${SOURCE} is not a LAPACK source directory"

mkdir -p "${WORK}"
WORK="$(cd "${WORK}" && pwd)"
REFERENCE="${WORK}/lapack"
OBJECTS="${WORK}/objects"
PROGRAMS="${WORK}/programs"
RUNS="${WORK}/runs"
mkdir -p "${REFERENCE}" "${OBJECTS}" "${PROGRAMS}" "${RUNS}"

# The reference BLAS and CBLAS, built by the make files of the reference in a copy of its
# sources.
cp -a "${SOURCE}/BLAS" "${SOURCE}/CBLAS" "${SOURCE}/Makefile" "${REFERENCE}/"
cp "${SOURCE}/make.inc.example" "${REFERENCE}/make.inc"
make -C "${REFERENCE}" -j "${JOBS}" blaslib cblaslib \
  FC="${FC}" CC="${CC}" FFLAGS="${FFLAGS}" CFLAGS="${CFLAGS}" >"${WORK}/reference-build.log" 2>&1 ||
  die "the reference libraries did not build, see ${WORK}/reference-build.log"
REFBLAS="${REFERENCE}/librefblas.a"
REFCBLAS="${REFERENCE}/libcblas.a"
[[ -f "${REFBLAS}" && -f "${REFCBLAS}" ]] || die "the reference libraries are missing"

# The objects of the testers.
read -r -a FFLAGS_WORDS <<<"${FFLAGS}"
read -r -a CFLAGS_WORDS <<<"${CFLAGS}"
read -r -a STATIC_LIBS_WORDS <<<"${STATIC_LIBS}"
for name in dblat1 dblat2 dblat3; do
  "${FC}" "${FFLAGS_WORDS[@]}" -c "${REFERENCE}/BLAS/TESTING/${name}.f" -o "${OBJECTS}/${name}.o"
done
for name in c_dblat1 c_dblat2 c_dblat3; do
  "${FC}" "${FFLAGS_WORDS[@]}" -c "${REFERENCE}/CBLAS/testing/${name}.f" \
    -o "${OBJECTS}/${name}.o"
done
for name in c_dblas1 c_dblas2 c_dblas3 c_d2chke c_d3chke auxiliary c_xerbla; do
  "${CC}" "${CFLAGS_WORDS[@]}" -I"${REFERENCE}/CBLAS/include" -I"${REFERENCE}/CBLAS/testing" \
    -c "${REFERENCE}/CBLAS/testing/${name}.c" -o "${OBJECTS}/${name}.o"
done

# The error routine that late.c loads, in a library of its own.
"${CC}" "${CFLAGS_WORDS[@]}" -shared -fPIC "${HERE}/late_xerbla.c" \
  -o "${PROGRAMS}/liblate_xerbla.so"

# Each tester: its name, its objects, the reference libraries behind it, and the routines
# of this library that it tests.
TESTERS=(
  "xblat1d|dblat1|blas|ddot_ daxpy_ dscal_ dnrm2_ dasum_"
  "xblat2d|dblat2|blas|dgemv_"
  "xblat3d|dblat3|blas|dgemm_ dsyrk_"
  "xdcblat1|c_dblat1 c_dblas1|cblas|cblas_ddot cblas_daxpy cblas_dscal cblas_dnrm2 cblas_dasum"
  "xdcblat2|c_dblat2 c_dblas2 c_d2chke auxiliary c_xerbla|cblas|cblas_dgemv"
  "xdcblat3|c_dblat3 c_dblas3 c_d3chke auxiliary c_xerbla|cblas|cblas_dgemm cblas_dsyrk"
)

# Links one tester against one form of the library and checks where the routines of this
# library come from.
link() {
  local variant="$1" program="$2" objects="$3" behind="$4" routines="$5"
  local out="${PROGRAMS}/${program}.${variant}" log="${PROGRAMS}/${program}.${variant}.link.log"
  local -a inputs=() libraries=("${REFBLAS}") trace=()
  local object routine
  for object in ${objects}; do
    inputs+=("${OBJECTS}/${object}.o")
  done
  if [[ "${behind}" == "cblas" ]]; then
    libraries=("${REFCBLAS}" "${REFBLAS}")
  fi
  for routine in ${routines}; do
    trace+=("-Wl,--trace-symbol=${routine}")
  done
  if [[ "${variant}" == "shared" ]]; then
    "${FC}" "${FFLAGS_WORDS[@]}" -o "${out}" "${inputs[@]}" "${SHARED}" "${libraries[@]}" \
      "${trace[@]}" >"${log}" 2>&1 || die "${program}.${variant} did not link, see ${log}"
  else
    "${FC}" "${FFLAGS_WORDS[@]}" -o "${out}" "${inputs[@]}" "${ARCHIVE}" "${libraries[@]}" \
      "${STATIC_LIBS_WORDS[@]}" "${trace[@]}" >"${log}" 2>&1 ||
      die "${program}.${variant} did not link, see ${log}"
  fi
  for routine in ${routines}; do
    # The linker names each file that defines the routine. Exactly one does, and it is
    # this library.
    local defined
    defined="$(grep -E ": definition of ${routine}\$" "${log}" || true)"
    [[ "$(grep -c . <<<"${defined}")" -eq 1 ]] ||
      die "${program}.${variant}: ${routine} has not one definition: ${defined:-none}"
    grep -q "librgsafemath_blas" <<<"${defined}" ||
      die "${program}.${variant}: ${routine} comes from ${defined}"
  done
}

# Links one program of this directory against one form of the library, without the
# reference libraries.
own() {
  local variant="$1" name="$2"
  local out="${PROGRAMS}/${name}.${variant}" log="${PROGRAMS}/${name}.${variant}.link.log"
  local -a library=("${SHARED}" -ldl)
  if [[ "${variant}" == "static" ]]; then
    library=("${ARCHIVE}" "${STATIC_LIBS_WORDS[@]}" -lm)
  fi
  "${CC}" "${CFLAGS_WORDS[@]}" -I"${HERE}/../include" -o "${out}" "${HERE}/${name}.c" \
    "${library[@]}" >"${log}" 2>&1 || die "${name}.${variant} did not link, see ${log}"
}

# The library names the mode that RGSAFEMATH_BLAS selects.
describe() {
  local variant="$1" mode="$2" out="$3" text
  text="$(RGSAFEMATH_BLAS="${mode}" "${PROGRAMS}/describe.${variant}")" ||
    die "describe.${variant} exited with an error with the mode ${mode}"
  printf '%s\n' "${text}" >"${out}"
  [[ " ${text} " == *" mode=${mode} "* ]] ||
    die "the ${variant} library names another mode than ${mode}: ${text}"
}

# An error routine that the process loads after the library receives the reports. The
# report before the load goes to the standard error stream.
late() {
  local variant="$1"
  local out="${RUNS}/${variant}/late.txt"
  mkdir -p "${RUNS}/${variant}"
  "${PROGRAMS}/late.${variant}" "${PROGRAMS}/liblate_xerbla.so" >"${out}" 2>&1 ||
    die "late.${variant}: no report reached the error routine of the late library, see ${out}"
  grep -q 'On entry to DGEMM parameter number 4 had an illegal value' "${out}" ||
    die "late.${variant}: no report on the standard error stream before the load, see ${out}"
  grep -q '^late: routine=DGEMM  info=3 result=7$' "${out}" ||
    die "late.${variant}: the late error routine saw another report, see ${out}"
  echo "ok ${variant} late-error-routine"
}

# No line of a tester reports a failure.
clean() {
  local out="$1"
  local words='FAIL|FATAL|SUSPECT|NOT DETECTED|XERBLA WAS CALLED|WAS NOT TESTED'
  words="${words}|WILL NOT BE TESTED|AMEND DATA FILE"
  if grep -nE "${words}" "${out}" >&2; then
    die "${out} reports a failure"
  fi
}

# The level 1 testers print one line for each subprogram and one for each pass.
level1() {
  local out="$1" count="$2" prefix="$3"
  shift 3
  clean "${out}"
  local tested passed name
  tested="$(grep -c 'Test of subprogram number' "${out}" || true)"
  passed="$(grep -c -- '----- PASS -----' "${out}" || true)"
  [[ "${tested}" -eq "${count}" && "${passed}" -eq "${count}" ]] ||
    die "${out}: ${passed} of ${tested} subprograms passed, and ${count} are expected"
  for name in "$@"; do
    grep -qE "Test of subprogram number +[0-9]+ +${prefix}${name} *\$" "${out}" ||
      die "${out}: ${prefix}${name} was not tested"
  done
}

# The level 2 and 3 testers of the Fortran interface.
level23() {
  local out="$1" name
  shift
  clean "${out}"
  grep -q 'END OF TESTS' "${out}" || die "${out}: the tester did not finish"
  for name in "$@"; do
    grep -qE "^ ${name} +PASSED THE COMPUTATIONAL TESTS \( *[0-9]+ CALLS\)" "${out}" ||
      die "${out}: no pass of the computational tests of ${name}"
    grep -qE "^ ${name} +PASSED THE TESTS OF ERROR-EXITS" "${out}" ||
      die "${out}: no pass of the error exits of ${name}"
  done
}

# The level 2 and 3 testers of the C interface, which run in both storage orders.
clevel23() {
  local out="$1" name
  shift
  clean "${out}"
  grep -q 'END OF TESTS' "${out}" || die "${out}: the tester did not finish"
  grep -q 'COLUMN-MAJOR AND ROW-MAJOR DATA LAYOUTS ARE TESTED' "${out}" ||
    die "${out}: the tester did not run both storage orders"
  for name in "$@"; do
    grep -qE "^ ${name} +PASSED THE COLUMN-MAJOR COMPUTATIONAL TESTS \( *[0-9]+ CALLS\)" \
      "${out}" || die "${out}: no column-major pass of ${name}"
    grep -qE "^ ${name} +PASSED THE ROW-MAJOR +COMPUTATIONAL TESTS \( *[0-9]+ CALLS\)" \
      "${out}" || die "${out}: no row-major pass of ${name}"
    grep -qE "^ ${name} +PASSED THE TESTS OF ERROR-EXITS" "${out}" ||
      die "${out}: no pass of the error exits of ${name}"
  done
}

# Runs one tester in a directory and fails on an exit status other than 0.
tester() {
  local dir="$1" mode="$2" program="$3" input="$4" output="$5"
  (cd "${dir}" && RGSAFEMATH_BLAS="${mode}" "${program}" <"${input}" >"${output}") ||
    die "${program} exited with an error in ${dir} with the mode ${mode}"
}

# Runs the six testers of one form of the library in one mode.
run() {
  local variant="$1" mode="$2"
  local dir="${RUNS}/${variant}/${mode}"
  mkdir -p "${dir}"
  cp "${REFERENCE}/BLAS/TESTING/dblat2.in" "${REFERENCE}/BLAS/TESTING/dblat3.in" \
    "${REFERENCE}/CBLAS/testing/din2" "${REFERENCE}/CBLAS/testing/din3" "${dir}/"
  tester "${dir}" "${mode}" "${PROGRAMS}/xblat1d.${variant}" /dev/null dblat1.out
  # These two write the file that the first line of their input names.
  tester "${dir}" "${mode}" "${PROGRAMS}/xblat2d.${variant}" dblat2.in dblat2.stdout
  tester "${dir}" "${mode}" "${PROGRAMS}/xblat3d.${variant}" dblat3.in dblat3.stdout
  tester "${dir}" "${mode}" "${PROGRAMS}/xdcblat1.${variant}" /dev/null dtest1.out
  tester "${dir}" "${mode}" "${PROGRAMS}/xdcblat2.${variant}" din2 dtest2.out
  tester "${dir}" "${mode}" "${PROGRAMS}/xdcblat3.${variant}" din3 dtest3.out
  level1 "${dir}/dblat1.out" 13 "" DDOT DAXPY DSCAL DNRM2 DASUM
  level23 "${dir}/dblat2.out" DGEMV
  level23 "${dir}/dblat3.out" DGEMM DSYRK
  level1 "${dir}/dtest1.out" 10 "CBLAS_" DDOT DAXPY DSCAL DNRM2 DASUM
  clevel23 "${dir}/dtest2.out" cblas_dgemv
  clevel23 "${dir}/dtest3.out" cblas_dgemm cblas_dsyrk
  describe "${variant}" "${mode}" "${dir}/config.txt"
  echo "ok ${variant} ${mode}"
}

for variant in shared static; do
  for tester in "${TESTERS[@]}"; do
    IFS='|' read -r program objects behind routines <<<"${tester}"
    link "${variant}" "${program}" "${objects}" "${behind}" "${routines}"
  done
  own "${variant}" describe
  own "${variant}" late
  for mode in "${MODES[@]}"; do
    run "${variant}" "${mode}"
  done
  late "${variant}"
done
echo "conformance: passed, output in ${RUNS}"
