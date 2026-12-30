#!/usr/bin/env bash
# Runs librgsafemath_blas behind FlexiBLAS: in a backend that FlexiBLAS loads, and as a
# preload in front of the backend that FlexiBLAS selects by itself.
#
#   crates/rgsafemath-blas/flexiblas/run.sh LIBRARY_DIR WORK_DIR
#
# LIBRARY_DIR holds librgsafemath_blas.so, which `cargo build --release -p rgsafemath-blas`
# leaves in target/release. WORK_DIR receives the check program and the output of the runs.
#
# check.c calls each routine of the library through FlexiBLAS, with both interfaces, and a
# few routines that the library lacks. It runs in five arrangements:
#
#   selected   the backend that FlexiBLAS selects by itself
#   reference  the reference backend of FlexiBLAS
#   stacked    FLEXIBLAS set to the backend that stack.sh writes, which puts the library in
#              front of the selected backend, once for each mode
#   named      the stacked backend under a name in a configuration file
#   preload    the library preloaded in front of the selected backend, once for each mode
#
# The first two show that the checks pass on another BLAS. For the others the dynamic
# linker reports where each routine came from (LD_DEBUG=bindings). The run fails when a
# routine of this library came from another file, and when a routine that the library lacks
# came from another file than the one that serves the selected backend. check.py repeats
# the checks from NumPy and SciPy when PYTHON imports both, and timing.py prints the times
# of a few calls in the four arrangements other than `named`.
#
# Environment: CC (gcc), CFLAGS, FLEXIBLAS_CFLAGS, FLEXIBLAS_LIBS and FLEXIBLAS_LIBDIR (from
# pkg-config), FLEXIBLAS_UNDER (the file of the selected backend; by default the file
# libflexiblas_NAME.so in the directory `flexiblas` of FLEXIBLAS_LIBDIR, with NAME the name
# of that backend in lower case), REFERENCE_BACKEND (NETLIB), and PYTHON (python3; an empty
# value skips NumPy and SciPy).

set -euo pipefail

LIBRARY_DIR="${1:?usage: run.sh LIBRARY_DIR WORK_DIR}"
WORK="${2:?usage: run.sh LIBRARY_DIR WORK_DIR}"

CC="${CC:-gcc}"
CFLAGS="${CFLAGS:--O2 -std=gnu17 -Wall -Wextra}"
REFERENCE_BACKEND="${REFERENCE_BACKEND:-NETLIB}"
PYTHON="${PYTHON-python3}"
MODES=(plain comp repro)
FORTRAN_NAMES=(ddot_ dnrm2_ dasum_ daxpy_ dscal_ dgemv_ dgemm_ dsyrk_)
C_NAMES=(cblas_ddot cblas_dnrm2 cblas_dasum cblas_daxpy cblas_dscal cblas_dgemv
  cblas_dgemm cblas_dsyrk)
# Routines that check.c calls and the library lacks.
OTHER_NAMES=(dtrsm_ dcopy_)
# What NumPy calls for its products, and what the wrappers of SciPy call in check.py.
NUMPY_NAMES=(cblas_ddot cblas_dgemv cblas_dgemm cblas_dsyrk)
SCIPY_NAMES=(ddot_ dnrm2_ dasum_ daxpy_ dscal_ dgemm_ dsyrk_)

die() {
  echo "flexiblas: $*" >&2
  exit 1
}

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LIBRARY_DIR="$(cd "${LIBRARY_DIR}" && pwd)"
SHARED="${LIBRARY_DIR}/librgsafemath_blas.so"
[[ -f "${SHARED}" ]] || die "no shared library at ${SHARED}"
mkdir -p "${WORK}"
WORK="$(cd "${WORK}" && pwd)"
RUNS="${WORK}/runs"
mkdir -p "${RUNS}"

# A run starts from the settings of the installation alone.
unset FLEXIBLAS FLEXIBLAS_CONFIG FLEXIBLAS_HOOK RGSAFEMATH_BLAS LD_PRELOAD

FLEXIBLAS_CFLAGS="${FLEXIBLAS_CFLAGS:-$(pkg-config --cflags flexiblas)}"
FLEXIBLAS_LIBS="${FLEXIBLAS_LIBS:-$(pkg-config --libs flexiblas)}"
read -r -a CFLAGS_WORDS <<<"${CFLAGS}"
read -r -a FLEXIBLAS_CFLAGS_WORDS <<<"${FLEXIBLAS_CFLAGS}"
read -r -a FLEXIBLAS_LIBS_WORDS <<<"${FLEXIBLAS_LIBS}"
# The directory of libflexiblas goes into the check program as a run path. A module system
# may name that directory to the linker and leave the loader without it.
FLEXIBLAS_LIBDIR="${FLEXIBLAS_LIBDIR-$(pkg-config --variable=libdir flexiblas)}"
RUN_PATH_WORDS=()
if [[ -n "${FLEXIBLAS_LIBDIR}" ]]; then
  RUN_PATH_WORDS=("-Wl,-rpath,${FLEXIBLAS_LIBDIR}")
fi

CHECK="${WORK}/check"
"${CC}" "${CFLAGS_WORDS[@]}" "${FLEXIBLAS_CFLAGS_WORDS[@]}" "${HERE}/check.c" -o "${CHECK}" \
  "${FLEXIBLAS_LIBS_WORDS[@]}" ${RUN_PATH_WORDS[@]+"${RUN_PATH_WORDS[@]}"} -ldl \
  >"${WORK}/check.build.log" 2>&1 ||
  die "check.c did not build, see ${WORK}/check.build.log"

# The value of one tab-separated field of an output file.
field() {
  sed -n "s/^$1\t//p" "$2" | head -n 1 | tr '\t' ' '
}

# Runs a checker in one arrangement and one mode: the name of the arrangement, the library
# argument, the mode, the command of the checker, a `--`, and the environment of the
# arrangement.
run_check() {
  local name="$1" library="$2" mode="$3"
  shift 3
  local -a command=()
  while [[ "$1" != "--" ]]; do
    command+=("$1")
    shift
  done
  shift
  local out="${RUNS}/${name}.${mode}.out"
  env "$@" RGSAFEMATH_BLAS="${mode}" "${command[@]}" "${library}" "${mode}" >"${out}" 2>&1 ||
    die "${name} ${mode}: the check failed, see ${out}"
  grep -q -x $'values\tok' "${out}" || die "${name} ${mode}: no line reports the values, see ${out}"
  echo "ok ${name} ${mode}: $(field answer "${out}")"
}

# Runs a checker under LD_DEBUG=bindings in the mode `plain`. It keeps the lines that bind a
# name to this library, and those of the routines that the library lacks. The arguments are
# those of run_check without the mode.
trace() {
  local name="$1" library="$2"
  shift 2
  local -a command=()
  while [[ "$1" != "--" ]]; do
    command+=("$1")
    shift
  done
  shift
  local raw="${RUNS}/${name}.bindings" out="${RUNS}/${name}.traced.out"
  env "$@" RGSAFEMATH_BLAS=plain LD_DEBUG=bindings LD_DEBUG_OUTPUT="${raw}" \
    "${command[@]}" "${library}" plain >"${out}" 2>&1 ||
    die "${name}: the traced run failed, see ${out}"
  local all="${RUNS}/${name}.every-binding" others
  others="$(
    IFS='|'
    echo "${OTHER_NAMES[*]}"
  )"
  cat "${raw}".* >"${all}"
  grep -E "to [^ ]*librgsafemath_blas\.so \[0\]: normal symbol" "${all}" \
    >"${RUNS}/${name}.here" || true
  grep -E "normal symbol .(${others})." "${all}" >"${RUNS}/${name}.others" || true
  rm -f "${raw}".* "${all}"
}

# How many of the names given after the run were bound to this library in that run.
bound() {
  local name="$1" routine count=0
  shift
  for routine in "$@"; do
    if grep -q -E "symbol .${routine}.\$" "${RUNS}/${name}.here"; then
      count=$((count + 1))
    fi
  done
  echo "${count}"
}

# Fails unless each name given after the run was bound to this library in that run.
require_bound() {
  local name="$1" routine
  shift
  for routine in "$@"; do
    grep -q -E "symbol .${routine}.\$" "${RUNS}/${name}.here" ||
      die "${name}: ${routine} did not come from this library, see ${RUNS}/${name}.here"
  done
}

# The file that answered a lookup in one run: the run, the file that asked, and the name.
# A line of the dynamic linker reads
#   PID: binding file ASKING [0] to ANSWERING [0]: normal symbol `NAME'
answered() {
  awk -v asking="$(basename "$2")" -v name="\`$3'" '
    $2 == "binding" && $3 == "file" && $6 == "to" && $11 == name {
      count = split($4, from, "/")
      if (from[count] != asking) next
      count = split($7, to, "/")
      print to[count]
    }' "${RUNS}/$1.others" | sort -u | tr '\n' ' ' | sed 's/ $//'
}

# Fails unless each routine that the library lacks came, in one run, from the file that
# serves the selected backend: the run, and the file that asks in that run.
require_selected_server() {
  local name="$1" asking="$2" routine want got
  for routine in "${OTHER_NAMES[@]}"; do
    want="$(answered selected "${FLEXIBLAS_UNDER}" "${routine}")"
    got="$(answered "${name}" "${asking}" "${routine}")"
    [[ -n "${want}" ]] ||
      die "selected: no lookup of ${routine} from ${FLEXIBLAS_UNDER}, see ${RUNS}/selected.others"
    [[ "${got}" == "${want}" ]] ||
      die "${name}: ${routine} came from '${got}', and the selected backend takes it from '${want}'"
    echo "   ${routine} from ${got}, as in the selected backend"
  done
}

echo "flexiblas $(pkg-config --modversion flexiblas 2>/dev/null || echo unknown)"

SELECTED_ENV=()
REFERENCE_ENV=("FLEXIBLAS=${REFERENCE_BACKEND}")
PRELOAD_ENV=("LD_PRELOAD=${SHARED}")

# The checks on another BLAS.
run_check selected - plain "${CHECK}" -- ${SELECTED_ENV[@]+"${SELECTED_ENV[@]}"}
SELECTED_NAME="$(field backend "${RUNS}/selected.plain.out")"
echo "   selected backend: ${SELECTED_NAME}"
run_check reference - plain "${CHECK}" -- "${REFERENCE_ENV[@]}"

# The backend that puts the library in front of the selected one, and the configuration
# file that gives it a name.
if [[ -z "${FLEXIBLAS_UNDER:-}" ]]; then
  [[ -n "${FLEXIBLAS_LIBDIR}" ]] ||
    die "FLEXIBLAS_LIBDIR is empty; set FLEXIBLAS_UNDER to the file of the backend ${SELECTED_NAME}"
  FLEXIBLAS_UNDER="${FLEXIBLAS_LIBDIR}/flexiblas/libflexiblas_${SELECTED_NAME,,}.so"
fi
[[ -f "${FLEXIBLAS_UNDER}" ]] ||
  die "no file at ${FLEXIBLAS_UNDER}; set FLEXIBLAS_UNDER to the file of the backend ${SELECTED_NAME}"
STACKED="${WORK}/libflexiblas_rgsafemath_stacked.so"
CC="${CC}" "${HERE}/stack.sh" "${SHARED}" "${FLEXIBLAS_UNDER}" "${STACKED}" \
  >"${WORK}/stack.log" 2>&1 || die "stack.sh failed, see ${WORK}/stack.log"
echo "   stacked on: ${FLEXIBLAS_UNDER}"
CONFIG="${WORK}/flexiblasrc"
printf '[RGSAFEMATH]\nlibrary = %s\n' "${STACKED}" >"${CONFIG}"
STACKED_ENV=("FLEXIBLAS=${STACKED}")
NAMED_ENV=("FLEXIBLAS_CONFIG=${CONFIG}" "FLEXIBLAS=RGSAFEMATH")

# The library in a backend.
for mode in "${MODES[@]}"; do
  run_check stacked "${SHARED}" "${mode}" "${CHECK}" -- "${STACKED_ENV[@]}"
done
echo "   backend name: $(field backend "${RUNS}/stacked.plain.out")"
echo "   library: $(field library "${RUNS}/stacked.plain.out")"
run_check named "${SHARED}" plain "${CHECK}" -- "${NAMED_ENV[@]}"
echo "   backend name: $(field backend "${RUNS}/named.plain.out")"
trace selected - "${CHECK}" -- ${SELECTED_ENV[@]+"${SELECTED_ENV[@]}"}
trace stacked "${SHARED}" "${CHECK}" -- "${STACKED_ENV[@]}"
require_bound stacked "${FORTRAN_NAMES[@]}"
echo "ok stacked: FlexiBLAS took ${#FORTRAN_NAMES[@]} Fortran names and" \
  "$(bound stacked "${C_NAMES[@]}") of ${#C_NAMES[@]} C names from the library"
require_selected_server stacked "${STACKED}"

# The library in front of the selected backend.
for mode in "${MODES[@]}"; do
  run_check preload "${SHARED}" "${mode}" "${CHECK}" -- "${PRELOAD_ENV[@]}"
done
echo "   backend name: $(field backend "${RUNS}/preload.plain.out")"
trace preload "${SHARED}" "${CHECK}" -- "${PRELOAD_ENV[@]}"
require_bound preload "${FORTRAN_NAMES[@]}" "${C_NAMES[@]}"
echo "ok preload: the program took ${#FORTRAN_NAMES[@]} Fortran names and ${#C_NAMES[@]} C" \
  "names from the library"
require_selected_server preload "${FLEXIBLAS_UNDER}"

# A wrong argument. The error routine that receives the report may stop the program.
for arrangement in stacked preload; do
  out="${RUNS}/${arrangement}.error.out"
  status=0
  if [[ "${arrangement}" == "stacked" ]]; then
    env "${STACKED_ENV[@]}" "${CHECK}" "${SHARED}" error >"${out}" 2>&1 || status=$?
  else
    env "${PRELOAD_ENV[@]}" "${CHECK}" "${SHARED}" error >"${out}" 2>&1 || status=$?
  fi
  grep -q "DGEMM" "${out}" || die "${arrangement}: no report names DGEMM, see ${out}"
  if grep -q "came back, and C is unchanged" "${out}"; then
    echo "ok ${arrangement} error: reported, and the call came back (status ${status})"
  elif grep -q "came back" "${out}"; then
    die "${arrangement}: the call with a wrong argument changed C, see ${out}"
  else
    echo "ok ${arrangement} error: reported, and the error routine stopped the program" \
      "(status ${status})"
  fi
done

if [[ -z "${PYTHON}" ]]; then
  echo "skipped NumPy and SciPy: PYTHON is empty"
elif ! "${PYTHON}" -c "import numpy, scipy" >/dev/null 2>&1; then
  echo "skipped NumPy and SciPy: ${PYTHON} does not import them"
else
  run_check numpy-selected - plain "${PYTHON}" "${HERE}/check.py" -- \
    ${SELECTED_ENV[@]+"${SELECTED_ENV[@]}"}
  for mode in plain comp; do
    run_check numpy-stacked "${SHARED}" "${mode}" "${PYTHON}" "${HERE}/check.py" -- \
      "${STACKED_ENV[@]}"
    run_check numpy-preload "${SHARED}" "${mode}" "${PYTHON}" "${HERE}/check.py" -- \
      "${PRELOAD_ENV[@]}"
  done
  echo "   numpy $(field numpy "${RUNS}/numpy-stacked.plain.out")," \
    "scipy $(field scipy "${RUNS}/numpy-stacked.plain.out")"
  trace numpy-preload "${SHARED}" "${PYTHON}" "${HERE}/check.py" -- "${PRELOAD_ENV[@]}"
  require_bound numpy-preload "${NUMPY_NAMES[@]}" "${SCIPY_NAMES[@]}"
  echo "ok numpy-preload: NumPy took ${#NUMPY_NAMES[@]} C names and SciPy" \
    "${#SCIPY_NAMES[@]} Fortran names from the library"

  # One thread in every library, as this library has one.
  TIMING="${RUNS}/timing.tsv"
  : >"${TIMING}"
  time_calls() {
    local label="$1"
    shift
    env "$@" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RGSAFEMATH_BLAS=plain \
      "${PYTHON}" "${HERE}/timing.py" "${label}" >>"${TIMING}" ||
      die "the timing of ${label} failed"
  }
  time_calls selected ${SELECTED_ENV[@]+"${SELECTED_ENV[@]}"}
  time_calls reference "${REFERENCE_ENV[@]}"
  time_calls stacked "${STACKED_ENV[@]}"
  time_calls preload "${PRELOAD_ENV[@]}"
  echo "times of one call in nanoseconds, one thread:"
  awk -F'\t' '
    {
      key = $2 "\t" $3
      if (!(key in seen)) {
        seen[key] = 1
        order[++count] = key
      }
      time[key, $1] = $4
    }
    END {
      print "call\tn\tselected\treference\tstacked\tpreload"
      for (i = 1; i <= count; ++i) {
        key = order[i]
        printf "%s\t%s\t%s\t%s\t%s\n", key, time[key, "selected"], time[key, "reference"],
          time[key, "stacked"], time[key, "preload"]
      }
    }' "${TIMING}"
fi

echo "flexiblas: passed"
