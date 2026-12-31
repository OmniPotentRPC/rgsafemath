#!/bin/sh
# Run the independent harness against two libraries.
# Library processes and OpenMP references are separate processes.
# OMP_PROC_BIND is left unset.
# ROUNDS repeats the timed rows. ratios.sh then reports both ratios.
set -eu
unset OMP_PROC_BIND || true
cd "$(dirname "$0")"
tip="${1:?tip librgsafemath.so}"
base="${2:?develop librgsafemath.so}"
out="${3:?log directory}"
rounds="${ROUNDS:-5}"
mkdir -p "$out"

run() {
  name="$1"
  shift
  echo "RUN $name"
  "$@" >"$out/$name.txt" 2>"$out/$name.err"
}

# Develop's wide plain product drops the exponent. The harness records that
# mismatch and the timing rows still run.
run_keep() {
  name="$1"
  shift
  echo "RUN $name"
  set +e
  "$@" >"$out/$name.txt" 2>"$out/$name.err"
  echo "$?" >"$out/$name.exit"
  set -e
}

# One thread is pinned to CPU 0. Four threads use CPUs 0-3.
run bit-tip ./bit_f64 "$tip"
run bit-develop ./bit_f64 "$base"
run bit-b128-tip ./bit_b128 "$tip"
run_keep bit-b128-develop ./bit_b128 "$base"

r=0
while [ "$r" -lt "$rounds" ]; do
  run "f64-tip-serial-r$r" taskset -c 0 env RAYON_NUM_THREADS=1 ./time_f64_lib "$tip" tip serial
  run "f64-develop-serial-r$r" taskset -c 0 env RAYON_NUM_THREADS=1 ./time_f64_lib "$base" develop serial
  run "f64-tip-lanes-r$r" taskset -c 0-3 env RAYON_NUM_THREADS=4 ./time_f64_lib "$tip" tip lanes
  run "f64-tip-blocks-r$r" taskset -c 0-3 env RAYON_NUM_THREADS=4 ./time_f64_lib "$tip" tip blocks
  run "f64-tip-serial4-r$r" taskset -c 0-3 env RAYON_NUM_THREADS=4 ./time_f64_lib "$tip" tip serial

  run "f64-plain-native-1-r$r" taskset -c 0 env OMP_NUM_THREADS=1 ./time_f64_plain_native native 1
  run "f64-plain-base-1-r$r" taskset -c 0 env OMP_NUM_THREADS=1 ./time_f64_plain_base x86-64 1
  run "f64-plain-off-1-r$r" taskset -c 0 env OMP_NUM_THREADS=1 ./time_f64_plain_off native-off 1
  run "f64-plain-native-4-r$r" taskset -c 0-3 env OMP_NUM_THREADS=4 ./time_f64_plain_native native 4
  run "f64-plain-base-4-r$r" taskset -c 0-3 env OMP_NUM_THREADS=4 ./time_f64_plain_base x86-64 4
  run "f64-plain-off-4-r$r" taskset -c 0-3 env OMP_NUM_THREADS=4 ./time_f64_plain_off native-off 4

  run "f64-eigen-native-1-r$r" taskset -c 0 env OMP_NUM_THREADS=1 ./time_f64_eigen_native native 1
  run "f64-eigen-base-1-r$r" taskset -c 0 env OMP_NUM_THREADS=1 ./time_f64_eigen_base x86-64 1
  run "f64-eigen-off-1-r$r" taskset -c 0 env OMP_NUM_THREADS=1 ./time_f64_eigen_off native-off 1
  run "f64-eigen-native-4-r$r" taskset -c 0-3 env OMP_NUM_THREADS=4 ./time_f64_eigen_native native 4
  run "f64-eigen-base-4-r$r" taskset -c 0-3 env OMP_NUM_THREADS=4 ./time_f64_eigen_base x86-64 4
  run "f64-eigen-off-4-r$r" taskset -c 0-3 env OMP_NUM_THREADS=4 ./time_f64_eigen_off native-off 4

  run "b128-tip-1-r$r" taskset -c 0 env RAYON_NUM_THREADS=1 ./time_b128_lib "$tip" 1
  run "b128-develop-1-r$r" taskset -c 0 env RAYON_NUM_THREADS=1 ./time_b128_lib "$base" 1
  run "b128-tip-4-r$r" taskset -c 0-3 env RAYON_NUM_THREADS=4 ./time_b128_lib "$tip" 4
  run "b128-develop-4-r$r" taskset -c 0-3 env RAYON_NUM_THREADS=4 ./time_b128_lib "$base" 4

  run "b128-quad-1-r$r" taskset -c 0 env OMP_NUM_THREADS=1 ./time_b128_quad 1
  run "b128-quad-4-r$r" taskset -c 0-3 env OMP_NUM_THREADS=4 ./time_b128_quad 4

  if [ -x ./time_b128_qblas ]; then
    run "b128-qblas-1-r$r" taskset -c 0 env OMP_NUM_THREADS=1 ./time_b128_qblas 1
    run "b128-qblas-4-r$r" taskset -c 0-3 env OMP_NUM_THREADS=4 ./time_b128_qblas 4
  fi
  r=$((r + 1))
done

sh ./ratios.sh "$out" >"$out/ratios.txt"
echo MEASURE_OK
