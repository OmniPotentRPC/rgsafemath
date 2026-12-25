#!/bin/bash
# Compares the functions in all floating-point environments, for one target.
#
#     run.sh TARGET ROUNDS STEP...
#
# Steps: exact bounds scalars pool traps debugtraps scan tests short suite clippy
# TARGET is x86_64-unknown-linux-gnu, i686-unknown-linux-gnu or aarch64-unknown-linux-gnu.
# BASE=COMMIT also runs the steps bounds, scalars, pool and short with the library of that commit.
# The report is in envcheck-TARGET/report.txt.
set -uo pipefail
target=$1 rounds=$2; shift 2
root=$(git rev-parse --show-toplevel); cd "$root" || exit 2
out=$root/envcheck-$target; mkdir -p "$out"
report=$out/report.txt; : > "$report"
exec > >(tee -a "$report") 2>&1
objdump=objdump run=
if [ "$target" = aarch64-unknown-linux-gnu ] && [ "$(uname -m)" != aarch64 ]; then
  objdump=aarch64-linux-gnu-objdump
  run="qemu-aarch64 -L /usr/aarch64-linux-gnu"
  export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc
  export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUNNER=$run
fi
echo "commit $(git rev-parse HEAD), target $target, $(grep -m1 'model name' /proc/cpuinfo | sed 's/.*: //')"

# build NAME PROFILE: the comparison program with the library of the checked-out sources
build() {
  local flags=(--release)
  [ "$2" = debug ] && flags=()
  cargo build --quiet "${flags[@]}" --target "$target" -p rgsafemath-core --features par \
    --example envcheck > "$out/build-$1.log" 2>&1 || { tail -40 "$out/build-$1.log"; exit 1; }
  cp "target/$target/$2/examples/envcheck" "$out/$1"
}

build new release
if [ -n "${BASE:-}" ]; then
  tree=$out/base-tree
  [ -d "$tree" ] || git worktree add --quiet --detach "$tree" "$BASE" || exit 1
  mkdir -p "$tree/crates/rgsafemath-core/examples"
  cp crates/rgsafemath-core/examples/envcheck.rs "$tree/crates/rgsafemath-core/examples/"
  (cd "$tree" && CARGO_TARGET_DIR=$out/base-target cargo build --quiet --release --target "$target" \
    -p rgsafemath-core --features par --example envcheck) > "$out/build-old.log" 2>&1 \
    || { tail -40 "$out/build-old.log"; exit 1; }
  cp "$out/base-target/$target/release/examples/envcheck" "$out/old"
fi
programs="new"
[ -n "${BASE:-}" ] && programs="old new"

for step in "$@"; do
  echo; echo "===== $step"
  case $step in
    exact) for seed in 1 2; do $run "$out/new" exact $seed "$rounds"; echo "exit $?"; done ;;
    bounds) for p in $programs; do echo "--- $p"; $run "$out/$p" bounds 1 $((rounds * 20)) | cut -c1-240; done ;;
    scalars) $run "$out/new" scalars 1 $((rounds * 10)) ;;
    pool)
      for p in $programs; do
        for env in default flush up; do
          RAYON_NUM_THREADS=4 $run "$out/$p" pool $env > "$out/pool-$p-$env"
        done
        for env in flush up; do
          echo "--- $p: other results after the pool has started in the environment $env"
          diff "$out/pool-$p-default" "$out/pool-$p-$env" | grep '^>'
        done
      done ;;
    traps|debugtraps)
      c=$out/new
      [ $step = debugtraps ] && { build debug debug; c=$out/debug; }
      $c traps 1 $((rounds / 5 + 1)) > "$out/$step.txt"; echo "exit $?"
      grep -v "^0x" "$out/$step.txt"
      sort -u -k1,1 "$out/$step.txt" | grep "^0x" > "$out/$step.at"
      echo "$(wc -l < "$out/$step.at") instructions outside the guard raise an exception"
      head -40 "$out/$step.at" | while read -r at rest; do
        echo "$at $rest"
        addr2line -e "$c" -fiC "$at" | paste - - | head -4 | sed 's/^/      /; s/\/rustc[^ ]*library/std/; s/\/home[^ ]*crates/crates/'
      done ;;
    scan)
      cargo build --quiet --release --target "$target" -p rgsafemath-capi || exit 1
      python3 scripts/envcheck/guardscan.py "target/$target/release/librgsafemath.so" $objdump \
        '^rgsafemath_(exact_gemm|gemm_exact_residual|centered_crt|output_lattice|repro|exact_sum_sign|sym_gev_exact|fast_acc_sum|binary128)' ;;
    tests)
      for profile in "" --release; do
        for features in "--features par" ""; do
          echo "--- cargo test $profile $features --lib environment"
          cargo test $profile --target "$target" -p rgsafemath-core $features --lib -- environment \
            > "$out/tests.log" 2>&1; echo "exit $?"
          grep "^test \|^test result\|panicked\|left\|right\|signal\|^error" "$out/tests.log" | head -40
        done
      done ;;
    short)
      for turn in 1 2 3; do for p in $programs; do echo "--- $p, turn $turn"; $run "$out/$p" short; done; done ;;
    suite)
      for features in "--features par" ""; do
        echo "--- cargo test --release -p rgsafemath-core $features"
        cargo test --release --target "$target" -p rgsafemath-core $features > "$out/suite.log" 2>&1; echo "exit $?"
        grep "^test result\|FAILED\|panicked\|^error" "$out/suite.log" | head -60
      done ;;
    clippy)
      cargo clippy --workspace --all-targets --all-features -- -D warnings > "$out/clippy.log" 2>&1; echo "exit $?"
      grep -A12 "^error\|^warning" "$out/clippy.log" | head -80 ;;
  esac
done
echo "envcheck done"
