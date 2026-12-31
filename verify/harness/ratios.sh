#!/bin/sh
# Pair the timed rows of run_measure.sh.
# Each line gives the quotient of the medians and the median of the paired ratios.
# A ratio below 1 means the new side is faster.
set -eu
out="${1:?log directory}"
here="$(cd "$(dirname "$0")" && pwd)"

# Emit side, round, key, and median_ns from one log.
rows() {
  side="$1"
  round="$2"
  file="$3"
  accmode="$4"
  [ -f "$file" ] || return 0
  awk -v side="$side" -v round="$round" -v accmode="$accmode" '
    function field(name,    i) {
        for (i = 1; i < NF; i++) if ($i == name) return $(i + 1)
        return ""
    }
    /median_ns/ {
        med = field("median_ns")
        if ($1 == "label") {
            key = field("kind") "_n" field("n") "_z" field("zeros")
            if (field("prefetch_bytes") != "" && field("prefetch_bytes") != "0")
                key = key "_pf" field("prefetch_bytes")
            else if (field("prefetch") != "0") key = key "_prefetch"
            if (field("proof") != "" && field("proof") != "0")
                key = key "_proof" field("proof")
            print side, round, key, med
        } else if ($1 == "ref" && ($2 == "plain" || $2 == "eigen")) {
            key = field("kind") "_n" field("n") "_z" field("zeros")
            print side, round, key, med
        } else if ($1 == "lib" && field("acc") != "") {
            key = $2 "_" field("acc")
            print side, round, key, med
        } else if ($1 == "ref" && ($2 == "qblas" || $2 == "quadmath")) {
            if (accmode == "both") {
                print side, round, $3 "_plain", med
                print side, round, $3 "_reproducible", med
            }
        }
    }
  ' "$file"
}

pair() {
  title="$1"
  new="$2"
  ref="$3"
  echo "## $title"
  r=0
  while [ -f "$out/$new-r$r.txt" ]; do
    rows new "$r" "$out/$new-r$r.txt" both
    rows ref "$r" "$out/$ref-r$r.txt" both
    r=$((r + 1))
  done | awk -f "$here/ratios.awk"
}

pair "float64 one thread, new over develop" f64-tip-serial f64-develop-serial
pair "float64 one thread, new over native Eigen" f64-tip-serial f64-eigen-native-1
pair "float64 one thread, new over native plain loop" f64-tip-serial f64-plain-native-1
pair "float64 one thread, new over contraction-off Eigen" f64-tip-serial f64-eigen-off-1
pair "float64 one thread, new over contraction-off plain loop" f64-tip-serial f64-plain-off-1
pair "float64 one thread, new over baseline Eigen" f64-tip-serial f64-eigen-base-1
pair "float64 four threads, new over native Eigen" f64-tip-serial4 f64-eigen-native-4
pair "float64 four threads, new over native plain loop" f64-tip-serial4 f64-plain-native-4
pair "float64 four threads, new over contraction-off Eigen" f64-tip-serial4 f64-eigen-off-4
pair "float64 four threads, new over contraction-off plain loop" f64-tip-serial4 f64-plain-off-4
pair "float64 four-thread lanes, new over native Eigen" f64-tip-lanes f64-eigen-native-4
pair "float64 four-thread blocks, new over native Eigen" f64-tip-blocks f64-eigen-native-4
pair "binary128 one thread, new over develop" b128-tip-1 b128-develop-1
pair "binary128 four threads, new over develop" b128-tip-4 b128-develop-4
pair "binary128 one thread, new over libquadmath" b128-tip-1 b128-quad-1
pair "binary128 four threads, new over libquadmath" b128-tip-4 b128-quad-4
if [ -f "$out/b128-qblas-1-r0.txt" ]; then
  pair "binary128 one thread, new over QBLAS" b128-tip-1 b128-qblas-1
  pair "binary128 four threads, new over QBLAS" b128-tip-4 b128-qblas-4
fi
