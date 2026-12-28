#!/usr/bin/env bash
# Install the wheel or the sdist of a release from dist/ into a fresh environment for each
# Python version and call a few functions.
#   smoke_dist.sh VERSION wheel|sdist
set -euo pipefail

export VERSION="$1"
kind="$2"
case "${kind}" in
  wheel) pythons=(3.10 3.13 3.14) ;;
  sdist) pythons=(3.12) ;;
  *) echo "usage: smoke_dist.sh VERSION wheel|sdist" >&2; exit 2 ;;
esac
dist="$PWD/dist"
work="$(mktemp -d)"
# Outside the checkout, so that neither its files nor its settings are used.
cd "${work}"
cat > smoke.py <<'PY'
import importlib.metadata
import os
from pathlib import Path
import sys

import rgsafemath

expected = os.environ["VERSION"]
dist = importlib.metadata.version("rgsafemath")
print(f"rgsafemath {rgsafemath.__version__} distribution {dist} from {rgsafemath.__file__}")
if dist != expected or rgsafemath.__version__ != expected:
    sys.exit(f"installed {dist}, __version__ {rgsafemath.__version__}, expected {expected}")
pkg_dir = Path(rgsafemath.__file__).resolve().parent
for marker in ("py.typed", "__init__.pyi"):
    if not (pkg_dir / marker).is_file():
        sys.exit(f"missing PEP 561 artifact {marker} in {pkg_dir}")
if rgsafemath.verify_no_fp_contraction() is not True:
    sys.exit("verify_no_fp_contraction() is not True")
xs = [1.0e16, 1.0, -1.0e16, 2.0]
if rgsafemath.sum2(xs) != 3.0:
    sys.exit(f"sum2 -> {rgsafemath.sum2(xs)}")
if rgsafemath.repro_sum(xs) != 3.0:
    sys.exit(f"repro_sum -> {rgsafemath.repro_sum(xs)}")
eye = [[1.0, 0.0], [0.0, 1.0]]
value, bound = rgsafemath.ozaki2_gemm(eye, eye, True)
if bound is None:
    sys.exit("certified ozaki2_gemm returned no bound")
if abs(float(value[0][0]) - 1.0) > float(bound[0][0]) + 1e-12:
    sys.exit("ozaki2_gemm identity failed")
if abs(float(value[1][1]) - 1.0) > float(bound[1][1]) + 1e-12:
    sys.exit("ozaki2_gemm identity failed")
erfcx = rgsafemath.erfcx_certified_slice([0.0])
if abs(float(erfcx[0]) - 1.0) > 1e-12:
    sys.exit(f"erfcx_certified_slice(0) -> {erfcx[0]}")
roots = rgsafemath.solve_quadratic_real(1.0, -3.0, 2.0)
if abs(float(roots[0]) - 1.0) > 1e-12 or abs(float(roots[1]) - 2.0) > 1e-12:
    sys.exit(f"solve_quadratic_real -> {roots}")
print(f"Python {sys.version.split()[0]} passed")
PY
for python in "${pythons[@]}"; do
  venv="${work}/${python}"
  uv venv --python "${python}" "${venv}"
  py="${venv}/bin/python"
  if [ ! -x "${py}" ]; then
    py="${venv}/Scripts/python.exe"
  fi
  if [ "${kind}" = sdist ]; then
    uv pip install --python "${py}" "${dist}/rgsafemath-${VERSION}.tar.gz"
  else
    uv pip install --python "${py}" --no-index --no-deps --only-binary :all: --find-links "${dist}" "rgsafemath==${VERSION}"
    uv pip install --python "${py}" "numpy>=1.24"
  fi
  "${py}" smoke.py
done
