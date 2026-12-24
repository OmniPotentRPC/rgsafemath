#!/usr/bin/env python3
from __future__ import annotations

import os
import sys

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("CHEMPARSEPLOT_NO_CITE", "1")
os.environ.setdefault("RGPYCRUMBS_NO_CITE", "1")

sys.path.insert(0, "/vendor/chemparseplot")
sys.path.insert(0, "/vendor/rgpycrumbs")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

import chemparseplot
import rgpycrumbs
from chemparseplot._geometry import path_distance
from rgpycrumbs.kinetics import harmonic_log_rates

print(f"chemparseplot {chemparseplot.__version__}")
print(f"rgpycrumbs {rgpycrumbs.__version__}")

images = np.array(
    [[0.0, 0.0, 0.0], [3.0, 4.0, 0.0], [3.0, 4.0, 12.0]],
    dtype=np.float64,
)
distance = np.asarray(path_distance(images), dtype=np.float64)
if not np.allclose(distance, [0.0, 5.0, 17.0]):
    raise SystemExit(f"path_distance {distance}")

reactant = np.array([100.0, 200.0, 400.0], dtype=np.float64)
saddle = np.array([-80.0, 150.0, 300.0], dtype=np.float64)
rates = harmonic_log_rates(reactant, saddle, 0.4, np.array([300.0, 500.0]))
classical = np.asarray(rates.classical, dtype=np.float64)
quantum = np.asarray(rates.quasi_quantum, dtype=np.float64)
if classical.shape != (2,) or quantum.shape != (2,):
    raise SystemExit(f"harmonic_log_rates shape {classical.shape} {quantum.shape}")
if not np.isfinite(classical).all() or not np.isfinite(quantum).all():
    raise SystemExit(f"harmonic_log_rates {rates}")

fig, axes = plt.subplots(1, 2, figsize=(8, 3))
axes[0].plot(np.arange(distance.size), distance)
axes[0].set_title("chemparseplot path_distance")
axes[0].set_ylabel("length")
axes[1].plot([300.0, 500.0], classical, label="classical")
axes[1].plot([300.0, 500.0], quantum, label="quasi-quantum")
axes[1].set_xlabel("T / K")
axes[1].set_ylabel("ln rate")
axes[1].set_title("rgpycrumbs harmonic_log_rates")
axes[1].legend()
fig.tight_layout()
fig.savefig("/tmp/rgsafemath_pyodide.png", dpi=120)
print("FIGURE /tmp/rgsafemath_pyodide.png")
print("DISTANCES " + " ".join(f"{value:.8g}" for value in distance))
