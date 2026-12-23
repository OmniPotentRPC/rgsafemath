#!/usr/bin/env python3
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

import chemparseplot
import rgpycrumbs
from chemparseplot.util import blue_norm2_rows
from rgpycrumbs.kinetics import harmonic_log_rates

print(f"chemparseplot {chemparseplot.__version__}")
print(f"rgpycrumbs {rgpycrumbs.__version__}")

coords = np.array(
    [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
    dtype=np.float64,
)
target = np.array([0.1, 0.2, 0.0], dtype=np.float64)
distances = np.asarray(blue_norm2_rows(coords - target), dtype=np.float64)

reactant = np.array([120.0, 340.0, 890.0, 1500.0, 3100.0], dtype=np.float64)
saddle = np.array([-90.0, 200.0, 700.0, 1400.0, 2800.0], dtype=np.float64)
temperature = np.linspace(250.0, 800.0, 12)
rates = harmonic_log_rates(reactant, saddle, 0.35, temperature)

fig, axes = plt.subplots(1, 2, figsize=(8, 3))
axes[0].bar(np.arange(distances.size), distances)
axes[0].set_title("chemparseplot blue_norm2_rows")
axes[0].set_ylabel("length")
axes[1].plot(temperature, np.asarray(rates.classical, dtype=np.float64), label="classical")
axes[1].plot(
    temperature,
    np.asarray(rates.quasi_quantum, dtype=np.float64),
    label="quasi-quantum",
)
axes[1].set_xlabel("T / K")
axes[1].set_ylabel("ln rate")
axes[1].set_title("rgpycrumbs harmonic_log_rates")
axes[1].legend()
fig.tight_layout()
fig.savefig("/tmp/rgsafemath_pyodide.png", dpi=120)
print("FIGURE /tmp/rgsafemath_pyodide.png")
print("DISTANCES " + " ".join(f"{value:.8g}" for value in distances))
