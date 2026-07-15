"""Standalone REPL: build, validate, and persist the cu2o building-block optical
model (analytic step edge + resonant peaks), fit directly against the raw
NEXAFS beta -- no bare-atom or oc.csv normalization (see building_block.py).

Run interactively cell-by-cell (# %%) or top to bottom with `uv run python`.
"""

# %% Imports
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from optical_model import build_material_model, load_material_model, save_material_model
from utils.helpers.io import read_oc

MATERIAL = "cu2o"
CHEMICAL = "Cu2O"
TMP_DIR = Path(__file__).resolve().parent.parent.parent / "tmp"
TMP_DIR.mkdir(exist_ok=True)

# %% 1. Build the model from raw NEXAFS data
model = build_material_model(MATERIAL, CHEMICAL)
print(
    f"{MATERIAL}: step-edge RMSE(beta) = {model.step_edge.rmse:.3g}, "
    f"peak scale = {model.peak_scale:.4g}, peak RMSE(beta) = {model.peak_rmse:.3g}"
)
print(model.step_edge)
print(model.peaks)

# %% 2. Compare against the raw experimental beta (with peaks) over the full range
df_beta = read_oc(MATERIAL, "exp", "beta")
beta_ref = np.interp(model.energy, df_beta["energy"].to_numpy(), df_beta["beta"].to_numpy())
beta_rmse = float(np.sqrt(np.mean((model.beta - beta_ref) ** 2)))
print(f"{MATERIAL}: full-range RMSE vs exp beta.csv = {beta_rmse:.3g}")

fig, axes = plt.subplots(2, 1, figsize=(6, 6), sharex=True)
axes[0].plot(model.energy, beta_ref, color="C2", lw=0.9, label="exp beta.csv")
axes[0].plot(model.energy, model.beta, color="C1", lw=1.0, ls="--", label="building block")
axes[0].set_ylabel("beta")
axes[0].legend(frameon=False, fontsize=8)
axes[0].set_title(f"{MATERIAL}: building-block model vs raw NEXAFS")

axes[1].plot(model.energy, model.delta, color="C0", lw=1.0)
axes[1].axhline(0.0, color="0.5", lw=0.6)
axes[1].set_ylabel("delta (nominal scale)")
axes[1].set_xlabel("Energy (eV)")
fig.tight_layout()
fig.savefig(TMP_DIR / f"optical_model_{MATERIAL}.png", dpi=150)
plt.close(fig)

# %% 3. Persist to @models/optical/cu2o/bb/{step_edge,peaks}.csv
paths = save_material_model(model)
print(f"Saved: {paths}")

# %% 4. Read-parity check -- reload from disk with no refitting and compare
reloaded = load_material_model(MATERIAL, CHEMICAL)
max_beta_diff = float(np.max(np.abs(reloaded.beta - model.beta)))
max_delta_diff = float(np.max(np.abs(reloaded.delta - model.delta)))
print(f"read parity: max|beta diff| = {max_beta_diff:.3e}, max|delta diff| = {max_delta_diff:.3e}")
assert max_beta_diff < 1e-12, "reloaded beta does not match the in-memory model"
assert max_delta_diff < 1e-12, "reloaded delta does not match the in-memory model"
print(f"{MATERIAL}: read parity confirmed -- reload reproduces the in-memory model exactly.")
