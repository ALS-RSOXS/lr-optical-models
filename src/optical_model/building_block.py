"""Full building-block optical model: analytic step edge + resonant peaks.

.. deprecated::
    Prefer :class:`optical_model.optics.OpticalModel` with
    :class:`~optical_model.edge.StepEdge` and :class:`~optical_model.peak_set.PeakSet`,
    constructed via :func:`optical_model.construct.construct_building_block` or
    :func:`optical_model.refine.refine_to_nexafs`. This raw-scale pipeline remains
    for SAXS co-refinement seeds and historical artifacts.

Everything here is fit directly against the raw experimental NEXAFS beta
(``exp/beta.csv``, ``exp/bkg.csv``) on whatever absolute scale that raw
measurement happens to be on -- no bare-atom or ``oc.csv`` normalization, and
no physical density anywhere. The model is therefore only "nominal": correct
in shape, but with one unresolved overall multiplicative unknown shared by
beta and delta alike (equivalent to an unknown sample density). Resolving that
unknown is left to whatever downstream fit has independent information to pin
it down (e.g. the SAXS structure fit, which fits it as a global scale on the
optical constants) -- it is out of scope here by design.

delta is derived by a numerical Kramers-Kronig transform of the *total* raw-
scale beta model (step edge + peaks combined) rather than any independently
normalized reference curve, so it automatically inherits whatever scale beta
is on -- self-consistent by construction, with no separate scale bookkeeping.

Artifacts are persisted under ``@models/optical/<material>/bb/`` as small,
human-readable CSVs (``step_edge.csv``, ``peaks.csv``) so this fit does not
need to be redone to reload a model later.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import hilbert

from utils.helpers.io import model_dir_for, read_oc

from .peaks import (
    fit_peak_scale,
    load_raw_peak_table,
    peak_beta_grid,
    refit_degenerate_peaks,
    sigma_from_width,
)
from .step_edge import StepEdgeParams, fit_step_edge, step_beta_total

DEFAULT_ENERGY_GRID = np.linspace(895.0, 1035.0, 8000)

# Wider fine grid used only for the numerical KK transform, so gradient/Hilbert
# edge effects at the grid boundaries stay well outside DEFAULT_ENERGY_GRID.
_KK_FINE_GRID = np.linspace(850.0, 1080.0, 23_000)
_KK_E_REF = float(_KK_FINE_GRID.min())


def _kk_delta_numeric(energy: np.ndarray, beta: np.ndarray, e_ref: float) -> np.ndarray:
    """Numerical KK dispersion via the Hilbert transform of d(beta)/dE, which
    avoids the divergence a non-zero beta asymptote would otherwise cause.
    Referenced to zero at ``e_ref`` (delta has an arbitrary additive constant;
    here it inherits whatever scale beta is on, evaluated far pre-edge)."""
    dbeta = np.gradient(beta, energy)
    dprime = np.imag(hilbert(dbeta))
    delta = np.concatenate([[0.0], np.cumsum(0.5 * (dprime[1:] + dprime[:-1]) * np.diff(energy))])
    return delta - float(np.interp(e_ref, energy, delta))


@dataclass
class MaterialOpticalModel:
    material: str
    chemical: str
    energy: np.ndarray
    beta: np.ndarray
    delta: np.ndarray
    step_edge: StepEdgeParams
    peaks: pd.DataFrame  # columns: location, width, height (cleaned, unscaled)
    peak_scale: float
    peak_rmse: float

    def as_frame(self) -> pd.DataFrame:
        return pd.DataFrame({"energy": self.energy, "delta": self.delta, "beta": self.beta})


def _assemble(
    energy: np.ndarray,
    step_edge: StepEdgeParams,
    locations: np.ndarray,
    sigmas: np.ndarray,
    amplitudes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """beta on ``energy`` directly; delta via numerical KK of the same total
    beta model evaluated on the wider fine grid, then interpolated."""
    beta = step_beta_total(energy, step_edge) + peak_beta_grid(energy, locations, sigmas, amplitudes)

    beta_fine = step_beta_total(_KK_FINE_GRID, step_edge) + peak_beta_grid(
        _KK_FINE_GRID, locations, sigmas, amplitudes
    )
    delta_fine = _kk_delta_numeric(_KK_FINE_GRID, beta_fine, _KK_E_REF)
    delta = np.interp(energy, _KK_FINE_GRID, delta_fine)
    return beta, delta


def build_material_model(
    material: str, chemical: str, energy: np.ndarray | None = None
) -> MaterialOpticalModel:
    """Fit the step edge, clean up the peak table, fit the peak scale, and
    assemble the full (energy, delta, beta) building-block model."""
    if energy is None:
        energy = DEFAULT_ENERGY_GRID

    step_edge = fit_step_edge(material)

    raw_peaks = load_raw_peak_table(material)
    peaks = refit_degenerate_peaks(material, raw_peaks, step_edge)
    locations = peaks["location"].to_numpy()
    sigmas = sigma_from_width(peaks["width"].to_numpy())
    heights = peaks["height"].to_numpy()

    df_beta = read_oc(material, "exp", "beta")
    energy_beta = df_beta["energy"].to_numpy()
    beta_bkg_on_beta_grid = step_beta_total(energy_beta, step_edge)
    peak_residual = df_beta["beta"].to_numpy() - beta_bkg_on_beta_grid
    peak_scale, peak_rmse = fit_peak_scale(energy_beta, peak_residual, locations, sigmas, heights)

    amplitudes = heights * peak_scale
    beta, delta = _assemble(energy, step_edge, locations, sigmas, amplitudes)

    return MaterialOpticalModel(
        material=material,
        chemical=chemical,
        energy=energy,
        beta=beta,
        delta=delta,
        step_edge=step_edge,
        peaks=peaks,
        peak_scale=peak_scale,
        peak_rmse=peak_rmse,
    )


def _bb_dir(material: str) -> Path:
    out_dir = model_dir_for("optical", material) / "bb"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def save_material_model(model: MaterialOpticalModel) -> dict[str, Path]:
    """Persist the fitted step-edge params and cleaned peak table as small,
    human-readable CSVs under ``@models/optical/<material>/bb/`` -- enough to
    reconstruct the model later without refitting (see :func:`load_material_model`)."""
    out_dir = _bb_dir(model.material)

    step_edge_row = {
        **{k: v for k, v in model.step_edge.__dict__.items()},
        "peak_scale": model.peak_scale,
        "peak_rmse": model.peak_rmse,
    }
    step_edge_path = out_dir / "step_edge.csv"
    pd.DataFrame([step_edge_row]).to_csv(step_edge_path, index=False)

    peaks_path = out_dir / "peaks.csv"
    model.peaks.to_csv(peaks_path, index=False)

    return {"step_edge": step_edge_path, "peaks": peaks_path}


def load_material_model(
    material: str, chemical: str, energy: np.ndarray | None = None
) -> MaterialOpticalModel:
    """Reconstruct a :class:`MaterialOpticalModel` from the CSVs written by
    :func:`save_material_model`, with no refitting."""
    if energy is None:
        energy = DEFAULT_ENERGY_GRID

    step_edge_row = read_oc(material, "bb", "step_edge").iloc[0]
    step_edge = StepEdgeParams(
        bkg=float(step_edge_row["bkg"]),
        slope=float(step_edge_row["slope"]),
        l3_energy=float(step_edge_row["l3_energy"]),
        l3_height=float(step_edge_row["l3_height"]),
        l3_width=float(step_edge_row["l3_width"]),
        l2_energy=float(step_edge_row["l2_energy"]),
        l2_height=float(step_edge_row["l2_height"]),
        l2_width=float(step_edge_row["l2_width"]),
        rmse=float(step_edge_row["rmse"]),
    )
    peak_scale = float(step_edge_row["peak_scale"])
    peak_rmse = float(step_edge_row["peak_rmse"])

    peaks = read_oc(material, "bb", "peaks")
    locations = peaks["location"].to_numpy()
    sigmas = sigma_from_width(peaks["width"].to_numpy())
    amplitudes = peaks["height"].to_numpy() * peak_scale

    beta, delta = _assemble(energy, step_edge, locations, sigmas, amplitudes)

    return MaterialOpticalModel(
        material=material,
        chemical=chemical,
        energy=energy,
        beta=beta,
        delta=delta,
        step_edge=step_edge,
        peaks=peaks,
        peak_scale=peak_scale,
        peak_rmse=peak_rmse,
    )
