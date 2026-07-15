"""Resonant peak model: Gaussian beta with its Dawson-function delta counterpart,
built from the tabulated building-block peak locations/widths/heights.

Amplitude/width convention (``igor_1e_half`` width rule, direct-height amplitude)
was determined once by an RMSE search across {sigma, fwhm, igor_1e_half} x
{peak, area} conventions -- both cu and cu2o consistently preferred the same
one, so it is hardcoded here rather than re-searched on every run.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import dawsn

from utils.helpers.io import read_oc

from .step_edge import StepEdgeParams, step_beta_total

SQRT2 = np.sqrt(2.0)

MIN_PLAUSIBLE_WIDTH_EV = 0.3  # below this, a table width is a data-entry artifact, not fit
# (the smallest legitimate tabulated width across both materials is ~0.49 eV;
# the one known artifact is ~1.8e-4 eV, so 0.3 catches only genuine outliers)


def sigma_from_width(width: np.ndarray) -> np.ndarray:
    """igor_1e_half convention: sigma = width / sqrt(2)."""
    return np.asarray(width, dtype=float) / SQRT2


def load_raw_peak_table(material: str) -> pd.DataFrame:
    """Peak table sorted by location ascending -- the fit order used for the
    no-crossing constraint in the SAXS co-refinement fit depends on this."""
    df = read_oc(material, "bb", "buildingblock").sort_values("location").reset_index(drop=True)
    return df[["location", "width", "height"]].reset_index(drop=True)


def refit_degenerate_peaks(
    material: str,
    peaks: pd.DataFrame,
    step_edge: StepEdgeParams,
    *,
    min_width_ev: float = MIN_PLAUSIBLE_WIDTH_EV,
    window_half_width_ev: float = 3.0,
) -> pd.DataFrame:
    """Re-fit width and height (holding location, every other peak, and the
    step-edge background fixed) for any peak whose tabulated width is
    implausibly small.

    One cu2o row (location ~935.4 eV) has width ~1.8e-4 eV and height ~0.49 --
    a near-zero-width, oversized-height data-entry artifact from the original
    Igor multi-peak fit (every other peak across both materials has width
    >= 0.6 eV). The raw beta.csv shows a single smooth hump around 934.6-934.7
    eV in that region rather than two nearly-coincident features, so this row
    is refit against the local residual (raw beta minus the step-edge
    background minus every other peak) rather than clipped to arbitrary bounds.
    """
    peaks = peaks.copy()
    locations = peaks["location"].to_numpy()
    widths = peaks["width"].to_numpy().copy()
    heights = peaks["height"].to_numpy().copy()
    degenerate = np.flatnonzero(widths < min_width_ev)
    if degenerate.size == 0:
        return peaks

    df_beta = read_oc(material, "exp", "beta")
    energy = df_beta["energy"].to_numpy()
    beta_exp = df_beta["beta"].to_numpy()
    beta_step = step_beta_total(energy, step_edge)

    for idx in degenerate:
        other = np.delete(np.arange(len(peaks)), idx)
        other_contrib = peak_beta_grid(
            energy, locations[other], sigma_from_width(widths[other]), heights[other]
        )
        residual = beta_exp - beta_step - other_contrib

        loc = float(locations[idx])
        win = (energy >= loc - window_half_width_ev) & (energy <= loc + window_half_width_ev)

        def _resid(x: np.ndarray, loc=loc, win=win, residual=residual) -> np.ndarray:
            width, height = x
            sigma = sigma_from_width(np.array([width]))
            model = peak_beta_grid(energy[win], np.array([loc]), sigma, np.array([height]))
            return model - residual[win]

        x0 = np.array([1.0, max(float(residual[win].max()), 1e-8)])
        result = least_squares(_resid, x0, bounds=([0.05, 0.0], [10.0, np.inf]))
        widths[idx], heights[idx] = result.x

    peaks["width"] = widths
    peaks["height"] = heights
    return peaks


def peak_beta_grid(
    energy: np.ndarray, locations: np.ndarray, sigmas: np.ndarray, amplitudes: np.ndarray
) -> np.ndarray:
    d = np.asarray(energy, dtype=float)[:, None] - np.asarray(locations, dtype=float)[None, :]
    return np.exp(-0.5 * (d / sigmas[None, :]) ** 2) @ amplitudes


def peak_delta_grid(
    energy: np.ndarray, locations: np.ndarray, sigmas: np.ndarray, amplitudes: np.ndarray
) -> np.ndarray:
    d = np.asarray(energy, dtype=float)[:, None] - np.asarray(locations, dtype=float)[None, :]
    return ((2.0 / np.sqrt(np.pi)) * dawsn(d / (SQRT2 * sigmas[None, :]))) @ amplitudes


def fit_peak_scale(
    energy: np.ndarray,
    beta_residual: np.ndarray,
    locations: np.ndarray,
    sigmas: np.ndarray,
    heights: np.ndarray,
) -> tuple[float, float]:
    """Fit one global amplitude scale so ``heights * scale`` best reproduces
    ``beta_residual`` (raw experimental beta minus the fitted step-edge
    background, i.e. the peaks-only signal) over a window spanning the
    tabulated peaks. Kept on the same raw measurement scale as the step edge --
    no bare-atom or oc.csv normalization here either."""
    lo = float((locations - 4.0 * sigmas * SQRT2).min())
    hi = float((locations + 4.0 * sigmas * SQRT2).max())
    win = (energy >= lo) & (energy <= hi)

    def _residual(scale_vec: np.ndarray) -> np.ndarray:
        amps = heights * scale_vec[0]
        model = peak_beta_grid(energy[win], locations, sigmas, amps)
        return model - beta_residual[win]

    result = least_squares(_residual, x0=np.array([1.0]), bounds=([0.0], [np.inf]))
    rmse = float(np.sqrt(np.mean(result.fun**2)))
    return float(result.x[0]), rmse
