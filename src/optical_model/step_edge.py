"""Analytic ionization step-edge model (legacy flat-parameter path).

.. deprecated::
    Prefer :class:`optical_model.edge.StepEdge` with ``Parameter``-wrapped
    continuum / ionization steps. This module remains for
    :mod:`optical_model.building_block` and older scripts; new code should not
    extend ``StepEdgeParams``.

Erf-broadened absorption step (beta) with its Kramers-Kronig-consistent
dispersive (delta) counterpart, built from a closed-form Dawson-function
derivative integrated once on a fixed fine grid. Two edges (L3, L2) plus a
linear continuum, matching the convention used throughout this repo's
building-block notebooks.

Fit directly against the raw experimental background beta (``exp/bkg.csv``)
with no bare-atom or ``oc.csv`` normalization -- the absolute scale of that
raw measurement is left as-is. Any overall calibration uncertainty (sample
density, detector normalization, etc.) is a downstream concern for whatever
consumes this model, not something resolved here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.special import dawsn, erf

from utils.helpers.io import read_oc

# Fine, wide grid used only to integrate the step-edge dispersive derivative once.
_E_FINE = np.linspace(800.0, 1100.0, 60_000)

# Igor-derived Cu L-edge starting point (same convention as building-block.ipynb),
# in raw (unscaled) beta units -- fit_step_edge rescales this to the data itself.
_L3_E0_DEFAULT = 940.3
_L2_E0_DEFAULT = 957.72
_BKG_DEFAULT = 0.0011173
_SLOPE_DEFAULT = -1.0704e-06
_L3_HEIGHT_DEFAULT = 0.00023732
_L3_WIDTH_DEFAULT = 1.6442
_L2_HEIGHT_DEFAULT = 0.00039355
_L2_WIDTH_DEFAULT = 1.7943


@dataclass(frozen=True)
class StepEdgeParams:
    """Two erf-broadened ionization steps plus a linear continuum."""

    bkg: float
    slope: float
    l3_energy: float
    l3_height: float
    l3_width: float
    l2_energy: float
    l2_height: float
    l2_width: float
    rmse: float = float("nan")

    def to_vector(self) -> np.ndarray:
        return np.array(
            [
                self.bkg,
                self.slope,
                self.l3_energy,
                self.l3_height,
                self.l3_width,
                self.l2_energy,
                self.l2_height,
                self.l2_width,
            ]
        )

    @classmethod
    def from_vector(cls, vec: np.ndarray, rmse: float = float("nan")) -> StepEdgeParams:
        values = [float(v) for v in vec]
        return cls(*values, rmse=rmse)


def step_beta(energy: np.ndarray, e0: float, height: float, width: float) -> np.ndarray:
    """Erf-broadened ionization step: 0.5 * height * (1 + erf((E - E0) / width))."""
    e = np.asarray(energy, dtype=float)
    w = max(float(width), np.finfo(float).tiny)
    return 0.5 * height * (1.0 + erf((e - e0) / w))


def step_beta_total(energy: np.ndarray, params: StepEdgeParams) -> np.ndarray:
    e = np.asarray(energy, dtype=float)
    beta = params.bkg + params.slope * e
    beta = beta + step_beta(e, params.l3_energy, params.l3_height, params.l3_width)
    beta = beta + step_beta(e, params.l2_energy, params.l2_height, params.l2_width)
    return beta


def _step_dprime(energy: np.ndarray, e0: float, height: float, width: float) -> np.ndarray:
    """d(delta)/dE for one erf step -- closed form via the Dawson function."""
    w = max(float(width), np.finfo(float).tiny)
    return (2.0 * height / (w * np.pi)) * dawsn((energy - e0) / w)


def step_delta_total(
    energy: np.ndarray, params: StepEdgeParams, e_ref: float = 900.5
) -> np.ndarray:
    """KK-consistent dispersive counterpart to :func:`step_beta_total`, referenced
    to zero at ``e_ref``. This is a *local* perturbation only (the step edges are
    ~zero well below both thresholds); callers anchor it to whatever smooth
    background delta they use elsewhere (see ``building_block.py``)."""
    dprime = _step_dprime(_E_FINE, params.l3_energy, params.l3_height, params.l3_width)
    dprime = dprime + _step_dprime(_E_FINE, params.l2_energy, params.l2_height, params.l2_width)
    delta_fine = np.concatenate(
        [[0.0], np.cumsum(0.5 * (dprime[1:] + dprime[:-1]) * np.diff(_E_FINE))]
    )
    delta = np.interp(energy, _E_FINE, delta_fine)
    delta_ref = float(np.interp(e_ref, _E_FINE, delta_fine))
    return delta - delta_ref


def fit_step_edge(material: str, *, window: tuple[float, float] | None = None) -> StepEdgeParams:
    """Fit a 2-edge (L3, L2) erf step model directly to the raw experimental
    background beta -- no bare-atom or oc.csv normalization.

    Defaults to the *entire* available bkg.csv range rather than a narrow
    near-edge window: the continuum (bkg, slope) term is extrapolated well
    outside whatever window it was calibrated on (895-1035 eV is used
    downstream), so it needs pre-edge and post-edge data in the fit itself
    rather than being blindly extrapolated from a narrow window.
    """
    df_bkg = read_oc(material, "exp", "bkg")
    energy = df_bkg["energy"].to_numpy()
    if window is None:
        window = (float(energy.min()), float(energy.max()))
    mask = (energy >= window[0]) & (energy <= window[1])
    e_fit, y_fit = energy[mask], df_bkg["beta"].to_numpy()[mask]

    # Rough magnitude match to the raw data so the Igor-derived starting point
    # (tuned for a different, affine-normalized beta scale) lands in the right
    # ballpark; least_squares finds the true absolute scale from there.
    median_y = float(np.median(y_fit))
    rough_scale = median_y / _BKG_DEFAULT if median_y > 0 else 1.0
    p0 = np.array(
        [
            rough_scale * _BKG_DEFAULT,
            rough_scale * _SLOPE_DEFAULT,
            _L3_E0_DEFAULT,
            rough_scale * _L3_HEIGHT_DEFAULT,
            _L3_WIDTH_DEFAULT,
            _L2_E0_DEFAULT,
            rough_scale * _L2_HEIGHT_DEFAULT,
            _L2_WIDTH_DEFAULT,
        ]
    )

    lo = np.full_like(p0, -np.inf)
    hi = np.full_like(p0, np.inf)
    span = max(float(np.std(y_fit)), float(np.ptp(y_fit)))
    lo[0], hi[0] = p0[0] - 5 * span - 1e-9, p0[0] + 5 * span + 1e-9
    lo[1], hi[1] = p0[1] - 50 * span, p0[1] + 50 * span
    for k in range(2):
        i = 2 + 3 * k
        lo[i], hi[i] = p0[i] - 3.0, p0[i] + 3.0
        lo[i + 1], hi[i + 1] = 0.0, 10.0 * abs(p0[i + 1]) + 1e-12
        lo[i + 2], hi[i + 2] = 0.1, 10.0

    def _residual(vec: np.ndarray) -> np.ndarray:
        return step_beta_total(e_fit, StepEdgeParams.from_vector(vec)) - y_fit

    result = least_squares(_residual, p0, bounds=(lo, hi), max_nfev=20_000)
    rmse = float(np.sqrt(np.mean(result.fun**2)))
    return StepEdgeParams.from_vector(result.x, rmse=rmse)
