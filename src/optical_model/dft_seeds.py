"""DFT principal-transition seeds and ionization-potential step bridges.

Loads principal-transition cluster tables and site ionization potentials
so a K-edge continuum can be locked to DFT ionization statistics while
oscillators are seeded from principal transitions. Experimental refine
then proceeds in stages (heights, widths, energies, full) with the
ionization step held fixed.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from .edge import StepEdge
from .peak_set import SQRT2, Peak, PeakSet
from .refine import RefineConstraints, joint_polish, refit_peak_heights_linear

_REQUIRED_DFT_COLUMNS = (
    "cluster_id",
    "energy_ev",
    "amplitude",
    "sigma_ev",
)
_IP_COLUMN = "ionization_potential_ev"
_MIN_IONIZATION_SITES = 2


def load_ionization_step_params(
    path: str | Path,
    *,
    column: str = _IP_COLUMN,
) -> tuple[float, float]:
    """Return erf center and width from site ionization potentials.

    Center is the mean of ``column``; width is the population standard
    deviation (``ddof=0``). Use these as the fixed K-edge erf bridge on a
    bare-atom piecewise continuum.

    Parameters
    ----------
    path : str or pathlib.Path
        CSV with an ionization-potential column (eV).
    column : str, optional
        Column name for site ionization potentials.

    Returns
    -------
    center_ev : float
        Mean ionization potential in eV.
    width_ev : float
        Population standard deviation in eV (strictly positive).

    Raises
    ------
    ValueError
        If ``column`` is missing, values are non-finite, fewer than two
        sites are present, or the population std is not positive.
    """
    frame = pd.read_csv(path)
    if column not in frame.columns:
        raise ValueError(f"missing ionization column {column!r} in {path}")
    values = frame[column].to_numpy(dtype=float)
    if values.size < _MIN_IONIZATION_SITES:
        raise ValueError("need at least two ionization potentials")
    if not np.all(np.isfinite(values)):
        raise ValueError("ionization potentials must be finite")
    center = float(np.mean(values))
    width = float(np.std(values, ddof=0))
    if not np.isfinite(center) or not np.isfinite(width) or width <= 0.0:
        raise ValueError("ionization spread must be a positive finite std")
    return center, width


def peaks_from_dft_clusters(path: str | Path) -> PeakSet:
    """Build a :class:`PeakSet` from a DFT principal-transition cluster CSV.

    Each row becomes one oscillator. Gaussian ``sigma_ev`` is converted to
    Igor 1/e-half width via ``sigma_ev * sqrt(2)``. Relative DFT amplitudes
    seed peak heights; a later heights-only refine overwrites the absolute
    scale. Optional ``theta_deg`` sets polarization angle when present.

    Parameters
    ----------
    path : str or pathlib.Path
        CSV with ``cluster_id``, ``energy_ev``, ``amplitude``, and
        ``sigma_ev`` columns.

    Returns
    -------
    PeakSet
        Oscillators sorted by ascending energy, labeled ``dft{cluster_id}``.

    Raises
    ------
    ValueError
        If required columns are missing, rows are empty, or energies /
        widths / amplitudes are non-finite or non-positive where required.
    """
    frame = pd.read_csv(path)
    missing = [c for c in _REQUIRED_DFT_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"dft_clusters missing columns: {missing}")
    if len(frame) == 0:
        raise ValueError("dft_clusters has no rows")
    has_theta = "theta_deg" in frame.columns
    peaks: list[Peak] = []
    for row in frame.itertuples(index=False):
        energy = float(row.energy_ev)
        sigma = float(row.sigma_ev)
        amplitude = float(row.amplitude)
        cluster_id = row.cluster_id
        if (
            not np.isfinite(energy)
            or not np.isfinite(sigma)
            or not np.isfinite(amplitude)
        ):
            raise ValueError("dft cluster energy, sigma, and amplitude must be finite")
        if sigma <= 0.0:
            raise ValueError("dft cluster sigma_ev must be positive")
        if amplitude < 0.0:
            raise ValueError("dft cluster amplitude must be non-negative")
        theta = float(row.theta_deg) if has_theta else 0.0
        if has_theta and not np.isfinite(theta):
            raise ValueError("dft cluster theta_deg must be finite")
        peaks.append(
            Peak.from_values(
                energy,
                float(sigma * SQRT2),
                amplitude,
                label=f"dft{int(cluster_id)}",
                theta=theta,
            )
        )
    return PeakSet(peaks).sort_by_energy()


def step_edge_from_ionization(
    energy: np.ndarray,
    bare_atom: np.ndarray,
    center_ev: float,
    width_ev: float,
    *,
    degree: int = 3,
    template: StepEdge | None = None,
) -> StepEdge:
    """Build a bare-atom piecewise continuum with a fixed DFT ionization bridge.

    Polynomials track Henke bare-atom beta away from the jump via
    :meth:`StepEdge.from_bare_atom`. The erf center and width are then
    replaced with ``center_ev`` and ``width_ev`` (typically from
    :func:`load_ionization_step_params`) and should stay frozen during
    heights-only peak refine.

    Parameters
    ----------
    energy : numpy.ndarray
        Photon energy grid in eV.
    bare_atom : numpy.ndarray
        Bare-atom beta on ``energy``.
    center_ev : float
        Erf bridge center in eV (mean site ionization potential).
    width_ev : float
        Erf bridge width in eV (ionization-potential population std).
    degree : int, optional
        Polynomial degree passed to :meth:`StepEdge.from_bare_atom`.
    template : StepEdge or None, optional
        Optional step template for :meth:`StepEdge.from_bare_atom`.

    Returns
    -------
    StepEdge
        Continuum with BA-locked pieces and DFT-IP erf bridge.

    Raises
    ------
    ValueError
        If ``center_ev`` / ``width_ev`` are non-finite or ``width_ev`` is
        not positive, or if :meth:`StepEdge.from_bare_atom` rejects the
        grids.
    """
    center = float(center_ev)
    width = float(width_ev)
    if not np.isfinite(center) or not np.isfinite(width) or width <= 0.0:
        raise ValueError("center_ev and width_ev must be finite with width_ev > 0")
    edge = StepEdge.from_bare_atom(
        energy,
        bare_atom,
        degree=degree,
        template=template,
    )
    return edge.replace_bridge(np.array([center]), np.array([width]))


@dataclass(frozen=True)
class StagedRefineResult:
    """Outputs of a staged DFT-seed peak refinement.

    Parameters
    ----------
    step_edge : StepEdge
        Continuum held fixed across all stages.
    peaks : PeakSet
        Final oscillators after the full pass (same labels / order as seeds).
    rmse : dict of str to float
        Stage name to data RMSE after that stage.
    peaks_by_stage : dict of str to PeakSet
        Peak sets after each completed stage.
    """

    step_edge: StepEdge
    peaks: PeakSet
    rmse: dict[str, float]
    peaks_by_stage: dict[str, PeakSet]


def _peaks_with_heights(peaks: PeakSet, heights: np.ndarray) -> PeakSet:
    return PeakSet(
        [
            Peak.from_values(
                float(peak.energy.value),
                float(peak.width.value),
                float(height),
                label=peak.label,
                theta=float(peak.theta.value),
            )
            for peak, height in zip(peaks, heights, strict=True)
        ]
    )


def _rmse(
    energy: np.ndarray,
    beta: np.ndarray,
    step_edge: StepEdge,
    peaks: PeakSet,
    fit_mask: np.ndarray | None,
) -> float:
    e = np.asarray(energy, dtype=float)
    y = np.asarray(beta, dtype=float)
    model = step_edge.beta(e) + peaks.beta(e)
    if fit_mask is None:
        resid = model - y
    else:
        mask = np.asarray(fit_mask, dtype=bool)
        resid = model[mask] - y[mask]
    return float(np.sqrt(np.mean(resid**2)))


def _location_windows(
    peaks: PeakSet,
    *,
    post_edge_ev: float,
    pre_window_ev: float,
    post_window_ev: float,
) -> np.ndarray:
    """Return per-peak location windows; larger above ``post_edge_ev``."""
    return np.array(
        [
            float(post_window_ev)
            if float(peak.energy.value) >= float(post_edge_ev)
            else float(pre_window_ev)
            for peak in peaks
        ],
        dtype=float,
    )


def global_scale_dft_seeds(
    energy: np.ndarray,
    beta: np.ndarray,
    step_beta: np.ndarray,
    peaks: PeakSet,
    *,
    fit_mask: np.ndarray | None = None,
) -> float:
    """Fit one non-negative scale for the full DFT-seed peak stack.

    Solves ``beta ≈ step_beta + scale * sum_k peak_k(E)`` with the seed
    amplitudes already inside each ``peak_k``. The continuum
    (``step_beta``) is the Stohr erf / bare-atom piecewise model, held
    fixed. Returns ``scale >= 0``.

    Parameters
    ----------
    energy : numpy.ndarray
        Photon energy grid (eV).
    beta : numpy.ndarray
        Target experimental beta on ``energy``.
    step_beta : numpy.ndarray
        Fixed continuum beta on ``energy`` (not Henke itself).
    peaks : PeakSet
        DFT-seeded oscillators (seed amplitudes included in ``peak.beta``).
    fit_mask : numpy.ndarray or None, optional
        Restrict the scalar least-squares to masked points.

    Returns
    -------
    float
        Non-negative global scale multiplying every seed amplitude.
    """
    e = np.asarray(energy, dtype=float)
    y = np.asarray(beta, dtype=float) - np.asarray(step_beta, dtype=float)
    shape = np.zeros_like(e, dtype=float)
    for peak in peaks:
        shape = shape + np.asarray(peak.beta(e), dtype=float)
    if fit_mask is not None:
        mask = np.asarray(fit_mask, dtype=bool)
        if mask.shape != e.shape:
            raise ValueError("fit_mask must match energy shape")
        y = y[mask]
        shape = shape[mask]
    denom = float(np.dot(shape, shape))
    if denom <= 0.0:
        return 0.0
    return max(0.0, float(np.dot(shape, y) / denom))


def refine_peaks_staged(
    energy: np.ndarray,
    beta: np.ndarray,
    step_edge: StepEdge,
    peaks: PeakSet,
    constraints: RefineConstraints | None = None,
    *,
    fit_mask: np.ndarray | None = None,
    energy_window_ev: float = 0.35,
    energy_window_post_ev: float = 2.5,
    energy_window_final_ev: float = 0.5,
    energy_window_final_post_ev: float = 4.0,
    post_edge_ev: float | None = None,
    seed_height_floor: float = 0.25,
) -> StagedRefineResult:
    """Refine DFT-seeded peaks in stages with a fixed ionization step.

    Sequence (step always frozen; peak labels and ascending energy order
    preserved):

    1. ``heights`` — amplitudes at fixed E and w.
    2. ``widths`` — joint polish of widths and heights (locations fixed).
    3. ``energies`` — location polish with larger windows above the step,
       plus widths and heights, with order-preserving bounds.
    4. ``full`` — final joint pass with the final location windows.

    Height initialization combines unconstrained linear amplitudes with a
    **global DFT-seed scale** so relative oscillator strengths cannot be
    driven to numerical zero. Every later polish stage keeps a lower bound
    ``seed_height_floor * scale * A_seed``.

    Parameters
    ----------
    energy : numpy.ndarray
        Photon energy grid in eV.
    beta : numpy.ndarray
        Experimental beta on ``energy``.
    step_edge : StepEdge
        Fixed continuum from :func:`step_edge_from_ionization` (piecewise
        bare-atom slopes with Stohr erf ionization bridge — asymptotically
        Henke, not Henke itself).
    peaks : PeakSet
        DFT-seeded oscillators sorted by ascending energy.
    constraints : RefineConstraints or None, optional
        Width law, gap, and polish bounds. ``location_window_ev`` is set
        per stage via per-peak windows.
    fit_mask : numpy.ndarray or None, optional
        Boolean residual mask over ``energy``.
    energy_window_ev : float, optional
        Symmetric location window (eV) for pre-/near-edge peaks in the
        energies stage.
    energy_window_post_ev : float, optional
        Symmetric location window (eV) for peaks at or above
        ``post_edge_ev`` in the energies stage.
    energy_window_final_ev : float, optional
        Pre-/near-edge location window (eV) for the final full pass.
    energy_window_final_post_ev : float, optional
        Post-edge location window (eV) for the final full pass.
    post_edge_ev : float or None, optional
        Energy (eV) at which the larger post-edge windows begin. Default
        is the first ionization-step energy on ``step_edge``.
    seed_height_floor : float, optional
        Fraction of ``global_scale * A_seed`` used as a hard lower bound
        on every peak height through all stages. ``0`` disables the floor.

    Returns
    -------
    StagedRefineResult
        Fixed step, final peaks, and per-stage RMSE / peak snapshots.

    Raises
    ------
    ValueError
        If ``peaks`` is empty or not sorted by ascending energy, or if
        ``seed_height_floor`` is outside ``[0, 1]``.
    """
    if len(peaks) == 0:
        raise ValueError("refine_peaks_staged requires at least one peak")
    if not 0.0 <= float(seed_height_floor) <= 1.0:
        raise ValueError("seed_height_floor must lie in [0, 1]")
    seeds = peaks.sort_by_energy()
    locs = np.array([float(p.energy.value) for p in seeds])
    if np.any(np.diff(locs) < 0.0):
        raise ValueError("peaks must be sorted by ascending energy")
    cons = constraints or RefineConstraints.for_edge("C", "K")
    first_step = next(iter(step_edge.steps.values()))
    post_cut = (
        float(first_step.energy.value) if post_edge_ev is None else float(post_edge_ev)
    )
    rmse: dict[str, float] = {}
    peaks_by_stage: dict[str, PeakSet] = {}

    step_beta = np.asarray(step_edge.beta(energy), dtype=float)
    seed_amps = np.array([float(p.amplitude.value) for p in seeds], dtype=float)
    scale = global_scale_dft_seeds(energy, beta, step_beta, seeds, fit_mask=fit_mask)
    scaled_seeds = scale * seed_amps
    height_lower = float(seed_height_floor) * scaled_seeds

    heights = refit_peak_heights_linear(
        energy,
        beta,
        step_beta,
        seeds,
        fit_mask=fit_mask,
    )
    heights = np.maximum(heights, scaled_seeds)
    current = _peaks_with_heights(seeds, heights)
    _, current, _ = joint_polish(
        energy,
        beta,
        step_edge,
        current,
        replace(cons, location_window_ev=0.0),
        fit_mask=fit_mask,
        freeze_step=True,
        heights_only=True,
        height_lower=height_lower,
    )
    rmse["heights"] = _rmse(energy, beta, step_edge, current, fit_mask)
    peaks_by_stage["heights"] = current

    _, current, _ = joint_polish(
        energy,
        beta,
        step_edge,
        current,
        replace(cons, location_window_ev=0.0),
        fit_mask=fit_mask,
        freeze_step=True,
        heights_only=False,
        preserve_peak_order=False,
        height_lower=height_lower,
    )
    rmse["widths"] = _rmse(energy, beta, step_edge, current, fit_mask)
    peaks_by_stage["widths"] = current

    energy_windows = _location_windows(
        current,
        post_edge_ev=post_cut,
        pre_window_ev=energy_window_ev,
        post_window_ev=energy_window_post_ev,
    )
    _, current, _ = joint_polish(
        energy,
        beta,
        step_edge,
        current,
        replace(cons, location_window_ev=0.0),
        fit_mask=fit_mask,
        freeze_step=True,
        heights_only=False,
        preserve_peak_order=True,
        location_windows_ev=energy_windows,
        height_lower=height_lower,
    )
    rmse["energies"] = _rmse(energy, beta, step_edge, current, fit_mask)
    peaks_by_stage["energies"] = current

    final_windows = _location_windows(
        current,
        post_edge_ev=post_cut,
        pre_window_ev=energy_window_final_ev,
        post_window_ev=energy_window_final_post_ev,
    )
    _, current, _ = joint_polish(
        energy,
        beta,
        step_edge,
        current,
        replace(cons, location_window_ev=0.0),
        fit_mask=fit_mask,
        freeze_step=True,
        heights_only=False,
        preserve_peak_order=True,
        location_windows_ev=final_windows,
        height_lower=height_lower,
    )
    rmse["full"] = _rmse(energy, beta, step_edge, current, fit_mask)
    peaks_by_stage["full"] = current

    return StagedRefineResult(
        step_edge=step_edge,
        peaks=current,
        rmse=rmse,
        peaks_by_stage=peaks_by_stage,
    )
