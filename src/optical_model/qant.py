"""Quick as NEXAFS Tool (QANT) export adapters.

QANT is Eliot Gann's Igor Pro NEXAFS toolkit
(https://github.com/EliotGann/QANT). In this repository the historical
Igor/QANT exports live under ``@models/optical/<material>/bb/``:

- ``ionization_edge.json`` / equivalent step parameters — original step edge
- ``buildingblock.csv`` — original peak table (Igor 1/e-half widths)
- ``step_edge.csv`` ``peak_scale`` column — global amplitude / density scale

QANT itself does not expose a separate Python density knob; the archived
``peak_scale`` is that missing global scale and maps onto
:class:`~optical_model.optics.OpticalModel` ``density_scale``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from utils.helpers.io import read_oc, resolve_special_path

from .edge import StepEdge
from .optics import OpticalModel
from .parameter import Parameter
from .refine import identify_peaks, load_bb_starting_point


@dataclass(frozen=True)
class QantExport:
    """Original QANT building-block pieces for one material.

    Parameters
    ----------
    material : str
        Artifact key under ``@models/optical/<material>/bb/``.
    edge_payload : dict
        Parsed ``ionization_edge.json`` (continuum + L3/L2), original scale.
    peak_table : pandas.DataFrame
        ``buildingblock.csv`` peak table, original heights (not density-scaled).
    density_scale : float
        Global amplitude scale from ``step_edge.csv`` ``peak_scale``.
    peak_rmse : float
        Archived peak-only RMSE from ``step_edge.csv`` when present.
    """

    material: str
    edge_payload: dict[str, Any]
    peak_table: pd.DataFrame
    density_scale: float
    peak_rmse: float = float("nan")


def load_qant_export(material: str) -> QantExport:
    """Load original QANT peaks, step edge, and global density scale.

    Does not remultiply peak heights or edge heights onto a new absolute scale.
    The archived ``peak_scale`` is returned as ``density_scale`` for
    :func:`optical_model_from_qant`.

    Parameters
    ----------
    material : str
        Artifact key under ``@models/optical/<material>/bb/``.

    Returns
    -------
    QantExport
        Original edge payload, peak table, and global density scale.
    """
    edge_payload, peak_table = load_bb_starting_point(material)
    step_path = resolve_special_path(f"@models/optical/{material}/bb/step_edge.csv")
    density_scale = 1.0
    peak_rmse = float("nan")
    if step_path.is_file():
        step_row = read_oc(material, "bb", "step_edge").iloc[0]
        if "peak_scale" in step_row.index:
            density_scale = float(step_row["peak_scale"])
        if "peak_rmse" in step_row.index:
            peak_rmse = float(step_row["peak_rmse"])
    return QantExport(
        material=material,
        edge_payload=edge_payload,
        peak_table=peak_table,
        density_scale=density_scale,
        peak_rmse=peak_rmse,
    )


def fit_density_scale(
    energy: np.ndarray,
    beta: np.ndarray,
    step_edge: StepEdge,
    peaks_beta: np.ndarray,
    *,
    energy_window: tuple[float, float] | None = None,
) -> float:
    """Fit a non-negative global density scale for ``step + peaks`` vs ``beta``.

    Parameters
    ----------
    energy, beta : numpy.ndarray
        Target absorption grid (for example bare-atom normalized NEXAFS).
    step_edge : StepEdge
        Original QANT ionization continuum (unit density scale).
    peaks_beta : numpy.ndarray
        Peak-only beta on ``energy`` at unit density scale.
    energy_window : tuple of float or None, optional
        Optional ``(lo, hi)`` fit window; ``None`` uses the full grid.

    Returns
    -------
    float
        Optimal ``density_scale`` minimizing squared residual in the window.
    """
    e = np.asarray(energy, dtype=float)
    y = np.asarray(beta, dtype=float)
    base = step_edge.beta(e) + np.asarray(peaks_beta, dtype=float)
    if energy_window is not None:
        lo, hi = energy_window
        mask = (e >= lo) & (e <= hi)
    else:
        mask = np.ones(e.shape, dtype=bool)
    b = base[mask]
    t = y[mask]
    denom = float(np.dot(b, b))
    if denom <= 0.0:
        return 1.0
    return float(max(np.dot(b, t) / denom, 0.0))


def optical_model_from_qant(
    material: str,
    chemical: str,
    *,
    energy: np.ndarray | None = None,
    beta: np.ndarray | None = None,
    energy_window: tuple[float, float] | None = (930.0, 970.0),
    refit_density_scale: bool = False,
) -> OpticalModel:
    """Build an :class:`OpticalModel` from original QANT peaks, edge, and scale.

    Parameters
    ----------
    material : str
        Artifact key under ``@models/optical/<material>/bb/``.
    chemical : str
        Stoichiometry string for the optical model.
    energy, beta : numpy.ndarray or None, optional
        When ``refit_density_scale`` is ``True``, fit ``density_scale`` to this
        target grid (typically bare-atom normalized experimental beta).
    energy_window : tuple of float or None, optional
        Window used when refitting the density scale.
    refit_density_scale : bool, optional
        If ``True``, replace the archived ``peak_scale`` with a least-squares
        global scale against ``energy`` / ``beta``. If ``False``, use the
        archived QANT ``peak_scale`` as ``density_scale``.

    Returns
    -------
    OpticalModel
        Exact-mode model with original QANT oscillators and global density scale.
    """
    export = load_qant_export(material)
    step_edge = StepEdge.from_ionization_json(export.edge_payload)
    peaks = identify_peaks(export.peak_table)
    scale = float(export.density_scale)
    if refit_density_scale:
        if energy is None or beta is None:
            raise ValueError("refit_density_scale requires energy and beta")
        scale = fit_density_scale(
            energy,
            beta,
            step_edge,
            peaks.beta(energy),
            energy_window=energy_window,
        )
    return OpticalModel(
        chemical=chemical,
        step_edge=step_edge,
        peaks=peaks,
        material=material,
        density_scale=Parameter(
            scale,
            name="optics.density_scale",
            bounds=(0.0, 100.0),
            vary=False,
        ),
    )
