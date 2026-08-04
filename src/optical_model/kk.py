"""Kramers-Kronig helpers for assembled beta models."""

from __future__ import annotations

import numpy as np
from kkcalc2 import stoichiometry
from kkcalc2.models import asf_im, asp_db_im, asp_db_im_extended


def kk_transform_beta(
    energy: np.ndarray,
    beta: np.ndarray,
    chemical: str,
    *,
    density: float = 1.0,
    tolerance: float = 0.01,
    max_iter: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Numerically KK-transform an assembled beta model with kkcalc2.

    Parameters
    ----------
    energy : numpy.ndarray
        Photon energies in eV.
    beta : numpy.ndarray
        Absorption beta aligned with ``energy``.
    chemical : str
        Stoichiometry string for kkcalc2 (for example ``\"Cu2O\"``).
    density : float, optional
        Mass density in g/cm^3.
    tolerance : float, optional
        kkcalc2 convergence tolerance.
    max_iter : int, optional
        Maximum kkcalc2 iterations.

    Returns
    -------
    energies : numpy.ndarray
        KK output energy grid (may differ from ``energy``).
    deltas : numpy.ndarray
        Derived delta on that grid.
    """
    stoich = stoichiometry(chemical)
    asp_db = asp_db_im(stoich)
    asf = asf_im.from_betas(
        energies=np.asarray(energy, dtype=float),
        absorption=np.asarray(beta, dtype=float),
        stoichiometry=stoich,
        density=density,
    )
    extended = asp_db_im_extended(data_asf=asf, database=asp_db)
    kk = extended.kk_transform(
        relativistic_correction=0.0,
        tolerance=tolerance,
        max_iter=max_iter,
    )
    return np.asarray(kk.energies, dtype=float), np.asarray(kk.deltas, dtype=float)


def delta_on_grid(
    energy: np.ndarray,
    beta: np.ndarray,
    chemical: str,
    *,
    density: float = 1.0,
) -> np.ndarray:
    """Return KK-derived delta interpolated onto ``energy``."""
    kk_e, kk_delta = kk_transform_beta(energy, beta, chemical, density=density)
    return np.interp(np.asarray(energy, dtype=float), kk_e, kk_delta)
