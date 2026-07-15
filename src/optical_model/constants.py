"""
Photon energy-wavelength conversions for X-ray optical constants.

Derives composite constants from ``scipy.constants`` (CODATA) so callers
avoid hand-rolled numeric factors.
"""

from __future__ import annotations

import numpy as np
from scipy.constants import c, eV, h

HC_EV_NM = h * c / eV * 1e9


def ev_to_wavelength_nm(energy_ev: float | np.ndarray) -> float | np.ndarray:
    """
    Convert photon energy to wavelength.

    Parameters
    ----------
    energy_ev : float or ndarray
        Photon energy in electron volts.

    Returns
    -------
    float or ndarray
        Wavelength in nanometers at the same shape as ``energy_ev``.
    """
    scalar = np.isscalar(energy_ev)
    wavelength_nm = HC_EV_NM / np.asarray(energy_ev, dtype=float)
    return float(wavelength_nm) if scalar else wavelength_nm
