"""
Optical constants utilities: index of refraction, SLD conversion, and interpolation.
"""

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

from .constants import ev_to_wavelength_nm


def make_n(delta: float, beta: float) -> complex:
    """Build complex index of refraction: n = 1 - delta - i*beta."""
    return complex(1.0 - delta, -beta)


def n_to_sld(n: complex, energy_ev: float) -> complex | np.ndarray:
    """
    Convert complex index of refraction to X-ray scattering length density.

    SLD [nm⁻²] = (2π / λ²) * (1 - n)
    where λ [nm] = hc / energy_ev
    """
    wavelength_nm = ev_to_wavelength_nm(energy_ev)
    return (2.0 * np.pi / wavelength_nm**2) * (1.0 - n)


def load_optical_constants(path: str) -> pd.DataFrame:
    """
    Load an optical constants CSV file.

    Automatically detects the header row by scanning for the first row whose
    leading field is numeric — the row immediately before it is used as the
    column header. This makes the loader agnostic to the number of metadata
    rows above the data.

    Returns a DataFrame whose columns match the header row in the file
    (typically: energy [eV], delta, beta).
    """
    with open(path) as fh:
        lines = fh.readlines()

    header_idx = None
    for i, line in enumerate(lines):
        first_field = line.strip().split(",")[0].strip()
        try:
            float(first_field)
            header_idx = i - 1
            break
        except ValueError:
            continue

    if header_idx is None:
        raise ValueError(f"No numeric data rows found in {path!r}")
    if header_idx < 0:
        raise ValueError(f"No header row found before first data row in {path!r}")

    return pd.read_csv(path, skiprows=header_idx, header=0, usecols=[0, 1, 2])


def interpolate_optical_constants(
    df: pd.DataFrame,
    energies: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Interpolate delta and beta from an optical constants DataFrame.

    Parameters
    ----------
    df : DataFrame with columns 'energy' [eV], 'delta', 'beta'
    energies : target energy array [eV]

    Returns
    -------
    delta, beta : interpolated arrays at requested energies
    """
    e = df["energy"].values
    f_delta = interp1d(e, df["delta"].values, kind="linear", bounds_error=True)
    f_beta = interp1d(e, df["beta"].values, kind="linear", bounds_error=True)
    return f_delta(energies), f_beta(energies)
