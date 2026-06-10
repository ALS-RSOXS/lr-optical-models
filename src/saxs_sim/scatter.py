"""
Top-level scattering calculators for spheres, core-shell particles, and energy scans.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from .form_factors import core_shell_form_factor, sphere_form_factor
from .optics import interpolate_optical_constants, make_n, n_to_sld
from .polydisperse import DistributionLike, polydisperse_intensity, polydisperse_intensity_2d

VACUUM_N: complex = complex(1.0, 0.0)


def scatter_sphere(
    q: np.ndarray,
    R: float,
    n_sphere: complex,
    energy_eV: float,
    n_matrix: complex = VACUUM_N,
    sigma_r: float = 0.0,
    distribution: DistributionLike = "lognormal",
    n_poly_points: int = 150,
) -> np.ndarray:
    """
    SAXS intensity for a (optionally polydisperse) uniform sphere.

    Parameters
    ----------
    q : q values [nm⁻¹]
    R : mean sphere radius [nm]
    n_sphere : complex index of refraction of sphere
    energy_eV : photon energy [eV]
    n_matrix : complex index of refraction of matrix (default: vacuum)
    sigma_r : relative polydispersity σ/R (0.0 = monodisperse)
    distribution : "lognormal" (default), "schulz", "gaussian", or frozen scipy dist
    n_poly_points : quadrature points for polydispersity integral

    Returns
    -------
    I(q) array of shape (len(q),).
    """
    rho_sphere = n_to_sld(n_sphere, energy_eV)
    rho_matrix = n_to_sld(n_matrix, energy_eV)
    delta_rho = rho_sphere - rho_matrix

    def _ff(q: np.ndarray, R: float) -> np.ndarray:
        return sphere_form_factor(q, R, delta_rho)

    return polydisperse_intensity(q, R, sigma_r, _ff, distribution, n_poly_points)


def scatter_core_shell(
    q: np.ndarray,
    R_core: float,
    R_outer: float,
    n_core: complex,
    n_shell: complex,
    energy_eV: float,
    n_matrix: complex = VACUUM_N,
    sigma_r_core: float = 0.0,
    sigma_r_shell: float = 0.0,
    distribution: DistributionLike = "lognormal",
    n_poly_points: int = 150,
) -> np.ndarray:
    """
    SAXS intensity for a core-shell sphere with independent polydispersity on
    the core radius and shell thickness.

    The outer radius is always R_outer = R_core + t_shell, so the two parameters
    vary independently. The integration path is chosen automatically:

    - Both sigma = 0  →  monodisperse (no integral)
    - Only sigma_r_core > 0  →  1-D integral over core radius (shell thickness fixed)
    - Only sigma_r_shell > 0  →  1-D integral over shell thickness (core radius fixed)
    - Both sigma > 0  →  2-D integral (cost ∝ n_poly_points²)

    Parameters
    ----------
    q : q values [nm⁻¹]
    R_core : mean core radius [nm]
    R_outer : mean outer (shell) radius [nm]
    n_core : complex index of refraction of core
    n_shell : complex index of refraction of shell
    energy_eV : photon energy [eV]
    n_matrix : complex index of refraction of matrix (default: vacuum)
    sigma_r_core : relative polydispersity of core radius σ/R_core (0.0 = fixed)
    sigma_r_shell : relative polydispersity of shell thickness σ/t_shell (0.0 = fixed)
    distribution : distribution type for both parameters; "lognormal" (default),
                   "schulz", "gaussian", or a frozen scipy dist
    n_poly_points : quadrature points per axis (2-D cost = n_poly_points²)

    Returns
    -------
    I(q) array of shape (len(q),).
    """
    rho_core = n_to_sld(n_core, energy_eV)
    rho_shell = n_to_sld(n_shell, energy_eV)
    rho_matrix = n_to_sld(n_matrix, energy_eV)

    t_shell = R_outer - R_core

    # --- monodisperse ---
    if sigma_r_core == 0.0 and sigma_r_shell == 0.0:
        F = core_shell_form_factor(q, R_core, R_outer, rho_core, rho_shell, rho_matrix)
        return np.asarray(np.abs(F) ** 2, dtype=np.float64)

    # --- 1-D: core radius only ---
    if sigma_r_shell == 0.0:
        def _ff_core(q: np.ndarray, R_c: float) -> np.ndarray:
            return core_shell_form_factor(q, R_c, R_c + t_shell, rho_core, rho_shell, rho_matrix)
        return polydisperse_intensity(q, R_core, sigma_r_core, _ff_core, distribution, n_poly_points)

    # --- 1-D: shell thickness only ---
    if sigma_r_core == 0.0:
        def _ff_shell(q: np.ndarray, t: float) -> np.ndarray:
            return core_shell_form_factor(q, R_core, R_core + t, rho_core, rho_shell, rho_matrix)
        return polydisperse_intensity(q, t_shell, sigma_r_shell, _ff_shell, distribution, n_poly_points)

    # --- 2-D: both ---
    def _ff_2d(q: np.ndarray, R_c: float, t: float) -> np.ndarray:
        return core_shell_form_factor(q, R_c, R_c + t, rho_core, rho_shell, rho_matrix)
    return polydisperse_intensity_2d(
        q, R_core, sigma_r_core, t_shell, sigma_r_shell, _ff_2d, distribution, n_poly_points
    )


def scatter_energy_scan(
    q: np.ndarray,
    energies: np.ndarray,
    df_core: pd.DataFrame,
    df_shell: pd.DataFrame,
    R_core: float,
    R_outer: float,
    df_matrix: Optional[pd.DataFrame] = None,
    sigma_r_core: float = 0.0,
    sigma_r_shell: float = 0.0,
    distribution: DistributionLike = "lognormal",
    n_poly_points: int = 150,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    SAXS intensity for a core-shell particle scanned over photon energy.

    Optical constants are interpolated from the supplied DataFrames at each energy.

    Parameters
    ----------
    q : q values [nm⁻¹]
    energies : photon energies [eV]
    df_core : optical constants DataFrame for core (columns: energy, delta, beta)
    df_shell : optical constants DataFrame for shell
    R_core : mean core radius [nm]
    R_outer : mean outer radius [nm]
    df_matrix : optical constants DataFrame for matrix (None = vacuum throughout)
    sigma_r_core : relative polydispersity of core radius (0.0 = fixed)
    sigma_r_shell : relative polydispersity of shell thickness (0.0 = fixed)
    distribution : distribution type; "lognormal" (default), "schulz", "gaussian",
                   or a frozen scipy dist
    n_poly_points : quadrature points per axis (2-D cost = n_poly_points²)

    Returns
    -------
    q : (len(q),) array
    energies : (len(energies),) array
    I_2d : (len(q), len(energies)) intensity array
    """
    delta_core, beta_core = interpolate_optical_constants(df_core, energies)
    delta_shell, beta_shell = interpolate_optical_constants(df_shell, energies)

    if df_matrix is not None:
        delta_matrix, beta_matrix = interpolate_optical_constants(df_matrix, energies)
    else:
        delta_matrix = np.zeros(len(energies))
        beta_matrix = np.zeros(len(energies))

    I_2d = np.zeros((len(q), len(energies)))

    for i, E in enumerate(energies):
        n_core_i = make_n(delta_core[i], beta_core[i])
        n_shell_i = make_n(delta_shell[i], beta_shell[i])
        n_matrix_i = make_n(delta_matrix[i], beta_matrix[i])

        I_2d[:, i] = scatter_core_shell(
            q,
            R_core,
            R_outer,
            n_core_i,
            n_shell_i,
            E,
            n_matrix=n_matrix_i,
            sigma_r_core=sigma_r_core,
            sigma_r_shell=sigma_r_shell,
            distribution=distribution,
            n_poly_points=n_poly_points,
        )

    return q, energies, I_2d
