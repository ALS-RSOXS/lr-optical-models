"""
Form factor amplitudes for spheres and core-shell particles.
"""

import numpy as np


def _sphere_f(x: np.ndarray) -> np.ndarray:
    """Normalized sphere amplitude: 3[sin(x) - x*cos(x)] / x³, with analytic limit at x→0."""
    return np.where(
        np.abs(x) < 1e-6,
        1.0 - x**2 / 10.0,
        3.0 * (np.sin(x) - x * np.cos(x)) / x**3,
    )


def sphere_form_factor(
    q: np.ndarray,
    R: float,
    delta_rho: complex,
) -> np.ndarray:
    """
    Complex form factor amplitude for a uniform sphere.

    F(q) = Δρ · V · f(qR)

    Parameters
    ----------
    q : q values [nm⁻¹]
    R : sphere radius [nm]
    delta_rho : SLD contrast Δρ = ρ_sphere - ρ_matrix [nm⁻²]

    Returns
    -------
    Complex amplitude array of shape (len(q),).
    """
    V = (4.0 / 3.0) * np.pi * R**3
    return delta_rho * V * _sphere_f(q * R)


def core_shell_form_factor(
    q: np.ndarray,
    R_core: float,
    R_outer: float,
    rho_core: complex,
    rho_shell: complex,
    rho_matrix: complex,
) -> np.ndarray:
    """
    Complex form factor amplitude for a concentric core-shell sphere.

    F(q) = (ρ_core - ρ_shell)·V_core·f(q·R_core)
         + (ρ_shell - ρ_matrix)·V_outer·f(q·R_outer)

    Parameters
    ----------
    q : q values [nm⁻¹]
    R_core : core radius [nm]
    R_outer : outer (shell) radius [nm]
    rho_core, rho_shell, rho_matrix : complex SLDs [nm⁻²]

    Returns
    -------
    Complex amplitude array of shape (len(q),).
    """
    V_core = (4.0 / 3.0) * np.pi * R_core**3
    V_outer = (4.0 / 3.0) * np.pi * R_outer**3

    F = (
        (rho_core - rho_shell) * V_core * _sphere_f(q * R_core)
        + (rho_shell - rho_matrix) * V_outer * _sphere_f(q * R_outer)
    )
    return F
