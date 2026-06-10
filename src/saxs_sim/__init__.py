"""
saxs_sim — Resonant SAXS simulation for core-shell particles.
"""

from .form_factors import core_shell_form_factor, sphere_form_factor
from .optics import (
    interpolate_optical_constants,
    load_optical_constants,
    make_n,
    n_to_sld,
)
from .polydisperse import polydisperse_intensity, polydisperse_intensity_2d, _build_distribution
from .scatter import scatter_core_shell, scatter_energy_scan, scatter_sphere
from . import plot

__all__ = [
    "scatter_sphere",
    "scatter_core_shell",
    "scatter_energy_scan",
    "load_optical_constants",
    "make_n",
    "n_to_sld",
    "interpolate_optical_constants",
    "sphere_form_factor",
    "core_shell_form_factor",
    "polydisperse_intensity",
    "polydisperse_intensity_2d",
    "_build_distribution",
    "plot",
]
