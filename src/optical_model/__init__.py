"""Building-block optical constants model: analytic step edge + resonant peaks."""

from .building_block import (
    MaterialOpticalModel,
    build_material_model,
    load_material_model,
    save_material_model,
)
from .peaks import load_raw_peak_table, peak_beta_grid, refit_degenerate_peaks
from .step_edge import StepEdgeParams, fit_step_edge, step_beta_total

__all__ = [
    "MaterialOpticalModel",
    "build_material_model",
    "load_material_model",
    "save_material_model",
    "load_raw_peak_table",
    "peak_beta_grid",
    "refit_degenerate_peaks",
    "StepEdgeParams",
    "fit_step_edge",
    "step_beta_total",
]
