"""Bare-atom affine normalization of experimental beta."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from periodictable.xsf import index_of_refraction
from scipy.optimize import curve_fit


@dataclass(frozen=True)
class AffineNorm:
    """Affine map ``scale * beta_exp + shift`` onto bare-atom beta."""

    scale: float
    shift: float

    def apply(self, beta: np.ndarray) -> np.ndarray:
        """Apply the affine map to ``beta``."""
        return float(self.scale) * np.asarray(beta, dtype=float) + float(self.shift)

    def apply_delta(self, delta: np.ndarray) -> np.ndarray:
        """Scale delta by ``scale`` only (no dark-count shift)."""
        return float(self.scale) * np.asarray(delta, dtype=float)


def bare_atom_beta(
    chemical: str, energy_ev: np.ndarray, *, density: float = 1.0
) -> np.ndarray:
    """Compute bare-atom beta for ``chemical`` on ``energy_ev`` (eV)."""
    energy_kev = np.asarray(energy_ev, dtype=float) * 1e-3
    n = index_of_refraction(chemical, density=density, energy=energy_kev)
    return -np.asarray(n.imag, dtype=float)


def normalize_to_bare_atom(
    chemical: str,
    energy_ev: np.ndarray,
    beta_exp: np.ndarray,
    *,
    density: float = 1.0,
    pre_cutoff: float = 920.0,
    post_cutoff: float = 962.0,
    post_second_cutoff: float = 970.0,
) -> AffineNorm:
    """Fit scale and shift so affine-mapped beta matches bare-atom off resonance.

    Uses the same off-resonance windows as the building-block refit notebook:
    ``E <= pre_cutoff`` or ``post_cutoff <= E <= post_second_cutoff``.
    """
    energy = np.asarray(energy_ev, dtype=float)
    beta = np.asarray(beta_exp, dtype=float)
    beta_ba = bare_atom_beta(chemical, energy, density=density)
    region = (energy <= pre_cutoff) | (
        (energy >= post_cutoff) & (energy <= post_second_cutoff)
    )
    (scale, shift), _ = curve_fit(
        lambda b, s, o: s * b + o,
        beta[region],
        beta_ba[region],
    )
    return AffineNorm(scale=float(scale), shift=float(shift))
