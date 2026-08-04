"""Composable building-block optical model (exact and frozen modes)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from .edge import StepEdge
from .kk import delta_on_grid
from .parameter import Parameter
from .peak_set import PeakSet

OpticalMode = Literal["exact", "frozen"]


@dataclass
class OpticalModel:
    """Step edge plus resonant peaks evaluated as optical constants.

    Parameters
    ----------
    chemical : str
        Stoichiometry used for bare-atom / KK bookkeeping.
    step_edge : StepEdge
        Continuum and ionization steps.
    peaks : PeakSet
        Ordered resonant oscillators.
    mode : {\"exact\", \"frozen\"}
        ``exact`` exposes oscillator internals; ``frozen`` holds them fixed and
        only varies ``energy_offset`` / ``density_scale`` when those vary flags
        are set.
    energy_offset : Parameter, optional
        Additive energy shift applied before evaluating the shape.
    density_scale : Parameter, optional
        Multiplicative scale on beta and analytic/KK delta.
    material : str, optional
        Artifact material key (for example ``\"cu2o\"``).
    """

    chemical: str
    step_edge: StepEdge
    peaks: PeakSet
    mode: OpticalMode = "exact"
    energy_offset: Parameter | None = None
    density_scale: Parameter | None = None
    material: str = ""

    def __post_init__(self) -> None:
        if self.energy_offset is None:
            self.energy_offset = Parameter(
                0.0,
                name="optics.energy_offset",
                units="eV",
                bounds=(-5.0, 5.0),
                vary=False,
            )
        if self.density_scale is None:
            self.density_scale = Parameter(
                1.0, name="optics.density_scale", bounds=(0.1, 10.0), vary=False
            )

    def _grid(self, energy: np.ndarray) -> np.ndarray:
        return np.asarray(energy, dtype=float) + float(self.energy_offset.value)

    def background_beta(self, energy: np.ndarray) -> np.ndarray:
        """Evaluate step-edge / continuum beta with global knobs applied."""
        beta = self.step_edge.beta(self._grid(energy))
        return float(self.density_scale.value) * beta

    def beta(self, energy: np.ndarray) -> np.ndarray:
        """Evaluate total model beta (continuum + peaks) on ``energy``."""
        e = self._grid(energy)
        beta = self.step_edge.beta(e) + self.peaks.beta(e)
        return float(self.density_scale.value) * beta

    def delta_analytic(self, energy: np.ndarray) -> np.ndarray:
        """Evaluate analytic Dawson peak delta only (no continuum KK piece)."""
        e = self._grid(energy)
        return float(self.density_scale.value) * self.peaks.delta(e)

    def delta_kk(self, energy: np.ndarray, *, density: float = 1.0) -> np.ndarray:
        """Derive delta by kkcalc2 of total model beta, interpolated to ``energy``."""
        e = np.asarray(energy, dtype=float)
        beta = self.beta(e)
        return delta_on_grid(e, beta, self.chemical, density=density)

    def as_frame(self, energy: np.ndarray, *, delta: str = "kk") -> pd.DataFrame:
        """Return a DataFrame of energy, beta, and delta on ``energy``.

        Parameters
        ----------
        energy : numpy.ndarray
            Evaluation grid in eV.
        delta : {\"kk\", \"analytic_peaks\"}
            Delta construction method.
        """
        e = np.asarray(energy, dtype=float)
        if delta == "kk":
            d = self.delta_kk(e)
        elif delta == "analytic_peaks":
            d = self.delta_analytic(e)
        else:
            raise ValueError(f"Unknown delta mode: {delta!r}")
        return pd.DataFrame({"energy": e, "beta": self.beta(e), "delta": d})

    def freeze(self, vary: list[str] | None = None) -> OpticalModel:
        """Return a frozen-mode copy; only names in ``vary`` stay free.

        Allowed vary names: ``energy_offset``, ``density_scale``.
        """
        allowed = {"energy_offset", "density_scale"}
        names = set(vary or [])
        unknown = names - allowed
        if unknown:
            raise ValueError(
                f"freeze vary names must be in {sorted(allowed)}, got {sorted(unknown)}"
            )
        energy_offset = Parameter(
            float(self.energy_offset.value) if self.energy_offset is not None else 0.0,
            name="optics.energy_offset",
            units="eV",
            bounds=(-5.0, 5.0),
            vary="energy_offset" in names,
        )
        density_scale = Parameter(
            float(self.density_scale.value) if self.density_scale is not None else 1.0,
            name="optics.density_scale",
            bounds=(0.1, 10.0),
            vary="density_scale" in names,
        )
        frozen_peaks = PeakSet.from_frame(self.peaks.to_frame())
        frozen_peaks.hold_all_fixed()
        return OpticalModel(
            chemical=self.chemical,
            step_edge=self.step_edge,
            peaks=frozen_peaks,
            mode="frozen",
            energy_offset=energy_offset,
            density_scale=density_scale,
            material=self.material,
        )

    def report(self) -> str:
        """Return a short human-readable summary of mode, edge, and peak count."""
        n = len(self.peaks)
        edges = ",".join(self.step_edge.steps)
        return (
            f"OpticalModel(chemical={self.chemical!r}, mode={self.mode!r}, "
            f"steps=[{edges}], n_peaks={n}, "
            f"E0={float(self.energy_offset.value):g}, "
            f"scale={float(self.density_scale.value):g})"
        )
