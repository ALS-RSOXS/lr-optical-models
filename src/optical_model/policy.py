"""Typed per-material policies for building-block construction."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .edge import ContinuumAnchorRegions
from .refine import RefineConstraints, energy_fit_mask

_CU_SCRATCH_PEAKS_EV: tuple[float, ...] = (
    933.81,
    934.42,
    935.72,
    938.28,
    939.52,
    941.51,
    941.57,
    954.08,
    954.98,
    957.57,
    958.77,
)

_CU2O_SCRATCH_PEAKS_EV: tuple[float, ...] = (
    933.08,
    934.56,
    935.44,
    936.12,
    938.05,
    938.34,
    942.68,
    948.00,
    953.24,
    954.69,
    955.96,
)

_MATERIAL_PRESETS: dict[str, str] = {
    "cu": "cu",
    "cu_metal": "cu",
    "copper": "cu",
    "cu2o": "cu2o",
}


@dataclass(frozen=True)
class ConstructionPolicy:
    """Per-material knobs for NEXAFS building-block construction.

    Owns fit masks, continuum anchors, refine constraints, scratch peak
    seeds, and demo plot windows so callers (notebooks, ``refine_to_nexafs``,
    later ``construct_building_block``) share one typed configuration instead
    of loose dicts.

    Parameters
    ----------
    material : str
        Artifact key under ``@models/optical/<material>/`` (for example
        ``cu`` or ``cu2o``).
    chemical : str
        Chemical formula / stoichiometry string for bare-atom tables and KK.
    label : str
        Human-readable label for plots and summaries.
    constraints : RefineConstraints
        Peak width / location / polish constraints.
    anchors : ContinuumAnchorRegions
        Far pre-/post-edge continuum bare-atom (and optional data) anchors.
    fit_window : tuple of float or None
        Optional ``(lo, hi)`` include window for residuals; ``None`` means
        the full energy grid minus ``exclude_windows``.
    exclude_windows : tuple of tuple of float
        Inspect-only bands removed from the fit (for example Cu near-edge
        artifacts just below the white line).
    min_peak_energy_ev : float or None
        When set, discard or forbid oscillators below this energy.
    resonance_window : tuple of float
        Primary resonance domain for RMSE, grow, and resonance zoom.
    scratch_peak_locations_ev : tuple of float
        Seed peak energies (eV) for from-scratch construction.
    scratch_width_guess_ev : float
        Initial Igor 1/e-half width (eV) for scratch seeds.
    plot_resonance_xlim : tuple of float
        Default resonance-zoom x-limits for demos.
    plot_full_xlim : tuple of float
        Default full-range x-limits for demos.
    """

    material: str
    chemical: str
    label: str
    constraints: RefineConstraints
    anchors: ContinuumAnchorRegions
    fit_window: tuple[float, float] | None = None
    exclude_windows: tuple[tuple[float, float], ...] = ()
    min_peak_energy_ev: float | None = None
    resonance_window: tuple[float, float] = (930.0, 970.0)
    scratch_peak_locations_ev: tuple[float, ...] = ()
    scratch_width_guess_ev: float = 0.85
    plot_resonance_xlim: tuple[float, float] = (930.0, 970.0)
    plot_full_xlim: tuple[float, float] = (900.0, 1020.0)

    def energy_fit_mask(self, energy: np.ndarray) -> np.ndarray:
        """Return the boolean residual mask implied by this policy."""
        return energy_fit_mask(
            energy,
            include_window=self.fit_window,
            exclude_windows=self.exclude_windows,
        )

    def with_anchors(self, anchors: ContinuumAnchorRegions) -> ConstructionPolicy:
        """Return a copy with replaced continuum anchors."""
        return replace(self, anchors=anchors)

    def with_constraints(self, constraints: RefineConstraints) -> ConstructionPolicy:
        """Return a copy with replaced refine constraints."""
        return replace(self, constraints=constraints)

    @classmethod
    def for_cu(cls) -> ConstructionPolicy:
        """Return metallic Cu L-edge construction defaults."""
        return cls(
            material="cu",
            chemical="Cu",
            label="Cu metal",
            constraints=RefineConstraints.for_cu(),
            anchors=ContinuumAnchorRegions.defaults_cu_l_edge(),
            fit_window=None,
            exclude_windows=((920.0, 931.0),),
            min_peak_energy_ev=933.0,
            resonance_window=(933.0, 968.0),
            scratch_peak_locations_ev=_CU_SCRATCH_PEAKS_EV,
            scratch_width_guess_ev=0.85,
            plot_resonance_xlim=(930.0, 970.0),
            plot_full_xlim=(900.0, 1020.0),
        )

    @classmethod
    def for_cu2o(cls) -> ConstructionPolicy:
        """Return Cu2O L-edge construction defaults."""
        return cls(
            material="cu2o",
            chemical="Cu2O",
            label="Cu2O",
            constraints=RefineConstraints.for_cu2o(),
            anchors=ContinuumAnchorRegions.defaults_cu_l_edge(),
            fit_window=None,
            exclude_windows=(),
            min_peak_energy_ev=932.5,
            resonance_window=(932.5, 968.0),
            scratch_peak_locations_ev=_CU2O_SCRATCH_PEAKS_EV,
            scratch_width_guess_ev=0.85,
            plot_resonance_xlim=(930.0, 970.0),
            plot_full_xlim=(900.0, 1020.0),
        )

    @classmethod
    def for_material(cls, material: str) -> ConstructionPolicy:
        """Return a preset for ``material`` (case-insensitive key or alias).

        Raises
        ------
        KeyError
            If ``material`` is not a known construction preset.
        """
        key = str(material).strip().lower().replace(" ", "_")
        resolved = _MATERIAL_PRESETS.get(key)
        if resolved is None:
            raise KeyError(f"unknown material construction policy: {material!r}")
        if resolved == "cu":
            return cls.for_cu()
        return cls.for_cu2o()
