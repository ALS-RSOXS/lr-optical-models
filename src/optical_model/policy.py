"""Edge-generic construction policies hydrated from dumpable section dicts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from typing import Any

import numpy as np

from .edge import ContinuumAnchorRegions
from .refine import RefineConstraints, energy_fit_mask

_IDENTITY_KEYS = frozenset({"material", "chemical", "label"})
_FIT_KEYS = frozenset(
    {
        "fit_window",
        "exclude_windows",
        "continuum_exclude_windows",
        "min_peak_energy_ev",
        "resonance_window",
        "scratch_peak_locations_ev",
        "scratch_width_guess_ev",
        "plot_resonance_xlim",
        "plot_full_xlim",
    }
)
_SECTION_KEYS = frozenset({"identity", "anchors", "constraints", "fit"})


def _normalize_element(element: str) -> str:
    text = str(element).strip()
    if not text:
        raise ValueError("element must be a non-empty string")
    return text


def _normalize_core(core: str) -> str:
    text = str(core).strip().upper()
    if not text:
        raise ValueError("core must be a non-empty string")
    return text


def _as_mapping(value: Any, *, name: str) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    raise TypeError(f"{name} must be a mapping, got {type(value).__name__}")


def _hydrate_anchors(value: Any) -> ContinuumAnchorRegions:
    if isinstance(value, ContinuumAnchorRegions):
        return value
    mapping = _as_mapping(value, name="anchors")
    return ContinuumAnchorRegions(**dict(mapping))


def _hydrate_constraints(
    element: str,
    core: str,
    value: Any | None,
) -> RefineConstraints:
    if value is None:
        return RefineConstraints.for_edge(element, core)
    if isinstance(value, RefineConstraints):
        return value
    mapping = _as_mapping(value, name="constraints")
    return RefineConstraints.for_edge(element, core, **dict(mapping))


@dataclass(frozen=True)
class ConstructionPolicy:
    """Per-material knobs for NEXAFS building-block construction.

    Owns fit masks, continuum anchors, refine constraints, scratch peak
    seeds, and demo plot windows so callers (notebooks, ``refine_to_nexafs``,
    ``construct_building_block``) share one typed configuration instead of
    loose dicts. Build instances with :meth:`for_edge` from ``element``,
    ``core``, and dumpable section dicts (see ``optical_model.materials``).

    Parameters
    ----------
    material : str
        Artifact key under ``@models/optical/<material>/`` (for example
        ``cu`` or ``alq3``).
    chemical : str
        Chemical formula / stoichiometry string for bare-atom tables and KK.
    label : str
        Human-readable label for plots and summaries.
    constraints : RefineConstraints
        Peak width / location / polish constraints.
    anchors : ContinuumAnchorRegions
        Far pre-/post-edge continuum bare-atom (and optional data) anchors.
    edge_family : {"L", "K"}
        Ionization-edge family passed to ``StepEdge.for_element``. ``L``
        builds L3+L2; ``K`` builds a single K step. K-edge continuum fits
        restrict the data residual with ``continuum_exclude_windows`` and
        anchor ``data_mask`` so white-line intensity cannot enter the step.
    fit_window : tuple of float or None
        Optional ``(lo, hi)`` include window for residuals; ``None`` means
        the full energy grid minus ``exclude_windows``.
    exclude_windows : tuple of tuple of float
        Inspect-only bands removed from the fit (for example Cu near-edge
        artifacts just below the white line).
    continuum_exclude_windows : tuple of tuple of float
        Extra bands omitted from the ionization-step residual only (for
        example a carbon pi* white line). Peak growing still uses
        ``energy_fit_mask``.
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
    edge_family: str = "L"
    fit_window: tuple[float, float] | None = None
    exclude_windows: tuple[tuple[float, float], ...] = ()
    continuum_exclude_windows: tuple[tuple[float, float], ...] = ()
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

    def continuum_fit_mask(self, energy: np.ndarray) -> np.ndarray:
        """Return the residual mask used when fitting the ionization step.

        Starts from ``energy_fit_mask`` and removes
        ``continuum_exclude_windows``. K-edge policies further restrict the
        data residual to far pre-/post-edge windows (``anchors.data_mask``)
        so near-edge resonances cannot pull the linear continuum. Bare-atom
        matching still uses ``anchors.bare_atom_mask``, which may include a
        ``connection`` window through the jump.
        """
        mask = self.energy_fit_mask(energy)
        for lo, hi in self.continuum_exclude_windows:
            mask &= ~((energy >= lo) & (energy <= hi))
        if str(self.edge_family).upper() == "K":
            mask &= self.anchors.data_mask(energy)
        return mask

    def with_anchors(self, anchors: ContinuumAnchorRegions) -> ConstructionPolicy:
        """Return a copy with replaced continuum anchors."""
        return replace(self, anchors=anchors)

    def with_constraints(self, constraints: RefineConstraints) -> ConstructionPolicy:
        """Return a copy with replaced refine constraints."""
        return replace(self, constraints=constraints)

    @classmethod
    def for_edge(
        cls,
        element: str | None = None,
        core: str | None = None,
        **kwargs: Any,
    ) -> ConstructionPolicy:
        """Build a policy from ``element``, ``core``, and dumpable sections.

        Nested sections (``identity``, ``anchors``, ``constraints``, ``fit``)
        hydrate typed objects. Flat keys matching dataclass fields override
        section values. Material presets dump as
        ``ConstructionPolicy.for_edge(**PRESET)``. Named ``for_edge`` because
        ``for`` is a Python reserved keyword.

        Parameters
        ----------
        element : str or None
            Absorbing element symbol (for example ``\"C\"`` or ``\"Cu\"``).
            When omitted, read from ``kwargs[\"element\"]``.
        core : str or None
            Core level (``\"K\"``, ``\"L\"``, ...). Sets ``edge_family``.
            When omitted, read from ``kwargs[\"core\"]``.
        **kwargs
            Nested sections and/or flat ``ConstructionPolicy`` fields.

        Returns
        -------
        ConstructionPolicy
            Hydrated construction knobs.

        Raises
        ------
        ValueError
            If ``element`` / ``core`` / required identity fields / anchors are
            missing, or unknown keys appear.
        TypeError
            If a section has the wrong type.
        """
        if element is None:
            if "element" not in kwargs:
                raise ValueError("element is required")
            element = kwargs.pop("element")
        elif "element" in kwargs:
            raise ValueError("element given both positionally and in kwargs")
        if core is None:
            if "core" not in kwargs:
                raise ValueError("core is required")
            core = kwargs.pop("core")
        elif "core" in kwargs:
            raise ValueError("core given both positionally and in kwargs")

        element_n = _normalize_element(str(element))
        core_n = _normalize_core(str(core))

        field_names = {f.name for f in fields(cls)}
        allowed = (
            _SECTION_KEYS | _IDENTITY_KEYS | _FIT_KEYS | field_names | {"edge_family"}
        )
        unknown = set(kwargs) - allowed
        if unknown:
            raise ValueError(
                f"unknown ConstructionPolicy.for_edge keys: {sorted(unknown)}"
            )

        identity = dict(_as_mapping(kwargs.pop("identity", {}), name="identity"))
        fit = dict(_as_mapping(kwargs.pop("fit", {}), name="fit"))
        anchors_raw = kwargs.pop("anchors", None)
        constraints_raw = kwargs.pop("constraints", None)
        edge_family_override = kwargs.pop("edge_family", None)

        for key in list(kwargs):
            if key in _IDENTITY_KEYS:
                identity[key] = kwargs.pop(key)
            elif key in _FIT_KEYS:
                fit[key] = kwargs.pop(key)

        if anchors_raw is None:
            raise ValueError("anchors section is required")

        bad_id = set(identity) - _IDENTITY_KEYS
        if bad_id:
            raise ValueError(f"unknown identity keys: {sorted(bad_id)}")
        bad_fit = set(fit) - _FIT_KEYS
        if bad_fit:
            raise ValueError(f"unknown fit keys: {sorted(bad_fit)}")
        missing_id = _IDENTITY_KEYS - set(identity)
        if missing_id:
            raise ValueError(f"identity missing required keys: {sorted(missing_id)}")

        anchors = _hydrate_anchors(anchors_raw)
        constraints = _hydrate_constraints(element_n, core_n, constraints_raw)
        edge_family = (
            _normalize_core(str(edge_family_override))
            if edge_family_override is not None
            else core_n
        )

        # Remaining kwargs are flat ConstructionPolicy field overrides.
        flat = dict(kwargs)
        if "constraints" in flat:
            constraints = flat.pop("constraints")
            if not isinstance(constraints, RefineConstraints):
                raise TypeError("flat constraints must be a RefineConstraints")
        if "anchors" in flat:
            anchors = _hydrate_anchors(flat.pop("anchors"))

        payload: dict[str, Any] = {
            "material": str(identity["material"]),
            "chemical": str(identity["chemical"]),
            "label": str(identity["label"]),
            "constraints": constraints,
            "anchors": anchors,
            "edge_family": edge_family,
            **fit,
            **flat,
        }
        return cls(**payload)
