"""NEXAFS identification and refinement into an OpticalModel."""

from __future__ import annotations

import json
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
from scipy.optimize import least_squares, lsq_linear
from scipy.signal import find_peaks

from utils.helpers.io import read_oc, resolve_special_path

from .edge import Continuum, ContinuumAnchorRegions, IonizationStep, StepEdge
from .normalize import AffineNorm, bare_atom_beta, normalize_to_bare_atom
from .optics import OpticalModel
from .parameter import Parameter
from .peak_set import (
    MIN_PLAUSIBLE_WIDTH_EV,
    Peak,
    PeakSet,
    filter_peaks_by_energy,
    sigma_from_width,
)

if TYPE_CHECKING:
    from .policy import ConstructionPolicy

_BKG_ABS_FLOOR = 1e-30
LocalRefitMode = Literal["all", "degenerate", "none"]
PeakGrowStrategy = Literal["thin_seed_grow", "post_polish_loop", "greedy_one"]


def energy_fit_mask(
    energy: np.ndarray,
    *,
    include_window: tuple[float, float] | None = None,
    exclude_windows: tuple[tuple[float, float], ...] = (),
) -> np.ndarray:
    """Build a boolean fit mask over ``energy``.

    Parameters
    ----------
    energy : numpy.ndarray
        Photon energy grid in eV.
    include_window : tuple of float or None, optional
        If set, only energies inside ``(lo, hi)`` start as included.
    exclude_windows : tuple of tuple of float, optional
        Inspection-only bands (for example Cu pre-edge artifacts) removed
        from the fit even when inside ``include_window``.

    Returns
    -------
    numpy.ndarray
        Boolean mask; ``True`` where residuals may enter the objective.
    """
    e = np.asarray(energy, dtype=float)
    if include_window is None:
        mask = np.ones(e.shape, dtype=bool)
    else:
        lo, hi = include_window
        mask = (e >= lo) & (e <= hi)
    for lo, hi in exclude_windows:
        mask &= ~((e >= lo) & (e <= hi))
    return mask


@dataclass(frozen=True)
class EnergyDependentWidthLaw:
    """Photon-energy-dependent peak-width allowance.

    Pre-edge (``E < reference_edge``): linearly interpolate from
    ``first_peak_max_ev`` at the lowest peak energy to ``pre_edge_max_ev`` at
    the reference edge (typically L3). Post-edge: lifetime-like growth
    ``post_base_ev + post_slope * (E - reference_edge)``, capped at
    ``abs_max_ev``.

    Parameters
    ----------
    first_peak_max_ev : float
        Soft width cap at the lowest-energy oscillator (white-line start).
    pre_edge_max_ev : float
        Soft width cap approached as ``E -> reference_edge`` from below.
    post_base_ev : float
        Soft width cap just above the reference edge.
    post_slope : float
        Additional soft-cap width per eV above the reference edge.
    abs_max_ev : float
        Absolute soft-cap ceiling post-edge.
    hard_scale : float
        Hard optimizer bound is ``min(soft * hard_scale, soft + hard_pad_ev)``.
    hard_pad_ev : float
        Additive slack on the hard bound above the soft cap.
    """

    first_peak_max_ev: float = 0.9
    pre_edge_max_ev: float = 3.0
    post_base_ev: float = 2.0
    post_slope: float = 0.1
    abs_max_ev: float = 4.0
    hard_scale: float = 1.5
    hard_pad_ev: float = 1.0

    def soft_caps(self, locations: np.ndarray, reference_edge_ev: float) -> np.ndarray:
        """Return per-peak soft width caps for ``locations`` (eV)."""
        locs = np.asarray(locations, dtype=float)
        if locs.size == 0:
            return locs
        e0 = float(np.min(locs))
        edge = float(reference_edge_ev)
        span = max(edge - e0, np.finfo(float).tiny)
        caps = np.empty(locs.shape, dtype=float)
        for i, energy in enumerate(locs):
            if energy < edge:
                t = float(np.clip((energy - e0) / span, 0.0, 1.0))
                caps[i] = self.first_peak_max_ev + t * (
                    self.pre_edge_max_ev - self.first_peak_max_ev
                )
            else:
                caps[i] = min(
                    self.abs_max_ev,
                    self.post_base_ev + self.post_slope * (energy - edge),
                )
        return caps

    def hard_caps(self, locations: np.ndarray, reference_edge_ev: float) -> np.ndarray:
        """Return per-peak hard width upper bounds for the optimizer."""
        soft = self.soft_caps(locations, reference_edge_ev)
        return np.minimum(soft * self.hard_scale, soft + self.hard_pad_ev)


@dataclass(frozen=True)
class RefineConstraints:
    """Constraints applied during peak cleanup and joint polish.

    Parameters
    ----------
    min_peak_width_ev : float
        Lower bound on Igor 1/e-half peak widths during polish.
    max_peak_width_ev : float or None
        Global hard upper bound on peak widths when ``width_law`` is unset.
    soft_width_cap_ev : float or None
        Flat soft penalty threshold when ``width_law`` is unset.
    soft_width_penalty : float
        Weight on width-cap excess appended to the residual.
    width_law : EnergyDependentWidthLaw or None
        When set, per-peak soft/hard caps follow photon energy (preferred).
    min_peak_gap_ev : float
        Soft penalty when adjacent peak locations violate this gap (only when
        locations are opened).
    location_window_ev : float
        If > 0, allow peak locations to move within ``+/-`` this window.
    local_refit : {\"all\", \"degenerate\", \"none\"}
        Which peaks get a local width/height cleanup before polish.
    max_step_width_ev : float
        Hard upper bound on ionization-step erf widths during polish.
    min_step_width_ev : float
        Hard lower bound on ionization-step erf widths during polish.
    step_energy_ev : float or None
        When ``StepEdge.pieces`` is set, seed the erf center here (eV)
        before polish. ``None`` keeps the current center.
    step_width_ev : float or None
        When ``StepEdge.pieces`` is set, seed the erf width here (eV)
        before polish. ``None`` keeps the current width.
    max_step_energy_shift_ev : float
        When ``StepEdge.pieces`` is set, the erf center may move upward by up
        to this many eV from the seed (floored at the bare-atom jump).
        ``0`` holds the center. Additive L-edge polish still holds step
        energies regardless of this value.
    max_step_energy_shift_low_ev : float or None
        When set with piecewise edges, downward shift from the seed is limited
        to this value (defaults to ``max_step_energy_shift_ev``).
    max_continuum_slope : float or None
        When set, hard upper bound on the linear continuum slope (use ``0``
        so pre-edge continuum cannot rise).
    max_step_decay : float or None
        When set, hard upper bound on each ionization-step post-edge decay
        (use ``0`` so inter-edge connection slopes stay non-positive).
    label_by_edge : bool
        When ``True``, rename peaks ``L3_p*`` / ``L2_p*`` using the fitted
        L3 edge energy as the split.
    """

    min_peak_width_ev: float = 0.3
    max_peak_width_ev: float | None = None
    soft_width_cap_ev: float | None = None
    soft_width_penalty: float = 0.0
    width_law: EnergyDependentWidthLaw | None = None
    min_peak_gap_ev: float = 0.0
    location_window_ev: float = 0.0
    local_refit: LocalRefitMode = "all"
    max_step_width_ev: float = 20.0
    min_step_width_ev: float = 0.1
    step_energy_ev: float | None = None
    step_width_ev: float | None = None
    max_step_energy_shift_ev: float = 0.0
    max_step_energy_shift_low_ev: float | None = None
    max_continuum_slope: float | None = None
    max_step_decay: float | None = None
    label_by_edge: bool = False

    @classmethod
    def unconstrained(cls) -> RefineConstraints:
        """Return MVP defaults matching the original building-block-refit polish."""
        return cls()

    @classmethod
    def for_edge(
        cls,
        element: str | None = None,
        core: str | None = None,
        **kwargs: Any,
    ) -> RefineConstraints:
        """Build refine constraints for an absorbing ``element`` and ``core``.

        Built-in edge recipes (physics defaults, not material names):

        - ``(\"C\", \"K\")`` — carbon K-edge width law and delayed IP bridge seeds
        - ``(\"Cu\", \"L\")`` — Cu L-edge energy-dependent width caps

        Other ``(element, core)`` pairs succeed when ``kwargs`` fully specify
        the dataclass fields needed by the caller; otherwise raise. Named
        ``for_edge`` because ``for`` is a Python reserved keyword.

        Parameters
        ----------
        element : str or None
            Absorbing element symbol. When omitted, read from
            ``kwargs[\"element\"]``.
        core : str or None
            Core level (``\"K\"``, ``\"L\"``, ...). When omitted, read from
            ``kwargs[\"core\"]``.
        **kwargs
            Field overrides merged onto the edge recipe (or the full
            constructor payload for unsupported pairs).

        Returns
        -------
        RefineConstraints
            Constraints for polish / grow / staged refine.

        Raises
        ------
        ValueError
            If ``element`` / ``core`` are missing, or the pair has no recipe
            and ``kwargs`` are insufficient to construct the dataclass.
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

        element_n = str(element).strip()
        core_n = str(core).strip().upper()
        if not element_n or not core_n:
            raise ValueError("element and core must be non-empty")

        key = (element_n.casefold(), core_n)
        if key == ("c", "K"):
            base = cls(
                min_peak_width_ev=0.3,
                width_law=EnergyDependentWidthLaw(
                    first_peak_max_ev=0.75,
                    pre_edge_max_ev=1.25,
                    post_base_ev=2.5,
                    post_slope=0.2,
                    abs_max_ev=8.0,
                    hard_scale=1.5,
                    hard_pad_ev=1.0,
                ),
                soft_width_penalty=2.0e-3,
                min_peak_gap_ev=0.55,
                location_window_ev=0.25,
                local_refit="all",
                max_step_width_ev=2.0,
                min_step_width_ev=0.1,
                step_energy_ev=300.0,
                step_width_ev=1.0,
                max_step_energy_shift_ev=10.0,
                max_step_energy_shift_low_ev=5.0,
                max_continuum_slope=0.0,
                max_step_decay=0.0,
                label_by_edge=False,
            )
            return replace(base, **kwargs) if kwargs else base
        if key == ("cu", "L"):
            base = cls(
                min_peak_width_ev=0.3,
                width_law=EnergyDependentWidthLaw(
                    first_peak_max_ev=0.9,
                    pre_edge_max_ev=3.0,
                    post_base_ev=2.0,
                    post_slope=0.1,
                    abs_max_ev=4.0,
                    hard_scale=1.5,
                    hard_pad_ev=1.0,
                ),
                soft_width_penalty=2.0e-3,
                location_window_ev=0.3,
                local_refit="all",
                max_step_width_ev=2.0,
                max_continuum_slope=0.0,
                max_step_decay=0.0,
                label_by_edge=True,
            )
            return replace(base, **kwargs) if kwargs else base

        field_names = {f.name for f in fields(cls)}
        unknown = set(kwargs) - field_names
        if unknown:
            raise ValueError(
                f"unknown RefineConstraints.for_edge keys: {sorted(unknown)}; "
                f"unsupported (element, core)=({element_n!r}, {core_n!r})"
            )
        if not kwargs:
            raise ValueError(
                f"unsupported (element, core)=({element_n!r}, {core_n!r}); "
                "pass explicit RefineConstraints field kwargs or use a "
                "material preset under optical_model.materials"
            )
        try:
            return cls(**kwargs)
        except TypeError as exc:
            raise ValueError(
                f"unsupported (element, core)=({element_n!r}, {core_n!r}); "
                "pass explicit RefineConstraints field kwargs or use a "
                "material preset under optical_model.materials"
            ) from exc


@dataclass(frozen=True)
class RefineResult:
    """Outputs of a bare-atom-normalized building-block refine."""

    optics: OpticalModel
    affine: AffineNorm
    energy: np.ndarray
    beta_exp: np.ndarray
    delta_exp: np.ndarray
    beta_model: np.ndarray
    delta_model: np.ndarray
    rmse: dict[str, float]
    constraints: RefineConstraints | None = None


@dataclass(frozen=True)
class NormalizedNexafs:
    """Bare-atom-normalized experimental NEXAFS grids for one material.

    Parameters
    ----------
    material : str
        Artifact key under ``@models/optical/<material>/``.
    chemical : str
        Stoichiometry used for bare-atom normalization.
    affine : AffineNorm
        Affine map applied to experimental beta (and scale-only to delta).
    energy, beta : numpy.ndarray
        Normalized experimental beta grid.
    energy_bkg, beta_bkg : numpy.ndarray
        Normalized experimental background / continuum grid.
    energy_oc, beta_oc, delta_oc : numpy.ndarray
        Normalized optical-constant grids.
    bare_atom : numpy.ndarray
        Bare-atom beta on ``energy``.
    """

    material: str
    chemical: str
    affine: AffineNorm
    energy: np.ndarray
    beta: np.ndarray
    energy_bkg: np.ndarray
    beta_bkg: np.ndarray
    energy_oc: np.ndarray
    beta_oc: np.ndarray
    delta_oc: np.ndarray
    bare_atom: np.ndarray

    def bare_atom_on(self, energy: np.ndarray, *, density: float = 1.0) -> np.ndarray:
        """Evaluate bare-atom beta on an arbitrary energy grid."""
        return bare_atom_beta(self.chemical, energy, density=density)

    @classmethod
    def from_grids(
        cls,
        *,
        material: str,
        chemical: str,
        energy: np.ndarray,
        beta: np.ndarray,
        delta: np.ndarray | None = None,
        density: float = 1.0,
        affine: AffineNorm | None = None,
    ) -> NormalizedNexafs:
        """Build a NormalizedNexafs from in-memory energy/beta grids.

        Use this when experimental products are optical-constant tables
        rather than separate ``beta`` / ``bkg`` CSVs (for example Alq3).
        The same arrays are reused for the background and OC slots so
        K-edge continuum fits can apply ``continuum_fit_mask``.

        Parameters
        ----------
        material : str
            Artifact key stored on the bundle.
        chemical : str
            Stoichiometry for bare-atom beta.
        energy : numpy.ndarray
            Photon energy grid in eV.
        beta : numpy.ndarray
            Absorption beta on ``energy`` (already on the working scale).
        delta : numpy.ndarray or None, optional
            Refractive decrement on ``energy``; zeros when omitted.
        density : float, optional
            Bare-atom density in g/cm^3.
        affine : AffineNorm or None, optional
            Recorded affine map; identity when omitted.

        Returns
        -------
        NormalizedNexafs
            Bundle with ``energy_bkg`` / ``energy_oc`` aliased to ``energy``.
        """
        e = np.asarray(energy, dtype=float)
        b = np.asarray(beta, dtype=float)
        if b.shape != e.shape:
            raise ValueError("beta must match energy shape")
        if delta is None:
            d = np.zeros(e.shape, dtype=float)
        else:
            d = np.asarray(delta, dtype=float)
            if d.shape != e.shape:
                raise ValueError("delta must match energy shape")
        aff = affine if affine is not None else AffineNorm(scale=1.0, shift=0.0)
        return cls(
            material=str(material),
            chemical=str(chemical),
            affine=aff,
            energy=e,
            beta=b,
            energy_bkg=e,
            beta_bkg=b,
            energy_oc=e,
            beta_oc=b,
            delta_oc=d,
            bare_atom=bare_atom_beta(chemical, e, density=density),
        )


def load_normalized_nexafs(
    material: str,
    chemical: str,
    *,
    density: float = 1.0,
) -> NormalizedNexafs:
    """Load experimental beta/bkg/oc and affine-normalize to bare atom.

    Parameters
    ----------
    material : str
        Artifact key under ``@models/optical/<material>/``.
    chemical : str
        Stoichiometry for bare-atom tables.
    density : float, optional
        Bare-atom density (g/cm^3); fixed at 1 for comparable scales.

    Returns
    -------
    NormalizedNexafs
        Normalized arrays plus the affine map.
    """
    df_beta = read_oc(material, "exp", "beta")
    df_bkg = read_oc(material, "exp", "bkg")
    df_oc = read_oc(material, "exp", "oc")
    affine = normalize_to_bare_atom(
        chemical,
        df_beta["energy"].to_numpy(),
        df_beta["beta"].to_numpy(),
        density=density,
    )
    energy = df_beta["energy"].to_numpy()
    return NormalizedNexafs(
        material=material,
        chemical=chemical,
        affine=affine,
        energy=energy,
        beta=affine.apply(df_beta["beta"].to_numpy()),
        energy_bkg=df_bkg["energy"].to_numpy(),
        beta_bkg=affine.apply(df_bkg["beta"].to_numpy()),
        energy_oc=df_oc["energy"].to_numpy(),
        beta_oc=affine.apply(df_oc["beta"].to_numpy()),
        delta_oc=affine.apply_delta(df_oc["delta"].to_numpy()),
        bare_atom=bare_atom_beta(chemical, energy, density=density),
    )


def load_bb_starting_point(material: str) -> tuple[dict, pd.DataFrame]:
    """Load ``ionization_edge.json`` and ``buildingblock.csv`` for ``material``."""
    edge_path = resolve_special_path(
        f"@models/optical/{material}/bb/ionization_edge.json"
    )
    peaks_path = resolve_special_path(
        f"@models/optical/{material}/bb/buildingblock.csv"
    )
    step_edge0 = json.loads(Path(edge_path).read_text())
    peaks0 = pd.read_csv(peaks_path)
    return step_edge0, peaks0


def identify_peaks(
    seed: pd.DataFrame | PeakSet, *, height_scale: float = 1.0
) -> PeakSet:
    """Build a labeled PeakSet from a building-block table or existing PeakSet."""
    if isinstance(seed, PeakSet):
        return seed.sort_by_energy()
    frame = seed.copy()
    if "height" in frame.columns:
        frame = frame.copy()
        frame["height"] = frame["height"].to_numpy(dtype=float) * height_scale
    if "label" not in frame.columns:
        frame = frame.copy()
        frame["label"] = [f"p{i}" for i in range(len(frame))]
    return PeakSet.from_frame(
        frame[["location", "width", "height", "label"]]
    ).sort_by_energy()


def step_flattened_residual(
    energy: np.ndarray,
    beta: np.ndarray,
    step_edge: StepEdge,
) -> np.ndarray:
    """Subtract the full step-edge model from ``beta`` to isolate peak structure.

    Parameters
    ----------
    energy : numpy.ndarray
        Photon energies in eV.
    beta : numpy.ndarray
        Absorption beta on the same grid (typically bare-atom normalized).
    step_edge : StepEdge
        Fitted continuum + ionization steps.

    Returns
    -------
    numpy.ndarray
        ``beta - step_edge.beta(energy)``; near zero off resonance when the
        edge model matches the continuum.
    """
    return np.asarray(beta, dtype=float) - step_edge.beta(energy)


_MIN_RESIDUAL_SAMPLES = 3


def propose_peaks_from_residual(
    energy: np.ndarray,
    residual: np.ndarray,
    *,
    prominence: float | None = None,
    min_distance_ev: float = 0.4,
    width_guess_ev: float = 0.8,
    energy_window: tuple[float, float] | None = (930.0, 970.0),
    existing: PeakSet | None = None,
    min_sep_from_existing_ev: float = 0.35,
    min_peak_energy_ev: float | None = None,
) -> PeakSet:
    """Propose Gaussian peak seeds from a step-flattened beta residual.

    Uses ``scipy.signal.find_peaks`` on the residual inside ``energy_window``.
    Candidates within ``min_sep_from_existing_ev`` of an ``existing`` peak are
    skipped so the seed table grows only where structure is unexplained.

    Parameters
    ----------
    energy : numpy.ndarray
        Energy grid in eV.
    residual : numpy.ndarray
        Step-flattened beta (see :func:`step_flattened_residual`).
    prominence : float or None, optional
        Peak prominence threshold. Defaults to 5% of the residual peak-to-peak.
    min_distance_ev : float, optional
        Minimum separation between proposed peaks in eV.
    width_guess_ev : float, optional
        Initial Igor 1/e-half width assigned to each proposal.
    energy_window : tuple of float or None, optional
        Fit window ``(lo, hi)``; ``None`` uses the full grid.
    existing : PeakSet or None, optional
        Peaks already in the model; nearby proposals are dropped.
    min_sep_from_existing_ev : float, optional
        Exclusion radius around existing peak locations.
    min_peak_energy_ev : float or None, optional
        Reject proposals below this energy (keeps oscillators out of inspect-only
        pre-edge artifact bands).

    Returns
    -------
    PeakSet
        Newly proposed peaks only (not merged with ``existing``).
    """
    e = np.asarray(energy, dtype=float)
    r = np.asarray(residual, dtype=float)
    if energy_window is not None:
        lo, hi = energy_window
        mask = (e >= lo) & (e <= hi)
    else:
        mask = np.ones(e.shape, dtype=bool)
    if min_peak_energy_ev is not None:
        mask &= e >= float(min_peak_energy_ev)
    e_w = e[mask]
    r_w = r[mask]
    if e_w.size < _MIN_RESIDUAL_SAMPLES:
        return PeakSet()

    de = float(np.median(np.diff(e_w)))
    distance = max(round(min_distance_ev / max(de, 1e-6)), 1)
    prom = (
        float(prominence)
        if prominence is not None
        else max(0.05 * float(np.ptp(r_w)), 1e-9)
    )
    idx, _props = find_peaks(r_w, prominence=prom, distance=distance)
    existing_locs = (
        np.array([float(p.energy.value) for p in existing])
        if existing is not None
        else np.array([])
    )

    proposals: list[Peak] = []
    for i, j in enumerate(idx):
        loc = float(e_w[j])
        if existing_locs.size and np.any(
            np.abs(existing_locs - loc) < min_sep_from_existing_ev
        ):
            continue
        height = float(max(r_w[j], 0.0))
        if height <= 0.0:
            continue
        proposals.append(
            Peak.from_values(
                loc,
                float(width_guess_ev),
                height,
                label=f"res_p{i}",
            )
        )
    return PeakSet(proposals).sort_by_energy()


def merge_peak_sets(*sets: PeakSet) -> PeakSet:
    """Concatenate peak sets and sort by energy; labels must remain unique."""
    peaks: list[Peak] = []
    for peak_set in sets:
        peaks.extend(list(peak_set))
    return PeakSet(peaks).sort_by_energy()


@dataclass(frozen=True)
class PeakGrowResult:
    """Outcome of an iterative residual peak-growth strategy.

    Parameters
    ----------
    strategy : str
        Strategy name that produced this result.
    step_edge : StepEdge
        Step edge after the final cleanup / polish.
    peaks : PeakSet
        Final oscillator table.
    rmse : float
        Root-mean-square residual of ``beta - model`` on the growth window.
    history : tuple of dict
        Per-iteration snapshots with keys ``n_peaks``, ``rmse``, and
        ``added``.
    """

    strategy: str
    step_edge: StepEdge
    peaks: PeakSet
    rmse: float
    history: tuple[dict[str, float | int], ...]


def model_residual(
    energy: np.ndarray,
    beta: np.ndarray,
    step_edge: StepEdge,
    peaks: PeakSet | None = None,
    *,
    density_scale: float = 1.0,
) -> np.ndarray:
    """Return ``beta - density_scale * (step + peaks)`` for residual search."""
    model = step_edge.beta(energy)
    if peaks is not None and len(peaks) > 0:
        model = model + peaks.beta(energy)
    return np.asarray(beta, dtype=float) - float(density_scale) * model


def window_rmse(
    energy: np.ndarray,
    beta: np.ndarray,
    step_edge: StepEdge,
    peaks: PeakSet,
    energy_window: tuple[float, float] | None = None,
    *,
    density_scale: float = 1.0,
) -> float:
    """Compute RMSE of the optical model on an optional energy window."""
    residual = model_residual(
        energy, beta, step_edge, peaks, density_scale=density_scale
    )
    e = np.asarray(energy, dtype=float)
    if energy_window is not None:
        lo, hi = energy_window
        mask = (e >= lo) & (e <= hi)
        residual = residual[mask]
    if residual.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean(residual**2)))


def _relabel_peaks(peaks: PeakSet, prefix: str = "p") -> PeakSet:
    labeled = [
        Peak.from_values(
            float(peak.energy.value),
            float(peak.width.value),
            float(peak.amplitude.value),
            label=f"{prefix}{i}",
            theta=float(peak.theta.value),
        )
        for i, peak in enumerate(peaks.sort_by_energy())
    ]
    return PeakSet(labeled)


def _tallest_peaks(peaks: PeakSet, n: int) -> PeakSet:
    if n <= 0 or len(peaks) == 0:
        return PeakSet()
    ranked = sorted(
        peaks,
        key=lambda peak: float(peak.amplitude.value),
        reverse=True,
    )
    return _relabel_peaks(PeakSet(ranked[:n]), prefix="seed")


def _finalize_peaks(
    energy: np.ndarray,
    beta: np.ndarray,
    step_edge: StepEdge,
    peaks: PeakSet,
    constraints: RefineConstraints,
    *,
    polish: bool,
    energy_window: tuple[float, float] | None = None,
    fit_mask: np.ndarray | None = None,
    bare_atom: np.ndarray | None = None,
    anchors: ContinuumAnchorRegions | None = None,
) -> tuple[StepEdge, PeakSet, float]:
    if len(peaks) == 0:
        return step_edge, PeakSet(), float("inf")
    peaks = _relabel_peaks(peaks)
    cleaned = refit_peak_widths_heights(
        energy,
        beta,
        step_edge.beta(energy),
        peaks,
        mode=constraints.local_refit,
    )
    if not polish:
        return (
            step_edge,
            cleaned,
            window_rmse(energy, beta, step_edge, cleaned, energy_window),
        )
    edge, polished, _rmse_full = joint_polish(
        energy,
        beta,
        step_edge,
        cleaned,
        constraints=constraints,
        fit_mask=fit_mask,
        bare_atom=bare_atom,
        anchors=anchors,
    )
    if constraints.label_by_edge:
        polished = label_peaks_by_edge(polished, edge)
    return (
        edge,
        polished,
        window_rmse(energy, beta, edge, polished, energy_window),
    )


def grow_peaks_from_residual(
    energy: np.ndarray,
    beta: np.ndarray,
    step_edge: StepEdge,
    *,
    strategy: PeakGrowStrategy,
    seed_peaks: PeakSet | None = None,
    constraints: RefineConstraints | None = None,
    energy_window: tuple[float, float] | None = (930.0, 970.0),
    max_peaks: int = 24,
    max_iters: int = 12,
    n_thin_seed: int = 3,
    min_rmse_improvement: float = 1.0e-9,
    prominence: float | None = None,
    min_distance_ev: float = 0.45,
    min_sep_from_existing_ev: float = 0.4,
    width_guess_ev: float = 0.8,
    polish_each_iter: bool = True,
    min_peak_energy_ev: float | None = None,
    exclude_windows: tuple[tuple[float, float], ...] = (),
    bare_atom: np.ndarray | None = None,
    anchors: ContinuumAnchorRegions | None = None,
) -> PeakGrowResult:
    """Grow a peak table from step-/model-flattened residuals.

    Strategies
    ----------
    thin_seed_grow
        Start from the ``n_thin_seed`` tallest residual lobes (ignoring a dense
        prior), then repeatedly merge newly proposed residual peaks and refine.
    post_polish_loop
        Start from ``seed_peaks``, polish, then add residual proposals and
        re-polish until RMSE stops improving.
    greedy_one
        Start empty (or from ``seed_peaks`` if given) and accept at most one
        new residual peak per iteration when it improves window RMSE.

    Parameters
    ----------
    energy, beta : numpy.ndarray
        Normalized NEXAFS grid.
    step_edge : StepEdge
        Fitted ionization continuum used as the flatten baseline.
    strategy : {\"thin_seed_grow\", \"post_polish_loop\", \"greedy_one\"}
        Residual-growth algorithm.
    seed_peaks : PeakSet or None, optional
        Required for ``post_polish_loop``; optional warm start for ``greedy_one``.
    constraints : RefineConstraints or None, optional
        Local cleanup / joint polish constraints.
    energy_window : tuple of float or None, optional
        Resonance window for proposal search and reported RMSE.
    max_peaks, max_iters : int, optional
        Hard caps on table size and growth iterations.
    n_thin_seed : int, optional
        Number of initial lobes for ``thin_seed_grow``.
    min_rmse_improvement : float, optional
        Minimum absolute RMSE drop required to accept an iteration.
    prominence, min_distance_ev, min_sep_from_existing_ev, width_guess_ev
        Forwarded to :func:`propose_peaks_from_residual`.
    polish_each_iter : bool, optional
        When ``True``, run :func:`joint_polish` after each accepted addition.
    min_peak_energy_ev : float or None, optional
        Reject residual proposals below this energy.
    exclude_windows : tuple of tuple of float, optional
        Inspect-only bands excluded from joint-polish residuals.
    bare_atom, anchors
        Forwarded to :func:`joint_polish` so the continuum keeps tracking
        bare atom in far pre-/post-edge windows during growth.

    Returns
    -------
    PeakGrowResult
        Final edge, peaks, RMSE, and iteration history.

    Raises
    ------
    ValueError
        If ``strategy`` is unknown or ``post_polish_loop`` lacks seed peaks.
    """
    cons = constraints or RefineConstraints.unconstrained()
    history: list[dict[str, float | int]] = []
    polish_mask = energy_fit_mask(
        energy, include_window=None, exclude_windows=exclude_windows
    )

    def propose(current_edge: StepEdge, current: PeakSet) -> PeakSet:
        residual = model_residual(energy, beta, current_edge, current)
        return propose_peaks_from_residual(
            energy,
            residual,
            prominence=prominence,
            min_distance_ev=min_distance_ev,
            width_guess_ev=width_guess_ev,
            energy_window=energy_window,
            existing=current,
            min_sep_from_existing_ev=min_sep_from_existing_ev,
            min_peak_energy_ev=min_peak_energy_ev,
        )

    def accept_growth_loop(
        edge: StepEdge,
        current: PeakSet,
        rmse: float,
        *,
        polish: bool,
    ) -> PeakGrowResult:
        for _ in range(max_iters):
            if len(current) >= max_peaks:
                break
            proposed = propose(edge, current)
            if len(proposed) == 0:
                break
            room = max_peaks - len(current)
            addition = _tallest_peaks(proposed, room)
            trial = merge_peak_sets(current, addition)
            trial_edge, trial_peaks, trial_rmse = _finalize_peaks(
                energy,
                beta,
                edge,
                trial,
                cons,
                polish=polish,
                energy_window=energy_window,
                fit_mask=polish_mask,
                bare_atom=bare_atom,
                anchors=anchors,
            )
            if trial_rmse + min_rmse_improvement >= rmse:
                break
            edge, current, rmse = trial_edge, trial_peaks, trial_rmse
            history.append(
                {"n_peaks": len(current), "rmse": rmse, "added": len(addition)}
            )
        return PeakGrowResult(strategy, edge, current, rmse, tuple(history))

    if strategy == "thin_seed_grow":
        step_resid = model_residual(energy, beta, step_edge, PeakSet())
        discovered = propose_peaks_from_residual(
            energy,
            step_resid,
            prominence=prominence,
            min_distance_ev=min_distance_ev,
            width_guess_ev=width_guess_ev,
            energy_window=energy_window,
            existing=None,
            min_sep_from_existing_ev=min_sep_from_existing_ev,
            min_peak_energy_ev=min_peak_energy_ev,
        )
        current = _tallest_peaks(discovered, n_thin_seed)
        edge, current, rmse = _finalize_peaks(
            energy,
            beta,
            step_edge,
            current,
            cons,
            polish=polish_each_iter,
            energy_window=energy_window,
            fit_mask=polish_mask,
            bare_atom=bare_atom,
            anchors=anchors,
        )
        history.append({"n_peaks": len(current), "rmse": rmse, "added": len(current)})
        return accept_growth_loop(edge, current, rmse, polish=polish_each_iter)

    if strategy == "post_polish_loop":
        if seed_peaks is None or len(seed_peaks) == 0:
            raise ValueError("post_polish_loop requires non-empty seed_peaks")
        edge, current, rmse = _finalize_peaks(
            energy,
            beta,
            step_edge,
            seed_peaks,
            cons,
            polish=True,
            energy_window=energy_window,
            fit_mask=polish_mask,
            bare_atom=bare_atom,
            anchors=anchors,
        )
        history.append({"n_peaks": len(current), "rmse": rmse, "added": 0})
        return accept_growth_loop(edge, current, rmse, polish=True)

    if strategy == "greedy_one":
        current = seed_peaks if seed_peaks is not None else PeakSet()
        edge = step_edge
        if len(current) > 0:
            edge, current, rmse = _finalize_peaks(
                energy,
                beta,
                step_edge,
                current,
                cons,
                polish=polish_each_iter,
                energy_window=energy_window,
                fit_mask=polish_mask,
                bare_atom=bare_atom,
                anchors=anchors,
            )
        else:
            rmse = window_rmse(energy, beta, step_edge, PeakSet(), energy_window)
        history.append({"n_peaks": len(current), "rmse": rmse, "added": 0})
        for _ in range(max_iters):
            if len(current) >= max_peaks:
                break
            proposed = propose(edge, current)
            if len(proposed) == 0:
                break
            addition = _tallest_peaks(proposed, 1)
            trial = merge_peak_sets(current, addition)
            trial_edge, trial_peaks, trial_rmse = _finalize_peaks(
                energy,
                beta,
                edge,
                trial,
                cons,
                polish=polish_each_iter,
                energy_window=energy_window,
                fit_mask=polish_mask,
                bare_atom=bare_atom,
                anchors=anchors,
            )
            if trial_rmse + min_rmse_improvement >= rmse:
                break
            edge, current, rmse = trial_edge, trial_peaks, trial_rmse
            history.append({"n_peaks": len(current), "rmse": rmse, "added": 1})
        return PeakGrowResult(strategy, edge, current, rmse, tuple(history))

    raise ValueError(f"Unknown peak-growth strategy: {strategy!r}")


def label_peaks_by_edge(peaks: PeakSet, step_edge: StepEdge) -> PeakSet:
    """Rename peaks ``L3_p*`` / ``L2_p*`` split at the L3 ionization energy."""
    if "L3" not in step_edge.steps:
        return peaks
    split = float(step_edge.steps["L3"].energy.value)
    labeled: list[Peak] = []
    n_l3 = 0
    n_l2 = 0
    for peak in peaks.sort_by_energy():
        if float(peak.energy.value) < split:
            label = f"L3_p{n_l3}"
            n_l3 += 1
        else:
            label = f"L2_p{n_l2}"
            n_l2 += 1
        labeled.append(
            Peak.from_values(
                float(peak.energy.value),
                float(peak.width.value),
                float(peak.amplitude.value),
                label=label,
                theta=float(peak.theta.value),
            )
        )
    return PeakSet(labeled)


def _peak_beta(
    energy: np.ndarray, location: float, width: float, height: float
) -> np.ndarray:
    sigma = float(sigma_from_width(width))
    sigma = max(sigma, np.finfo(float).tiny)
    d = np.asarray(energy, dtype=float) - location
    return height * np.exp(-0.5 * (d / sigma) ** 2)


def refit_peak_widths_heights(
    energy: np.ndarray,
    beta_exp: np.ndarray,
    background_beta: np.ndarray,
    peaks: PeakSet,
    *,
    window_half_width_ev: float = 3.0,
    mode: LocalRefitMode = "all",
    min_width_ev: float = MIN_PLAUSIBLE_WIDTH_EV,
) -> PeakSet:
    """Locally refit peak width/height against the residual (others fixed).

    Parameters
    ----------
    mode : {\"all\", \"degenerate\", \"none\"}
        ``all`` refits every peak; ``degenerate`` only those with width below
        ``min_width_ev``; ``none`` returns ``peaks`` unchanged.
    """
    if mode == "none":
        return peaks

    locations = np.array([float(p.energy.value) for p in peaks])
    widths = np.array([float(p.width.value) for p in peaks])
    heights = np.array([float(p.amplitude.value) for p in peaks])
    e = np.asarray(energy, dtype=float)
    y = np.asarray(beta_exp, dtype=float)
    bkg = np.asarray(background_beta, dtype=float)

    if mode == "degenerate":
        indices = np.flatnonzero(widths < min_width_ev)
    elif mode == "all":
        indices = np.arange(len(peaks))
    else:
        raise ValueError(f"Unknown local refit mode: {mode!r}")

    for idx in indices:
        other = np.delete(np.arange(len(peaks)), idx)
        other_beta = np.zeros_like(e)
        for j in other:
            other_beta = other_beta + _peak_beta(e, locations[j], widths[j], heights[j])
        residual = y - bkg - other_beta
        loc = float(locations[idx])
        win = (e >= loc - window_half_width_ev) & (e <= loc + window_half_width_ev)

        def _resid(
            x: np.ndarray,
            loc: float = loc,
            win: np.ndarray = win,
            residual: np.ndarray = residual,
        ) -> np.ndarray:
            width, height = x
            return _peak_beta(e[win], loc, width, height) - residual[win]

        x0 = np.array([1.0, max(float(residual[win].max()), 1e-8)])
        opt = least_squares(_resid, x0, bounds=([0.05, 0.0], [10.0, np.inf]))
        widths[idx], heights[idx] = opt.x

    out: list[Peak] = []
    for i, peak in enumerate(peaks):
        out.append(
            Peak.from_values(
                locations[i],
                float(widths[i]),
                float(heights[i]),
                label=peak.label or f"p{i}",
                theta=float(peak.theta.value),
            )
        )
    return PeakSet(out)


def _piecewise_bridge_box(
    step: IonizationStep,
    *,
    pivot: float,
    cons: RefineConstraints,
) -> tuple[float, float, float, float, float, float]:
    """Return erf energy/width seed and inclusive bounds.

    Energy is floored at the bare-atom jump ``pivot`` and centered on
    ``cons.step_energy_ev`` when that seed is set.
    """
    e_seed = (
        float(cons.step_energy_ev)
        if cons.step_energy_ev is not None
        else float(step.energy.value)
    )
    w_seed = (
        float(cons.step_width_ev)
        if cons.step_width_ev is not None
        else float(step.width.value)
    )
    shift_up = max(float(cons.max_step_energy_shift_ev), 0.0)
    shift_lo = cons.max_step_energy_shift_low_ev
    shift_lo = shift_up if shift_lo is None else max(float(shift_lo), 0.0)
    e_lo = max(float(pivot), e_seed - shift_lo)
    e_hi = e_seed + shift_up
    if step.energy.bounds is not None:
        bound_lo, bound_hi = step.energy.bounds
        e_lo = max(e_lo, float(bound_lo))
        e_hi = min(e_hi, float(bound_hi))
    if e_hi <= e_lo:
        e_hi = e_lo + 1e-12
    e_seed = min(max(e_seed, e_lo), e_hi)
    w_lo = float(cons.min_step_width_ev)
    w_hi = float(cons.max_step_width_ev)
    if step.width.bounds is not None:
        bound_lo, bound_hi = step.width.bounds
        w_lo = max(w_lo, float(bound_lo))
        w_hi = min(w_hi, float(bound_hi))
    if w_hi <= w_lo:
        w_hi = w_lo + 1e-12
    w_seed = min(max(w_seed, w_lo), w_hi)
    return e_seed, w_seed, e_lo, e_hi, w_lo, w_hi


def joint_polish(
    energy: np.ndarray,
    beta_exp: np.ndarray,
    step_edge: StepEdge,
    peaks: PeakSet,
    constraints: RefineConstraints | None = None,
    *,
    fit_mask: np.ndarray | None = None,
    bare_atom: np.ndarray | None = None,
    anchors: ContinuumAnchorRegions | None = None,
    freeze_step: bool = False,
    heights_only: bool = False,
    preserve_peak_order: bool = False,
    location_windows_ev: np.ndarray | None = None,
    height_lower: np.ndarray | None = None,
) -> tuple[StepEdge, PeakSet, float]:
    """Joint least-squares polish of continuum, step heights/widths, and peaks.

    Holds ionization-step energies fixed on the additive L-edge path.
    Peak locations stay fixed unless ``constraints.location_window_ev > 0``
    or per-peak ``location_windows_ev`` opens them. Soft width / gap
    penalties from ``constraints`` are appended to the residual vector.
    Per-step post-edge ``decay`` terms stay free so the continuum can keep
    distinct pre- and post-edge slopes. Supports a single K step or L3+L2.

    When ``step_edge.pieces`` is set, polynomial pieces stay fixed. The
    erf center is seeded at ``constraints.step_energy_ev`` when set
    (otherwise the current center) and may move by up to
    ``max_step_energy_shift_ev`` around that seed, floored at the
    bare-atom jump. The erf width is seeded at ``step_width_ev`` when set
    and may move between ``min_step_width_ev`` and ``max_step_width_ev``.

    When ``freeze_step`` is ``True``, the step edge is held fixed
    (including the erf bridge on piecewise-polynomial edges). When
    ``heights_only`` is ``True``, peak energies and widths stay fixed and
    only amplitudes are polished; location windows must be closed. When
    ``preserve_peak_order`` is ``True`` and locations are open, each peak
    is bounded so it cannot cross its seed neighbors, avoiding label/order
    swaps during refine.

    Parameters
    ----------
    fit_mask : numpy.ndarray or None, optional
        Boolean mask over ``energy``. Inspect-only artifact bands should be
        ``False`` so they do not pull continuum or peak parameters.
    bare_atom : numpy.ndarray or None, optional
        Bare-atom beta on ``energy``. With ``anchors``, the step continuum is
        pulled toward bare atom in far pre-/post-edge windows.
    anchors : ContinuumAnchorRegions or None, optional
        Far-edge continuum anchor windows and weights.
    freeze_step : bool, optional
        Hold the continuum / erf bridge fixed.
    heights_only : bool, optional
        Polish amplitudes only (fixed energies and widths).
    preserve_peak_order : bool, optional
        Keep seed energy ordering when locations are free.
    location_windows_ev : numpy.ndarray or None, optional
        Per-peak symmetric location windows in eV. When set, overrides the
        scalar ``constraints.location_window_ev`` for bounds; any positive
        entry opens locations.
    height_lower : numpy.ndarray or None, optional
        Per-peak hard lower bounds on amplitude. When ``None``, heights
        may go to zero. Length must equal ``len(peaks)``.
    """
    cons = constraints or RefineConstraints.unconstrained()
    n_peaks = len(peaks)
    if n_peaks == 0:
        raise ValueError("joint_polish requires at least one peak")
    per_peak_windows: np.ndarray | None = None
    if location_windows_ev is not None:
        per_peak_windows = np.asarray(location_windows_ev, dtype=float).reshape(-1)
        if per_peak_windows.size != n_peaks:
            raise ValueError("location_windows_ev must match the number of peaks")
        if np.any(per_peak_windows < 0.0):
            raise ValueError("location_windows_ev must be non-negative")
    if heights_only and (
        float(cons.location_window_ev) > 0.0
        or (per_peak_windows is not None and float(np.max(per_peak_windows)) > 0.0)
    ):
        raise ValueError("heights_only requires fixed peak locations")

    poly_pieces = step_edge.pieces
    frozen_polynomials = poly_pieces is not None
    widths0 = np.array([float(p.width.value) for p in peaks])
    heights0 = np.maximum(np.array([float(p.amplitude.value) for p in peaks]), 0.0)
    locations0 = np.array([float(p.energy.value) for p in peaks])
    if height_lower is None:
        height_lo = np.zeros(n_peaks, dtype=float)
    else:
        height_lo = np.asarray(height_lower, dtype=float).reshape(-1)
        if height_lo.size != n_peaks:
            raise ValueError("height_lower must match the number of peaks")
        if np.any(height_lo < 0.0):
            raise ValueError("height_lower must be non-negative")
        heights0 = np.maximum(heights0, height_lo)
    if preserve_peak_order and n_peaks > 1 and np.any(np.diff(locations0) < 0.0):
        raise ValueError(
            "preserve_peak_order requires peaks sorted by ascending energy"
        )
    if per_peak_windows is not None:
        open_locations = bool(np.any(per_peak_windows > 0.0)) and not heights_only
        loc_windows = per_peak_windows
    else:
        open_locations = cons.location_window_ev > 0.0 and not heights_only
        loc_windows = np.full(n_peaks, float(cons.location_window_ev))
    decays0: list[float] = []
    if heights_only or freeze_step:
        step0 = np.empty(0, dtype=float)
    elif poly_pieces is not None:
        pivot0 = float(poly_pieces[0].pivot)
        bridge_vals: list[float] = []
        for step in step_edge.steps.values():
            e_seed, w_seed, _, _, _, _ = _piecewise_bridge_box(
                step, pivot=pivot0, cons=cons
            )
            bridge_vals.extend([e_seed, w_seed])
        step0 = np.array(bridge_vals, dtype=float)
    else:
        step_vals = [
            float(step_edge.continuum.bkg.value),
            float(step_edge.continuum.slope.value),
        ]
        for step in step_edge.steps.values():
            decay0 = 0.0 if step.decay is None else float(step.decay.value)
            decays0.append(decay0)
            step_vals.extend(
                [
                    max(float(step.height.value), 0.0),
                    max(float(step.width.value), 0.1),
                ]
            )
        step_vals.extend(decays0)
        step0 = np.array(step_vals, dtype=float)
    n_step = step0.size
    if heights_only:
        x0 = heights0.copy()
    elif open_locations:
        x0 = np.concatenate([step0, locations0, widths0, heights0])
    else:
        x0 = np.concatenate([step0, widths0, heights0])

    y = np.asarray(beta_exp, dtype=float)
    e = np.asarray(energy, dtype=float)
    if fit_mask is None:
        data_mask = np.ones(e.shape, dtype=bool)
    else:
        data_mask = np.asarray(fit_mask, dtype=bool)
        if data_mask.shape != e.shape:
            raise ValueError("fit_mask must match energy shape")
        if not np.any(data_mask):
            raise ValueError("fit_mask excludes every energy point")
    ba = None if bare_atom is None else np.asarray(bare_atom, dtype=float)
    if ba is not None and ba.shape != e.shape:
        raise ValueError("bare_atom must match energy shape")
    first_step = next(iter(step_edge.steps.values()))
    reference_edge = float(first_step.energy.value)
    n_steps = len(step_edge.steps)
    width_lo = np.full(n_peaks, float(cons.min_peak_width_ev))
    if cons.width_law is not None:
        width_hi = cons.width_law.hard_caps(locations0, reference_edge)
    elif cons.max_peak_width_ev is not None:
        width_hi = np.full(n_peaks, float(cons.max_peak_width_ev))
    else:
        width_hi = 10.0 * np.maximum(widths0, width_lo) + 1e-6
    width_hi = np.maximum(width_hi, width_lo + 1e-12)
    x0_widths = np.clip(widths0, width_lo, width_hi)
    if heights_only:
        pass
    elif open_locations:
        x0[n_step : n_step + n_peaks] = locations0
        x0[n_step + n_peaks : n_step + 2 * n_peaks] = x0_widths
        x0[n_step + 2 * n_peaks :] = heights0
    else:
        x0[n_step : n_step + n_peaks] = x0_widths
        x0[n_step + n_peaks :] = heights0

    if heights_only or freeze_step:
        step_lo_arr = np.empty(0, dtype=float)
        step_hi_arr = np.empty(0, dtype=float)
    elif poly_pieces is not None:
        pivot = float(poly_pieces[0].pivot)
        step_lo = []
        step_hi = []
        for step in step_edge.steps.values():
            _, _, e_lo, e_hi, w_lo, w_hi = _piecewise_bridge_box(
                step, pivot=pivot, cons=cons
            )
            step_lo.extend([e_lo, w_lo])
            step_hi.extend([e_hi, w_hi])
        step_lo_arr = np.array(step_lo, dtype=float)
        step_hi_arr = np.array(step_hi, dtype=float)
    else:
        span_bkg = 5.0 * float(np.std(y[data_mask]))
        span_slope = 50.0 * float(np.ptp(y[data_mask]))
        decay_span = max(
            5.0e-6,
            50.0 * abs(float(step0[1])) + 1.0e-12,
            *(abs(d) for d in decays0),
        )
        slope_hi = x0[1] + span_slope
        if cons.max_continuum_slope is not None:
            slope_hi = min(slope_hi, float(cons.max_continuum_slope))
        if slope_hi <= x0[1] - span_slope:
            slope_lo = float(slope_hi) - 1e-12
        else:
            slope_lo = x0[1] - span_slope
        decay_hi = decay_span
        if cons.max_step_decay is not None:
            decay_hi = min(decay_hi, float(cons.max_step_decay))
        step_lo = [x0[0] - span_bkg, slope_lo]
        step_hi = [x0[0] + span_bkg, slope_hi]
        offset = 2
        for _ in step_edge.steps.values():
            h0 = float(x0[offset])
            step_lo.extend([0.0, float(cons.min_step_width_ev)])
            step_hi.extend(
                [
                    max(10.0 * abs(h0), 1e-12),
                    float(cons.max_step_width_ev),
                ]
            )
            offset += 2
        decay_lo = -decay_span
        if decay_hi <= decay_lo:
            decay_lo = float(decay_hi) - 1e-12
        step_lo.extend([decay_lo] * n_steps)
        step_hi.extend([decay_hi] * n_steps)
        step_lo_arr = np.array(step_lo, dtype=float)
        step_hi_arr = np.array(step_hi, dtype=float)
    height_hi = np.maximum(100.0 * np.maximum(heights0, 1e-8), 1e-3)
    height_hi = np.maximum(height_hi, height_lo + 1e-12)
    if heights_only:
        lower = height_lo.copy()
        upper = height_hi
    elif open_locations:
        loc_lo = locations0 - loc_windows
        loc_hi = locations0 + loc_windows
        if preserve_peak_order and n_peaks > 1:
            order_eps = 1e-6
            for i in range(n_peaks):
                if i > 0:
                    loc_lo[i] = max(loc_lo[i], locations0[i - 1] + order_eps)
                if i < n_peaks - 1:
                    loc_hi[i] = min(loc_hi[i], locations0[i + 1] - order_eps)
                if loc_hi[i] <= loc_lo[i]:
                    mid = float(locations0[i])
                    loc_lo[i] = mid - 1e-9
                    loc_hi[i] = mid + 1e-9
        lower = np.concatenate(
            [
                step_lo_arr,
                loc_lo,
                width_lo,
                height_lo,
            ]
        )
        upper = np.concatenate(
            [
                step_hi_arr,
                loc_hi,
                width_hi,
                height_hi,
            ]
        )
    else:
        lower = np.concatenate([step_lo_arr, width_lo, height_lo])
        upper = np.concatenate([step_hi_arr, width_hi, height_hi])
    x0 = np.minimum(np.maximum(x0, lower), upper)

    def unpack(
        x: np.ndarray,
    ) -> tuple[StepEdge, np.ndarray, np.ndarray, np.ndarray]:
        if heights_only:
            return step_edge, locations0, widths0, x
        if open_locations:
            locs = x[n_step : n_step + n_peaks]
            widths = x[n_step + n_peaks : n_step + 2 * n_peaks]
            heights = x[n_step + 2 * n_peaks :]
        else:
            locs = locations0
            widths = x[n_step : n_step + n_peaks]
            heights = x[n_step + n_peaks :]
        if freeze_step:
            return step_edge, locs, widths, heights
        if frozen_polynomials:
            n_bridge = len(step_edge.steps)
            edge = step_edge.replace_bridge(
                x[: 2 * n_bridge : 2],
                x[1 : 2 * n_bridge : 2],
            )
            return edge, locs, widths, heights
        rebuilt: dict[str, IonizationStep] = {}
        hw_off = 2
        decay_off = 2 + 2 * n_steps
        for i, (name, step) in enumerate(step_edge.steps.items()):
            decay = step.decay
            decay_vary = True if decay is None else bool(decay.vary)
            decay_name = "step." + name + ".decay" if decay is None else decay.name
            rebuilt[name] = IonizationStep(
                name=step.name,
                energy=step_edge._copy_parameter(step.energy, float(step.energy.value)),
                height=step_edge._copy_parameter(step.height, float(x[hw_off + 2 * i])),
                width=step_edge._copy_parameter(
                    step.width, float(x[hw_off + 2 * i + 1])
                ),
                decay=Parameter(
                    float(x[decay_off + i]), name=decay_name, vary=decay_vary
                ),
            )
        edge = StepEdge(
            continuum=Continuum(
                bkg=step_edge._copy_parameter(step_edge.continuum.bkg, float(x[0])),
                slope=step_edge._copy_parameter(step_edge.continuum.slope, float(x[1])),
            ),
            steps=rebuilt,
            pieces=step_edge.pieces,
        )
        return edge, locs, widths, heights

    def soft_caps_for(locs: np.ndarray) -> np.ndarray | None:
        if cons.width_law is not None:
            return cons.width_law.soft_caps(locs, reference_edge)
        if cons.soft_width_cap_ev is not None:
            return np.full(n_peaks, float(cons.soft_width_cap_ev))
        return None

    def residual(x: np.ndarray) -> np.ndarray:
        edge, locs, widths, heights = unpack(x)
        beta = edge.beta(e)
        for loc, w, h in zip(locs, widths, heights, strict=True):
            beta = beta + _peak_beta(e, float(loc), float(w), float(h))
        pieces: list[np.ndarray] = [beta[data_mask] - y[data_mask]]
        if (not frozen_polynomials) and ba is not None and anchors is not None:
            use_ba = anchors.bare_atom_mask(e)
            if np.any(use_ba):
                pieces.append(
                    float(anchors.weight_bare_atom)
                    * (edge.beta(e)[use_ba] - ba[use_ba])
                )
            if anchors.data_windows and float(anchors.weight_data) > 0.0:
                use_data = anchors.data_mask(e) & data_mask
                if np.any(use_data):
                    pieces.append(
                        float(anchors.weight_data)
                        * (edge.beta(e)[use_data] - y[use_data])
                    )
        soft = soft_caps_for(locs)
        if cons.soft_width_penalty > 0.0 and soft is not None:
            pieces.append(
                float(cons.soft_width_penalty) * np.maximum(widths - soft, 0.0)
            )
        if cons.min_peak_gap_ev > 0.0 and open_locations and n_peaks > 1:
            gaps = np.diff(np.sort(locs))
            short = np.maximum(float(cons.min_peak_gap_ev) - gaps, 0.0)
            pieces.append(10.0 * float(cons.soft_width_penalty or 1.0e-3) * short)
        return np.concatenate(pieces)

    opt = least_squares(residual, x0, bounds=(lower, upper), max_nfev=40_000)
    final_edge, final_locs, final_widths, final_heights = unpack(opt.x)
    polished = [
        Peak.from_values(
            float(final_locs[i]),
            float(final_widths[i]),
            float(final_heights[i]),
            label=peak.label or f"p{i}",
            theta=float(peak.theta.value),
        )
        for i, peak in enumerate(peaks)
    ]
    data_resid = residual(opt.x)
    n_data = int(np.count_nonzero(data_mask))
    rmse = float(np.sqrt(np.mean(data_resid[:n_data] ** 2)))
    return final_edge, PeakSet(polished), rmse


@dataclass(frozen=True)
class SpectrumFit:
    """One experimental beta trace for multi-spectrum step co-refinement.

    Parameters
    ----------
    beta : numpy.ndarray
        Experimental beta on the shared energy grid.
    fit_mask : numpy.ndarray or None, optional
        Boolean mask selecting points that enter the co-refinement residual.
    """

    beta: np.ndarray
    fit_mask: np.ndarray | None = None


def refit_peak_heights_linear(
    energy: np.ndarray,
    beta_exp: np.ndarray,
    background_beta: np.ndarray,
    peaks: PeakSet,
    *,
    fit_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Solve non-negative peak amplitudes at fixed locations and widths.

    Parameters
    ----------
    energy : numpy.ndarray
        Photon energy grid in eV.
    beta_exp : numpy.ndarray
        Target beta on ``energy``.
    background_beta : numpy.ndarray
        Continuum beta subtracted before peak fitting.
    peaks : PeakSet
        Oscillators whose ``energy`` and ``width`` stay fixed.
    fit_mask : numpy.ndarray or None, optional
        When set, restrict the least-squares system to masked points.

    Returns
    -------
    numpy.ndarray
        Fitted amplitudes in ``peaks`` order, non-negative.
    """
    e = np.asarray(energy, dtype=float)
    y = np.asarray(beta_exp, dtype=float) - np.asarray(background_beta, dtype=float)
    if fit_mask is not None:
        mask = np.asarray(fit_mask, dtype=bool)
        if mask.shape != e.shape:
            raise ValueError("fit_mask must match energy shape")
        e = e[mask]
        y = y[mask]
    n_peaks = len(peaks)
    if n_peaks == 0:
        return np.zeros(0, dtype=float)
    if e.size < n_peaks:
        raise ValueError("fit_mask leaves fewer points than peaks")
    design = np.column_stack(
        [_peak_beta(e, float(p.energy.value), float(p.width.value), 1.0) for p in peaks]
    )
    result = lsq_linear(design, y, bounds=(0.0, np.inf))
    return np.asarray(result.x, dtype=float)


def co_refine_step_bridge(
    energy: np.ndarray,
    spectra: tuple[SpectrumFit, ...],
    step_edge: StepEdge,
    peaks: PeakSet,
    constraints: RefineConstraints | None = None,
) -> tuple[StepEdge, float]:
    """Co-refine the erf bridge center and width against multiple spectra.

    Peak locations and widths stay fixed; each spectrum gets its own
    linearly refit amplitudes inside the residual. Requires a
    piecewise-polynomial ``StepEdge`` from :meth:`StepEdge.from_bare_atom`.
    Bare-atom anchor penalties are omitted so the bridge can move to
    delayed-ionization energies without being pulled back to the Henke
    jump (polynomial pieces already track bare atom away from the bridge).

    Parameters
    ----------
    energy : numpy.ndarray
        Shared photon-energy grid in eV.
    spectra : tuple of SpectrumFit
        One or more beta traces on ``energy`` with optional fit masks.
    step_edge : StepEdge
        Continuum whose erf bridge is optimized.
    peaks : PeakSet
        Shared oscillator shapes (energies and widths fixed).
    constraints : RefineConstraints or None, optional
        Bridge seed and bounds; defaults to
        :meth:`RefineConstraints.for_edge` with ``element=\"C\"`` and
        ``core=\"K\"``.

    Returns
    -------
    step_edge : StepEdge
        Continuum with updated erf center and width.
    rmse : float
        Root-mean-square combined data residual on masked points.
    """
    if len(peaks) == 0:
        raise ValueError("co_refine_step_bridge requires at least one peak")
    if len(spectra) == 0:
        raise ValueError("co_refine_step_bridge requires at least one spectrum")
    if step_edge.pieces is None:
        raise ValueError("co_refine_step_bridge requires StepEdge.pieces")
    cons = constraints or RefineConstraints.for_edge("C", "K")
    e = np.asarray(energy, dtype=float)
    locations0 = np.array([float(p.energy.value) for p in peaks])
    widths0 = np.array([float(p.width.value) for p in peaks])
    pivot0 = float(step_edge.pieces[0].pivot)
    bridge_vals: list[float] = []
    step_lo: list[float] = []
    step_hi: list[float] = []
    for step in step_edge.steps.values():
        e_seed, w_seed, e_lo, e_hi, w_lo, w_hi = _piecewise_bridge_box(
            step, pivot=pivot0, cons=cons
        )
        bridge_vals.extend([e_seed, w_seed])
        step_lo.extend([e_lo, w_lo])
        step_hi.extend([e_hi, w_hi])
    x0 = np.array(bridge_vals, dtype=float)
    lower = np.array(step_lo, dtype=float)
    upper = np.array(step_hi, dtype=float)
    x0 = np.minimum(np.maximum(x0, lower), upper)
    prepared: list[tuple[np.ndarray, np.ndarray]] = []
    for spec in spectra:
        beta = np.asarray(spec.beta, dtype=float)
        if beta.shape != e.shape:
            raise ValueError("every spectrum beta must match energy shape")
        if spec.fit_mask is None:
            mask = np.ones(e.shape, dtype=bool)
        else:
            mask = np.asarray(spec.fit_mask, dtype=bool)
            if mask.shape != e.shape:
                raise ValueError("fit_mask must match energy shape")
        if not np.any(mask):
            raise ValueError("fit_mask excludes every energy point")
        prepared.append((beta, mask))

    def peak_beta_from(
        locs: np.ndarray, widths: np.ndarray, heights: np.ndarray
    ) -> np.ndarray:
        beta = np.zeros_like(e)
        for loc, width, height in zip(locs, widths, heights, strict=True):
            beta = beta + _peak_beta(e, float(loc), float(width), float(height))
        return beta

    def residual(x: np.ndarray) -> np.ndarray:
        n_bridge = len(step_edge.steps)
        edge = step_edge.replace_bridge(
            x[: 2 * n_bridge : 2],
            x[1 : 2 * n_bridge : 2],
        )
        pieces: list[np.ndarray] = []
        for beta, mask in prepared:
            step_b = edge.beta(e)[mask]
            heights = refit_peak_heights_linear(
                e,
                beta,
                step_b,
                peaks,
                fit_mask=mask,
            )
            model = step_b + peak_beta_from(locations0, widths0, heights)[mask]
            pieces.append(model - beta[mask])
        return np.concatenate(pieces)

    opt = least_squares(residual, x0, bounds=(lower, upper), max_nfev=20_000)
    n_bridge = len(step_edge.steps)
    polished = step_edge.replace_bridge(
        opt.x[: 2 * n_bridge : 2],
        opt.x[1 : 2 * n_bridge : 2],
    )
    resid = residual(opt.x)
    n_data = sum(int(np.count_nonzero(mask)) for _, mask in prepared)
    rmse = float(np.sqrt(np.mean(resid[:n_data] ** 2)))
    return polished, rmse


def apply_shared_peak_locations(
    energy: np.ndarray,
    beta: np.ndarray,
    step_edge: StepEdge,
    locations: PeakSet,
    constraints: RefineConstraints | None = None,
    *,
    fit_mask: np.ndarray | None = None,
    bare_atom: np.ndarray | None = None,
    anchors: ContinuumAnchorRegions | None = None,
    width_guess_ev: float = 0.85,
    heights_only: bool = False,
    freeze_step: bool = False,
) -> tuple[StepEdge, PeakSet, float]:
    """Polish a spectrum using another model's peak energies.

    Copies oscillator locations from ``locations``, seeds widths and
    heights from the local residual, then jointly polishes widths and
    heights with those energies held fixed. When ``heights_only`` is
    ``True``, reference energies and widths are copied and only
    amplitudes are polished; ``freeze_step`` keeps the input continuum
    fixed (recommended for TEY transfer). On a piecewise-polynomial edge
    the erf center and width may still move under polish unless
    ``freeze_step`` is set.

    Parameters
    ----------
    energy : numpy.ndarray
        Photon energy grid in eV.
    beta : numpy.ndarray
        Experimental beta on ``energy``.
    step_edge : StepEdge
        Ionization continuum for this spectrum.
    locations : PeakSet
        Source oscillators whose energies are copied.
    constraints : RefineConstraints or None, optional
        Polish bounds. ``location_window_ev`` is forced to ``0``.
    fit_mask : numpy.ndarray or None, optional
        Boolean mask over ``energy`` for the data residual.
    bare_atom : numpy.ndarray or None, optional
        Bare-atom beta on ``energy`` for continuum anchors.
    anchors : ContinuumAnchorRegions or None, optional
        Far-edge continuum anchor windows and weights.
    width_guess_ev : float, optional
        Initial Igor 1/e-half width for copied peaks when ``heights_only``
        is ``False``.
    heights_only : bool, optional
        When ``True``, copy reference energies and widths and polish only
        amplitudes.
    freeze_step : bool, optional
        When ``True``, hold ``step_edge`` fixed during polish.

    Returns
    -------
    step_edge : StepEdge
        Polished continuum, including delayed erf bridge when ``pieces``
        is set.
    peaks : PeakSet
        Oscillators at the source energies with updated widths and heights.
    rmse : float
        Data-residual RMS from ``joint_polish``.

    Raises
    ------
    ValueError
        If ``locations`` is empty.
    """
    if len(locations) == 0:
        raise ValueError("apply_shared_peak_locations requires at least one peak")
    e = np.asarray(energy, dtype=float)
    y = np.asarray(beta, dtype=float)
    residual = y - step_edge.beta(e)
    seed = PeakSet(
        [
            Peak.from_values(
                float(peak.energy.value),
                float(peak.width.value if heights_only else width_guess_ev),
                float(max(np.interp(float(peak.energy.value), e, residual), 1e-8)),
                label=peak.label or f"p{i}",
                theta=float(peak.theta.value),
            )
            for i, peak in enumerate(locations)
        ]
    )
    cons = constraints or RefineConstraints.unconstrained()
    cons = replace(cons, location_window_ev=0.0)
    if heights_only:
        cleaned = seed
    else:
        cleaned = refit_peak_widths_heights(
            e,
            y,
            step_edge.beta(e),
            seed,
            mode=cons.local_refit,
        )
    return joint_polish(
        e,
        y,
        step_edge,
        cleaned,
        cons,
        fit_mask=fit_mask,
        bare_atom=bare_atom,
        anchors=anchors,
        freeze_step=freeze_step,
        heights_only=heights_only,
    )


def refine_to_nexafs(
    material: str,
    chemical: str | None = None,
    *,
    density: float = 1.0,
    seed: str = "buildingblock",
    constraints: RefineConstraints | None = None,
    policy: ConstructionPolicy | None = None,
) -> RefineResult:
    """Normalize to bare atom, fit step edge, refit peaks, polish, and KK delta.

    Parameters
    ----------
    material : str
        Artifact key under ``@models/optical/<material>/``.
    chemical : str or None, optional
        Stoichiometry for bare-atom normalization and kkcalc2. Required when
        ``policy`` is omitted; otherwise defaults to ``policy.chemical``.
    density : float, optional
        Bare-atom / KK density (g/cm^3). Fixed at 1 for comparable scales.
    seed : {\"buildingblock\"}
        Peak starting-point source.
    constraints : RefineConstraints, optional
        Polish / cleanup constraints. Overrides ``policy.constraints`` when
        both are set. Defaults to unconstrained MVP behavior when neither is
        provided.
    policy : ConstructionPolicy, optional
        When set, applies continuum anchors, exclude windows, and (unless
        overridden) refine constraints from the typed material policy.
    """
    if seed != "buildingblock":
        raise ValueError("Only seed='buildingblock' is supported in the MVP")
    if policy is not None:
        chem = chemical or policy.chemical
        cons = constraints if constraints is not None else policy.constraints
        anchors = policy.anchors
    else:
        if chemical is None:
            raise ValueError("chemical is required when policy is omitted")
        chem = chemical
        cons = constraints or RefineConstraints.unconstrained()
        anchors = None

    data = load_normalized_nexafs(material, chem, density=density)
    step_edge0, peaks0 = load_bb_starting_point(material)

    energy_bkg = data.energy_bkg
    beta_bkg_norm = data.beta_bkg
    energy_beta = data.energy
    beta_exp_norm = data.beta
    energy_oc = data.energy_oc
    beta_oc_norm = data.beta_oc
    delta_oc_norm = data.delta_oc
    affine = data.affine

    median_y = float(np.median(beta_bkg_norm))
    rough = (
        median_y / float(step_edge0["bkg"])
        if abs(float(step_edge0["bkg"])) > _BKG_ABS_FLOOR
        else 1.0
    )
    start_edge = StepEdge.from_ionization_json(step_edge0, scale=rough)
    fit_mask_bkg = None if policy is None else policy.energy_fit_mask(energy_bkg)
    ba_bkg = None if policy is None else data.bare_atom_on(energy_bkg, density=density)
    fitted_step = start_edge.fit_to_background(
        energy_bkg,
        beta_bkg_norm,
        bare_atom=ba_bkg,
        anchors=anchors,
        fit_mask=fit_mask_bkg,
        max_step_width_ev=cons.max_step_width_ev,
        max_continuum_slope=cons.max_continuum_slope,
        max_step_decay=cons.max_step_decay,
    )
    rmse_step = float(fitted_step.rmse)

    background = fitted_step.beta(energy_beta)
    peaks = identify_peaks(peaks0, height_scale=rough)
    if policy is not None:
        peaks = filter_peaks_by_energy(peaks, policy.min_peak_energy_ev)
    cleaned = refit_peak_widths_heights(
        energy_beta,
        beta_exp_norm,
        background,
        peaks,
        mode=cons.local_refit,
    )
    fit_mask = None if policy is None else policy.energy_fit_mask(energy_beta)
    ba = None if policy is None else data.bare_atom
    polished_step, polished_peaks, rmse_polish = joint_polish(
        energy_beta,
        beta_exp_norm,
        fitted_step,
        cleaned,
        constraints=cons,
        fit_mask=fit_mask,
        bare_atom=ba,
        anchors=anchors,
    )
    if cons.label_by_edge:
        polished_peaks = label_peaks_by_edge(polished_peaks, polished_step)

    optics = OpticalModel(
        chemical=chem,
        step_edge=polished_step,
        peaks=polished_peaks,
        material=material,
        mode="exact",
    )
    beta_model = optics.beta(energy_oc)
    delta_model = optics.delta_kk(energy_oc, density=density)
    rmse_beta = float(np.sqrt(np.mean((beta_model - beta_oc_norm) ** 2)))
    rmse_delta = float(np.sqrt(np.mean((delta_model - delta_oc_norm) ** 2)))

    return RefineResult(
        optics=optics,
        affine=affine,
        energy=energy_oc,
        beta_exp=beta_oc_norm,
        delta_exp=delta_oc_norm,
        beta_model=beta_model,
        delta_model=delta_model,
        rmse={
            "step": rmse_step,
            "polish": rmse_polish,
            "beta": rmse_beta,
            "delta": rmse_delta,
        },
        constraints=cons,
    )


def export_refine_result(material: str, result: RefineResult) -> dict[str, Path]:
    """Write refined edge, peaks, and polished model under ``bb/`` for ``material``."""
    bb_dir = Path(resolve_special_path(f"@models/optical/{material}/bb"))
    bb_dir.mkdir(parents=True, exist_ok=True)

    ionization = result.optics.step_edge.to_ionization_dict()
    ionization["rmse_beta"] = float(result.rmse["beta"])
    edge_path = bb_dir / "ionization_edge.json"
    edge_path.write_text(json.dumps(ionization, indent=2))

    peaks_out = (
        result.optics.peaks.to_frame().sort_values("location").reset_index(drop=True)
    )
    peaks_out.insert(0, "Gauss", np.arange(len(peaks_out)))
    peaks_path = bb_dir / "buildingblock.csv"
    peaks_out.to_csv(peaks_path, index=False)

    model_path = bb_dir / "polished_model.csv"
    pd.DataFrame(
        {
            "energy": result.energy,
            "beta": result.beta_model,
            "delta": result.delta_model,
        }
    ).to_csv(model_path, index=False)

    return {
        "ionization_edge": edge_path,
        "buildingblock": peaks_path,
        "polished_model": model_path,
    }


def degenerate_peak_mask(
    peaks: PeakSet, *, min_width_ev: float = MIN_PLAUSIBLE_WIDTH_EV
) -> np.ndarray:
    """Return a boolean mask of peaks whose width is below ``min_width_ev``."""
    return np.array([float(p.width.value) < min_width_ev for p in peaks], dtype=bool)
