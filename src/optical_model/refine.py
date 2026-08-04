"""NEXAFS identification and refinement into an OpticalModel."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.signal import find_peaks

from utils.helpers.io import read_oc, resolve_special_path

from .edge import ContinuumAnchorRegions, StepEdge
from .normalize import AffineNorm, bare_atom_beta, normalize_to_bare_atom
from .optics import OpticalModel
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
        Hard upper bound on L3/L2 erf widths during polish.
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
    max_continuum_slope: float | None = None
    max_step_decay: float | None = None
    label_by_edge: bool = False

    @classmethod
    def unconstrained(cls) -> RefineConstraints:
        """Return MVP defaults matching the original building-block-refit polish."""
        return cls()

    @classmethod
    def for_cu2o(cls) -> RefineConstraints:
        """Return Cu2O defaults with energy-dependent width caps.

        White-line (lowest-E) oscillators stay near 0.9 eV; pre-edge allowance
        grows toward ~3 eV at L3; post-edge follows a mild lifetime slope.
        Locations may move by 0.3 eV. Soft penalty discourages exceeding the
        energy-dependent schedule without a single flat 5 eV sponge.
        """
        return cls.for_cu_l_edge()

    @classmethod
    def for_cu(cls) -> RefineConstraints:
        """Return metallic Cu L-edge refine defaults (same width law as Cu2O)."""
        return cls.for_cu_l_edge()

    @classmethod
    def for_cu_l_edge(cls) -> RefineConstraints:
        """Return shared Cu L-edge metal/oxide energy-dependent width caps.

        Continuum slope and per-step decay are capped at ``0`` so connection
        regions between edges cannot rise; erf step widths stay ``<= 2`` eV
        so the continuum does not absorb resonances via oversized broadening.
        """
        return cls(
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
) -> tuple[StepEdge, PeakSet, float]:
    """Joint least-squares polish of continuum, step heights/widths, and peaks.

    Holds L-edge energies fixed. Peak locations stay fixed unless
    ``constraints.location_window_ev > 0``. Soft width / gap penalties from
    ``constraints`` are appended to the residual vector. L3/L2 post-edge
    ``decay`` terms stay free so the continuum can keep distinct pre- and
    post-edge slopes.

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
    """
    cons = constraints or RefineConstraints.unconstrained()
    if set(step_edge.steps) != {"L3", "L2"}:
        raise ValueError("joint_polish requires L3 and L2 steps")
    n_peaks = len(peaks)
    if n_peaks == 0:
        raise ValueError("joint_polish requires at least one peak")

    l3 = step_edge.steps["L3"]
    l2 = step_edge.steps["L2"]
    widths0 = np.array([float(p.width.value) for p in peaks])
    heights0 = np.maximum(np.array([float(p.amplitude.value) for p in peaks]), 0.0)
    locations0 = np.array([float(p.energy.value) for p in peaks])
    open_locations = cons.location_window_ev > 0.0
    l3_decay0 = 0.0 if l3.decay is None else float(l3.decay.value)
    l2_decay0 = 0.0 if l2.decay is None else float(l2.decay.value)

    step0 = np.array(
        [
            float(step_edge.continuum.bkg.value),
            float(step_edge.continuum.slope.value),
            max(float(l3.height.value), 0.0),
            max(float(l3.width.value), 0.1),
            max(float(l2.height.value), 0.0),
            max(float(l2.width.value), 0.1),
            l3_decay0,
            l2_decay0,
        ]
    )
    n_step = step0.size
    if open_locations:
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
    span_bkg = 5.0 * float(np.std(y[data_mask]))
    span_slope = 50.0 * float(np.ptp(y[data_mask]))
    decay_span = max(
        5.0e-6,
        50.0 * abs(float(step0[1])) + 1.0e-12,
        abs(l3_decay0),
        abs(l2_decay0),
    )
    reference_edge = float(l3.energy.value)
    width_lo = np.full(n_peaks, float(cons.min_peak_width_ev))
    if cons.width_law is not None:
        width_hi = cons.width_law.hard_caps(locations0, reference_edge)
    elif cons.max_peak_width_ev is not None:
        width_hi = np.full(n_peaks, float(cons.max_peak_width_ev))
    else:
        width_hi = 10.0 * np.maximum(widths0, width_lo) + 1e-6
    width_hi = np.maximum(width_hi, width_lo + 1e-12)
    x0_widths = np.clip(widths0, width_lo, width_hi)
    if open_locations:
        x0[n_step : n_step + n_peaks] = locations0
        x0[n_step + n_peaks : n_step + 2 * n_peaks] = x0_widths
        x0[n_step + 2 * n_peaks :] = heights0
    else:
        x0[n_step : n_step + n_peaks] = x0_widths
        x0[n_step + n_peaks :] = heights0

    step_lo = np.array(
        [
            x0[0] - span_bkg,
            x0[1] - span_slope,
            0.0,
            0.1,
            0.0,
            0.1,
            -decay_span,
            -decay_span,
        ]
    )
    slope_hi = x0[1] + span_slope
    if cons.max_continuum_slope is not None:
        slope_hi = min(slope_hi, float(cons.max_continuum_slope))
    decay_hi = decay_span
    if cons.max_step_decay is not None:
        decay_hi = min(decay_hi, float(cons.max_step_decay))
    step_hi = np.array(
        [
            x0[0] + span_bkg,
            slope_hi,
            max(10.0 * abs(x0[2]), 1e-12),
            float(cons.max_step_width_ev),
            max(10.0 * abs(x0[4]), 1e-12),
            float(cons.max_step_width_ev),
            decay_hi,
            decay_hi,
        ]
    )
    if step_hi[1] <= step_lo[1]:
        step_lo[1] = float(step_hi[1]) - 1e-12
    if decay_hi <= step_lo[6]:
        step_lo[6] = float(decay_hi) - 1e-12
        step_lo[7] = float(decay_hi) - 1e-12
    height_hi = np.maximum(10.0 * heights0, 1e-12)
    if open_locations:
        lower = np.concatenate(
            [
                step_lo,
                locations0 - cons.location_window_ev,
                width_lo,
                np.zeros(n_peaks),
            ]
        )
        upper = np.concatenate(
            [
                step_hi,
                locations0 + cons.location_window_ev,
                width_hi,
                height_hi,
            ]
        )
    else:
        lower = np.concatenate([step_lo, width_lo, np.zeros(n_peaks)])
        upper = np.concatenate([step_hi, width_hi, height_hi])
    # Project warm starts into the box (prior polish can leave decay / widths
    # outside a tightened span when the edge state changes).
    x0 = np.minimum(np.maximum(x0, lower), upper)

    def unpack(
        x: np.ndarray,
    ) -> tuple[StepEdge, np.ndarray, np.ndarray, np.ndarray]:
        bkg, slope, l3_h, l3_w, l2_h, l2_w, l3_d, l2_d = x[:n_step]
        if open_locations:
            locs = x[n_step : n_step + n_peaks]
            widths = x[n_step + n_peaks : n_step + 2 * n_peaks]
            heights = x[n_step + 2 * n_peaks :]
        else:
            locs = locations0
            widths = x[n_step : n_step + n_peaks]
            heights = x[n_step + n_peaks :]
        edge = StepEdge.from_ionization_json(
            {
                "bkg": float(bkg),
                "slope": float(slope),
                "edges": {
                    "l3": {
                        "edge_energy": float(l3.energy.value),
                        "height": float(l3_h),
                        "width": float(l3_w),
                        "decay": float(l3_d),
                    },
                    "l2": {
                        "edge_energy": float(l2.energy.value),
                        "height": float(l2_h),
                        "width": float(l2_w),
                        "decay": float(l2_d),
                    },
                },
            }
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
        if ba is not None and anchors is not None:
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
