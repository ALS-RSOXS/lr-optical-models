"""Information-criterion selection of resonant peak count (AIC / BIC).

Merges grow-path, forward selection, RSS-greedy backward elimination, and
overlap-ordered elimination. Every visited model is scored; both AIC and BIC
optima are returned and the caller chooses which criterion selects
``PeakComplexityResult.selected``. The overlap ladder is also retained for
AIC/BIC-vs-removal diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from .construct import _fit_step_from_policy
from .edge import StepEdge
from .optics import OpticalModel
from .peak_set import Peak, PeakSet, filter_peaks_by_energy
from .policy import ConstructionPolicy
from .qant import optical_model_from_qant
from .refine import (
    NormalizedNexafs,
    RefineConstraints,
    grow_peaks_from_residual,
    joint_polish,
    label_peaks_by_edge,
    load_normalized_nexafs,
    merge_peak_sets,
    model_residual,
    propose_peaks_from_residual,
    refit_peak_widths_heights,
)

ICCriterion = Literal["aic", "bic"]
ComplexitySeed = Literal["scratch", "qant", "thin"]
_MIN_OVERLAP_GRID = 2
_MIN_OVERLAP_PEAKS = 2


@dataclass(frozen=True)
class ICScores:
    """Gaussian iid information criteria for one fitted model."""

    n_obs: int
    n_params: int
    rss: float
    sigma2: float
    aic: float
    bic: float


@dataclass(frozen=True)
class PeakComplexityCandidate:
    """One peak-count candidate on the selection path."""

    n_peaks: int
    source: str
    optics: OpticalModel
    scores: ICScores
    overlap: float | None = None


@dataclass(frozen=True)
class PeakComplexityResult:
    """Merged grow / forward / backward / overlap peak-complexity selection.

    Parameters
    ----------
    path : pandas.DataFrame
        Rows for each pooled ``n`` with RSS, AIC, BIC, winning source, and
        optional ``overlap`` when the winner came from the overlap path.
    candidates : tuple of PeakComplexityCandidate
        Pooled best-RSS model at each ``n``.
    best_aic, best_bic : PeakComplexityCandidate
        Argmin models under each criterion.
    selected : PeakComplexityCandidate
        Model chosen by ``criterion``.
    criterion : {\"aic\", \"bic\"}
        Criterion used for ``selected``.
    overlap_ladder : tuple of PeakComplexityCandidate
        Full overlap-ordered elimination sequence (richest down to one peak),
        for AIC/BIC-vs-removal diagnostics independent of pool winners.
    """

    path: pd.DataFrame
    candidates: tuple[PeakComplexityCandidate, ...]
    best_aic: PeakComplexityCandidate
    best_bic: PeakComplexityCandidate
    selected: PeakComplexityCandidate
    criterion: ICCriterion
    overlap_ladder: tuple[PeakComplexityCandidate, ...] = ()


def gaussian_ic(rss: float, n_obs: int, n_params: int) -> ICScores:
    """Score a Gaussian iid residual model with AIC and BIC.

    Parameters
    ----------
    rss : float
        Residual sum of squares on the fit mask.
    n_obs : int
        Number of observations in the mask (``n``).
    n_params : int
        Number of free parameters (``k``).

    Returns
    -------
    ICScores
        ``sigma2``, AIC, and BIC (additive constants shared across models
        omitted; rankings are unchanged).
    """
    if n_obs <= 0:
        raise ValueError("n_obs must be positive")
    if n_params < 0:
        raise ValueError("n_params must be non-negative")
    rss = float(max(rss, np.finfo(float).tiny))
    sigma2 = rss / float(n_obs)
    aic = float(n_obs) * float(np.log(sigma2)) + 2.0 * float(n_params)
    bic = float(n_obs) * float(np.log(sigma2)) + float(n_params) * float(np.log(n_obs))
    return ICScores(
        n_obs=int(n_obs),
        n_params=int(n_params),
        rss=float(rss),
        sigma2=float(sigma2),
        aic=aic,
        bic=bic,
    )


def count_free_parameters(
    step_edge: StepEdge,
    peaks: PeakSet,
    constraints: RefineConstraints,
) -> int:
    """Count free parameters used for AIC/BIC under joint-polish conventions.

    Continuum / step parameters with ``vary=True`` each contribute one
    unless ``step_edge.pieces`` is set, in which case polynomial
    coefficients stay frozen. The erf width still counts, and the erf
    center counts when ``constraints.max_step_energy_shift_ev > 0``.
    Each peak contributes 2 (width, height) when locations are held, or 3
    when ``constraints.location_window_ev > 0``.
    """
    k = 0
    if step_edge.pieces is None:
        if step_edge.continuum.bkg.vary:
            k += 1
        if step_edge.continuum.slope.vary:
            k += 1
        for step in step_edge.steps.values():
            if step.energy.vary:
                k += 1
            if step.height.vary:
                k += 1
            if step.width.vary:
                k += 1
            if step.decay is not None and step.decay.vary:
                k += 1
    else:
        for step in step_edge.steps.values():
            if float(constraints.max_step_energy_shift_ev) > 0.0:
                k += 1
            if step.width.vary:
                k += 1
    per_peak = 3 if float(constraints.location_window_ev) > 0.0 else 2
    k += len(peaks) * per_peak
    return int(k)


def masked_rss(
    energy: np.ndarray,
    beta: np.ndarray,
    step_edge: StepEdge,
    peaks: PeakSet,
    mask: np.ndarray,
) -> tuple[float, int]:
    """Return ``(RSS, n_obs)`` of step+peaks vs ``beta`` on ``mask``."""
    residual = model_residual(energy, beta, step_edge, peaks)[mask]
    n_obs = int(residual.size)
    if n_obs == 0:
        return float("inf"), 0
    return float(np.dot(residual, residual)), n_obs


def _relabel(peaks: PeakSet, prefix: str = "p") -> PeakSet:
    return PeakSet(
        [
            Peak.from_values(
                float(p.energy.value),
                float(p.width.value),
                float(p.amplitude.value),
                label=f"{prefix}{i}",
                theta=float(p.theta.value),
            )
            for i, p in enumerate(peaks.sort_by_energy())
        ]
    )


def _polish(
    energy: np.ndarray,
    beta: np.ndarray,
    step_edge: StepEdge,
    peaks: PeakSet,
    policy: ConstructionPolicy,
    *,
    bare_atom: np.ndarray,
) -> tuple[StepEdge, PeakSet] | None:
    if len(peaks) == 0:
        return step_edge, PeakSet()
    peaks = _relabel(peaks)
    cleaned = refit_peak_widths_heights(
        energy,
        beta,
        step_edge.beta(energy),
        peaks,
        mode=policy.constraints.local_refit,
    )
    try:
        edge, polished, _ = joint_polish(
            energy,
            beta,
            step_edge,
            cleaned,
            constraints=policy.constraints,
            fit_mask=policy.energy_fit_mask(energy),
            bare_atom=bare_atom,
            anchors=policy.anchors,
        )
    except ValueError:
        return None
    if policy.constraints.label_by_edge:
        polished = label_peaks_by_edge(polished, edge)
    return edge, polished


def _score_candidate(
    data: NormalizedNexafs,
    policy: ConstructionPolicy,
    step_edge: StepEdge,
    peaks: PeakSet,
    *,
    source: str,
    mask: np.ndarray,
    overlap: float | None = None,
) -> PeakComplexityCandidate | None:
    if len(peaks) == 0:
        return None
    rss, n_obs = masked_rss(data.energy, data.beta, step_edge, peaks, mask)
    if n_obs == 0:
        return None
    k = count_free_parameters(step_edge, peaks, policy.constraints)
    scores = gaussian_ic(rss, n_obs, k)
    optics = OpticalModel(
        chemical=data.chemical,
        step_edge=step_edge,
        peaks=peaks,
        material=data.material,
    )
    return PeakComplexityCandidate(
        n_peaks=len(peaks),
        source=source,
        optics=optics,
        scores=scores,
        overlap=overlap,
    )


def _pool_update(
    pool: dict[int, PeakComplexityCandidate],
    candidate: PeakComplexityCandidate | None,
) -> None:
    if candidate is None:
        return
    n = candidate.n_peaks
    prior = pool.get(n)
    if prior is None or candidate.scores.rss < prior.scores.rss:
        pool[n] = candidate


def _propose_additions(
    energy: np.ndarray,
    beta: np.ndarray,
    step_edge: StepEdge,
    peaks: PeakSet,
    policy: ConstructionPolicy,
    *,
    width_guess_ev: float,
) -> PeakSet:
    residual = model_residual(energy, beta, step_edge, peaks)
    return propose_peaks_from_residual(
        energy,
        residual,
        width_guess_ev=width_guess_ev,
        energy_window=policy.resonance_window,
        existing=peaks if len(peaks) else None,
        min_sep_from_existing_ev=0.4,
        min_peak_energy_ev=policy.min_peak_energy_ev,
    )


def _tallest(peaks: PeakSet, n: int) -> PeakSet:
    if n <= 0 or len(peaks) == 0:
        return PeakSet()
    ranked = sorted(peaks, key=lambda p: float(p.amplitude.value), reverse=True)
    return _relabel(PeakSet(ranked[:n]), prefix="add")


def peak_pairwise_overlap(energy: np.ndarray, peaks: PeakSet) -> np.ndarray:
    """Score each peak by total pairwise profile overlap with all others.

    Parameters
    ----------
    energy : numpy.ndarray
        Photon-energy grid (eV), length >= 2.
    peaks : PeakSet
        Oscillators to score; each profile is ``Peak.beta(energy)``.

    Returns
    -------
    numpy.ndarray
        Length ``len(peaks)``. Entry ``i`` is
        ``sum_{j != i} sum_k beta_i(E_k) beta_j(E_k) DeltaE`` with
        ``DeltaE`` the median positive grid spacing.
    """
    e = np.asarray(energy, dtype=float)
    if e.ndim != 1 or e.size < _MIN_OVERLAP_GRID:
        raise ValueError("energy must be a 1-D grid with at least 2 points")
    n = len(peaks)
    if n == 0:
        return np.zeros(0, dtype=float)
    diffs = np.diff(e)
    positive = diffs[diffs > 0.0]
    if positive.size == 0:
        raise ValueError("energy grid must be strictly increasing somewhere")
    delta_e = float(np.median(positive))
    profiles = np.stack([np.asarray(p.beta(e), dtype=float) for p in peaks], axis=0)
    grams = profiles @ profiles.T * delta_e
    totals = grams.sum(axis=1) - np.diag(grams)
    return np.asarray(totals, dtype=float)


def drop_most_overlapping_peak(
    energy: np.ndarray, peaks: PeakSet
) -> tuple[PeakSet, float]:
    """Remove the peak with largest pairwise overlap; ties break by lower energy.

    Parameters
    ----------
    energy : numpy.ndarray
        Photon-energy grid used for overlap integrals.
    peaks : PeakSet
        Current oscillators (must contain at least two peaks).

    Returns
    -------
    kept : PeakSet
        Peaks with the dropped oscillator removed (labels preserved).
    dropped_overlap : float
        Pairwise overlap score ``O_i`` of the removed peak.
    """
    if len(peaks) < _MIN_OVERLAP_PEAKS:
        raise ValueError("drop_most_overlapping_peak requires at least two peaks")
    scores = peak_pairwise_overlap(energy, peaks)
    indexed = list(enumerate(peaks))
    drop_i, _ = min(
        indexed,
        key=lambda item: (
            -float(scores[item[0]]),
            float(item[1].energy.value),
        ),
    )
    kept = PeakSet([p for i, p in enumerate(peaks) if i != drop_i])
    return kept, float(scores[drop_i])


def select_peak_complexity(
    policy: ConstructionPolicy,
    *,
    data: NormalizedNexafs | None = None,
    criterion: ICCriterion = "bic",
    max_peaks: int = 20,
    patience: int = 2,
    density: float = 1.0,
    seed: ComplexitySeed = "qant",
    width_guess_ev: float = 0.85,
) -> PeakComplexityResult:
    """Select peak count by merged grow / forward / backward / overlap IC paths.

    Parameters
    ----------
    policy : ConstructionPolicy
        Material fit policy (mask, anchors, constraints, resonance window).
    data : NormalizedNexafs or None, optional
        Preloaded normalized grids; loaded from artifacts when omitted.
    criterion : {\"aic\", \"bic\"}, optional
        Which information criterion chooses ``selected``.
    max_peaks : int, optional
        Hard cap on oscillators considered on any path.
    patience : int, optional
        Forward path stops after this many consecutive steps with no AIC or
        BIC improvement (the path up to that point is still retained).
    density : float, optional
        Bare-atom density for loading / step fit.
    seed : {\"scratch\", \"qant\", \"thin\"}, optional
        Grow-path warm start: scratch seeds, QANT table, or thin residual lobes.
    width_guess_ev : float, optional
        Initial width for residual proposals.

    Returns
    -------
    PeakComplexityResult
        Pooled path table, AIC/BIC/selected optima, and ``overlap_ladder``.
    """
    if criterion not in {"aic", "bic"}:
        raise ValueError(f"criterion must be 'aic' or 'bic', got {criterion!r}")
    nexafs = data or load_normalized_nexafs(
        policy.material, policy.chemical, density=density
    )
    step0 = _fit_step_from_policy(nexafs, policy, density=density)
    mask = policy.energy_fit_mask(nexafs.energy) & energy_fit_mask_resonance(
        nexafs.energy, policy.resonance_window
    )
    if not np.any(mask):
        raise ValueError("fit mask is empty; check policy windows")

    pool: dict[int, PeakComplexityCandidate] = {}

    # --- Forward selection ---
    edge = step0
    current = PeakSet()
    best_aic = float("inf")
    best_bic = float("inf")
    stalled = 0
    for _ in range(max_peaks):
        proposed = _propose_additions(
            nexafs.energy,
            nexafs.beta,
            edge,
            current,
            policy,
            width_guess_ev=width_guess_ev,
        )
        if len(proposed) == 0:
            break
        addition = _tallest(proposed, 1)
        trial = merge_peak_sets(current, addition)
        polished = _polish(
            nexafs.energy, nexafs.beta, edge, trial, policy, bare_atom=nexafs.bare_atom
        )
        if polished is None:
            break
        edge, peaks = polished
        current = peaks
        cand = _score_candidate(
            nexafs, policy, edge, current, source="forward", mask=mask
        )
        _pool_update(pool, cand)
        if cand is None:
            break
        improved = (
            cand.scores.aic < best_aic - 1e-12 or cand.scores.bic < best_bic - 1e-12
        )
        best_aic = min(best_aic, cand.scores.aic)
        best_bic = min(best_bic, cand.scores.bic)
        if improved:
            stalled = 0
        else:
            stalled += 1
            if stalled >= patience:
                break

    # --- Grow path ---
    seed_peaks = _seed_peaks(
        nexafs, policy, step0, seed=seed, width_guess_ev=width_guess_ev
    )
    if len(seed_peaks) > 0:
        grown = grow_peaks_from_residual(
            nexafs.energy,
            nexafs.beta,
            step0,
            strategy="post_polish_loop" if seed != "thin" else "thin_seed_grow",
            seed_peaks=seed_peaks if seed != "thin" else None,
            constraints=policy.constraints,
            energy_window=policy.resonance_window,
            max_peaks=max_peaks,
            max_iters=max_peaks,
            n_thin_seed=min(3, max_peaks),
            min_peak_energy_ev=policy.min_peak_energy_ev,
            exclude_windows=policy.exclude_windows,
            bare_atom=nexafs.bare_atom,
            anchors=policy.anchors,
        )
        # Record grow final and reconstruct intermediate by forward-merge of
        # tallest grown peaks (ordered by amplitude) for a grow ladder.
        grown_peaks = filter_peaks_by_energy(grown.peaks, policy.min_peak_energy_ev)
        ranked = sorted(
            grown_peaks,
            key=lambda p: float(p.amplitude.value),
            reverse=True,
        )
        edge_g = step0
        for n in range(1, min(len(ranked), max_peaks) + 1):
            subset = _relabel(PeakSet(ranked[:n]), prefix="grow")
            polished = _polish(
                nexafs.energy,
                nexafs.beta,
                edge_g,
                subset,
                policy,
                bare_atom=nexafs.bare_atom,
            )
            if polished is None:
                continue
            edge_g, peaks_g = polished
            _pool_update(
                pool,
                _score_candidate(
                    nexafs, policy, edge_g, peaks_g, source="grow", mask=mask
                ),
            )

    # --- Backward elimination from richest pooled model ---
    if pool:
        richest_n = max(pool)
        start = pool[richest_n]
        edge_b = start.optics.step_edge
        peaks_b = start.optics.peaks
        _pool_update(
            pool,
            _score_candidate(
                nexafs, policy, edge_b, peaks_b, source="backward", mask=mask
            ),
        )
        while len(peaks_b) > 1:
            best_drop: PeakComplexityCandidate | None = None
            best_edge = edge_b
            best_peaks = peaks_b
            for drop_i in range(len(peaks_b)):
                kept = PeakSet([p for i, p in enumerate(peaks_b) if i != drop_i])
                polished = _polish(
                    nexafs.energy,
                    nexafs.beta,
                    edge_b,
                    kept,
                    policy,
                    bare_atom=nexafs.bare_atom,
                )
                if polished is None:
                    continue
                edge_t, peaks_t = polished
                cand = _score_candidate(
                    nexafs, policy, edge_t, peaks_t, source="backward", mask=mask
                )
                if cand is None:
                    continue
                if best_drop is None or cand.scores.rss < best_drop.scores.rss:
                    best_drop = cand
                    best_edge = edge_t
                    best_peaks = peaks_t
            if best_drop is None:
                break
            _pool_update(pool, best_drop)
            edge_b = best_edge
            peaks_b = best_peaks

    # --- Overlap-ordered elimination (additive path) ---
    overlap_ladder: list[PeakComplexityCandidate] = []
    if pool:
        richest_n = max(pool)
        start_o = pool[richest_n]
        edge_o = start_o.optics.step_edge
        peaks_o = start_o.optics.peaks
        start_cand = _score_candidate(
            nexafs,
            policy,
            edge_o,
            peaks_o,
            source="overlap",
            mask=mask,
            overlap=None,
        )
        if start_cand is not None:
            overlap_ladder.append(start_cand)
            _pool_update(pool, start_cand)
        while len(peaks_o) > 1:
            kept, dropped_o = drop_most_overlapping_peak(nexafs.energy, peaks_o)
            polished = _polish(
                nexafs.energy,
                nexafs.beta,
                edge_o,
                kept,
                policy,
                bare_atom=nexafs.bare_atom,
            )
            if polished is None:
                break
            edge_o, peaks_o = polished
            cand = _score_candidate(
                nexafs,
                policy,
                edge_o,
                peaks_o,
                source="overlap",
                mask=mask,
                overlap=dropped_o,
            )
            if cand is None:
                break
            overlap_ladder.append(cand)
            _pool_update(pool, cand)

    if not pool:
        raise RuntimeError("peak complexity selection produced no candidates")

    candidates = tuple(pool[n] for n in sorted(pool))
    best_aic_c = min(candidates, key=lambda c: c.scores.aic)
    best_bic_c = min(candidates, key=lambda c: c.scores.bic)
    selected = best_aic_c if criterion == "aic" else best_bic_c
    path = pd.DataFrame(
        [
            {
                "n_peaks": c.n_peaks,
                "source": c.source,
                "rss": c.scores.rss,
                "sigma2": c.scores.sigma2,
                "n_params": c.scores.n_params,
                "n_obs": c.scores.n_obs,
                "aic": c.scores.aic,
                "bic": c.scores.bic,
                "overlap": float("nan") if c.overlap is None else float(c.overlap),
            }
            for c in candidates
        ]
    )
    return PeakComplexityResult(
        path=path,
        candidates=candidates,
        best_aic=best_aic_c,
        best_bic=best_bic_c,
        selected=selected,
        criterion=criterion,
        overlap_ladder=tuple(overlap_ladder),
    )


def energy_fit_mask_resonance(
    energy: np.ndarray, resonance_window: tuple[float, float]
) -> np.ndarray:
    """Return True inside ``resonance_window`` (inclusive)."""
    e = np.asarray(energy, dtype=float)
    lo, hi = resonance_window
    return (e >= lo) & (e <= hi)


def _seed_peaks(
    data: NormalizedNexafs,
    policy: ConstructionPolicy,
    step0: StepEdge,
    *,
    seed: ComplexitySeed,
    width_guess_ev: float,
) -> PeakSet:
    if seed == "thin":
        return PeakSet()
    if seed == "scratch":
        residual = model_residual(data.energy, data.beta, step0, PeakSet())
        floor = (
            float("-inf")
            if policy.min_peak_energy_ev is None
            else float(policy.min_peak_energy_ev)
        )
        locs = [loc for loc in policy.scratch_peak_locations_ev if loc >= floor]
        return PeakSet(
            [
                Peak.from_values(
                    loc,
                    width_guess_ev,
                    float(max(np.interp(loc, data.energy, residual), 1e-8)),
                    label=f"scratch_{i}",
                )
                for i, loc in enumerate(locs[:20])
            ]
        )
    qant = optical_model_from_qant(
        data.material,
        data.chemical,
        energy=data.energy,
        beta=data.beta,
        energy_window=policy.resonance_window,
        refit_density_scale=True,
    )
    return filter_peaks_by_energy(
        PeakSet(
            [
                Peak.from_values(
                    float(p.energy.value),
                    min(float(p.width.value), 3.0),
                    float(p.amplitude.value),
                    label=f"qant_{i}",
                )
                for i, p in enumerate(qant.peaks)
            ]
        ),
        policy.min_peak_energy_ev,
    )
