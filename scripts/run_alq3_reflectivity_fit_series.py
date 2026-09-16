#!/usr/bin/env python3
"""Greedy misfit-driven reflectivity fit series: 0 peaks up to convergence.

Starts from the frozen density-gradient structure with **no** free peak
heights (only the five global experiment corrections vary), then repeatedly:

1. Fits the current free-peak selection with differential evolution.
2. Scores per-energy weighted RMSE of the residuals.
3. Opens the height of the not-yet-free peak nearest in energy to the worst
   energy.
4. Stops once AIC has failed to improve on its best-so-far value for
   ``--patience`` consecutive steps (a lone worse step keeps going, in case
   it is DE noise rather than a genuine complexity penalty), or every peak
   is already free. AIC (not raw chi2) is the improvement criterion so
   opening a peak must earn back its 3 extra height parameters.

Reuses the single-selection machinery in ``run_alq3_multenergy_bb_heights``
(dataset/optics construction, instrument freezing, DE driver) so this script
only adds the greedy selection loop and per-step bookkeeping. Writes one
``MultiPeakHeightFitSnapshot`` per step plus a ``fit_series.json`` summary for
the companion notebook.
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import sys
import time
import warnings
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from refloxide.data import ReflectDataset
from refloxide.model import MaterialSLD, ReflectModel
from refloxide.objective import Objective
from refnx.analysis import CurveFitter, Transform
from scipy.linalg import LinAlgWarning

from optical_model import (
    BookendedMultiPeakProfile,
    GradientStructureSnapshot,
    MultiPeakFilmComponent,
    MultiPeakHeightFitSnapshot,
    bookend_height_seeds,
    continuum_ooc,
    gaussian_ic,
    peak_unit_ooc,
)
from run_alq3_multenergy_bb_heights import (
    DE_MAXITER,
    DE_POPSIZE,
    DE_SEED,
    DE_WORKERS,
    HEIGHT_FRAC_HI,
    HEIGHT_FRAC_LO,
    MESH_CONSTANT,
    N_EXPERIMENT_CORRECTIONS,
    NUM_SLABS,
    STRUCTURE_PKL,
    apply_frozen_instrument,
    build_dataset,
    build_optics,
    freeze_structure,
    open_global_experiment_corrections,
    oxide_si_slabs,
)
from utils.helpers.io import resolve_special_path

FIT_TRANSFORM = Transform("YX4")
DEFAULT_PATIENCE = 2
CHECKPOINT_DIR = resolve_special_path("@models/checkpoints/alq3_fit_series")
STATUS_JSON = CHECKPOINT_DIR / "fit_status.json"
RUN_LOG = CHECKPOINT_DIR / "background_run.log"
SUMMARY_JSON = CHECKPOINT_DIR / "fit_series.json"


def _configure_logging() -> logging.Logger:
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    log = logging.getLogger("alq3_fit_series")
    log.handlers.clear()
    log.setLevel(logging.INFO)
    log.propagate = False
    formatter = logging.Formatter("%(asctime)s  %(message)s", "%Y-%m-%d %H:%M:%S")
    file_handler = logging.FileHandler(RUN_LOG, encoding="utf-8")
    file_handler.setFormatter(formatter)
    log.addHandler(file_handler)
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(formatter)
    log.addHandler(stream)
    return log


LOG = _configure_logging()


def _write_status(**payload: object) -> None:
    body = {"updated_utc": datetime.now(UTC).isoformat(), **payload}
    STATUS_JSON.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")


def per_energy_rmse(
    objective: Objective, dataset: ReflectDataset
) -> dict[float, float]:
    """Weighted-residual RMSE per photon energy, pooling s+p polarizations."""
    residuals = objective.residuals()
    by_energy: dict[float, list[float]] = {}
    for energy, _pol, indices in dataset.groups():
        by_energy.setdefault(float(energy), []).extend(
            residuals[indices].tolist()
        )
    return {
        energy: float(np.sqrt(np.mean(np.square(values))))
        for energy, values in by_energy.items()
    }


def nearest_unopened_peak(
    worst_energy: float,
    all_peaks: list,
    free_labels: list[str],
) -> str:
    """Label of the closest-in-energy peak not already in ``free_labels``."""
    candidates = [p for p in all_peaks if p.label not in free_labels]
    if not candidates:
        raise ValueError("no remaining peaks to open")
    best = min(candidates, key=lambda p: abs(float(p.energy.value) - worst_energy))
    return str(best.label)


@dataclass
class FitSeriesStep:
    """One greedy step: peak opened, resulting fit quality, and misfit map."""

    step: int
    added_label: str | None
    free_labels: list[str]
    chi2: float
    n_params: int
    aic: float
    is_best_aic: bool
    per_energy_rmse: dict[float, float]
    worst_energy: float
    snapshot_path: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass
class WarmStart:
    """Fitted state carried from the previous (simpler) step into the next.

    Only already-open peaks and the instrument corrections warm-start; a
    newly opened peak always begins at its DFT-seeded bookend heights so the
    greedy step probes a fresh oscillator from a neutral starting point.
    """

    heights: dict[str, tuple[float, float, float]]
    energy_offset: float
    scale_s: float
    scale_p: float
    theta_s: float
    theta_p: float


def _build_model(
    *,
    structure: GradientStructureSnapshot,
    optics,
    ooc_energy: np.ndarray,
    data_all: ReflectDataset,
    energies: np.ndarray,
    free_labels: list[str],
    warm_start: WarmStart | None = None,
) -> tuple[ReflectModel, BookendedMultiPeakProfile, Objective, list[str], list[float]]:
    e_off = float(optics.energy_offset.value)
    scale = float(optics.density_scale.value)
    all_peaks = list(optics.peaks)
    peak_labels = [p.label for p in all_peaks]
    amps = [float(p.amplitude.value) for p in all_peaks]
    free_mask = [lab in free_labels for lab in peak_labels]

    cont = continuum_ooc(optics, ooc_energy)
    peak_oocs = [
        peak_unit_ooc(p, ooc_energy, energy_offset=e_off, density_scale=scale)
        for p in all_peaks
    ]
    h_vac, h_bulk, h_si = bookend_height_seeds(
        amps,
        density_vac=structure.density_vac,
        density_bulk=structure.density_bulk,
        density_si=structure.density_si,
    )

    profile_h = BookendedMultiPeakProfile(
        continuum_ooc=cont,
        peak_oocs=peak_oocs,
        total_thick=structure.total_thick,
        surface_roughness=structure.surface_roughness,
        density_bulk=structure.density_bulk,
        density_si=structure.density_si,
        density_vac=structure.density_vac,
        height_bulk=h_bulk,
        height_si=h_si,
        height_vac=h_vac,
        peak_labels=peak_labels,
        tau_si=structure.tau_si,
        tau_vac=structure.tau_vac,
        num_slabs=NUM_SLABS,
        mesh_constant=MESH_CONSTANT,
        name="alq3_bb_heights_series",
        energy=float(structure.energy_ev),
    )
    vacuum = MaterialSLD("", 0.0, name="vacuum")(0.0, 0.0)
    oxide, substrate = oxide_si_slabs(structure)
    model = ReflectModel(vacuum | MultiPeakFilmComponent(profile_h) | oxide | substrate)
    objective = Objective(model, data_all, transform=FIT_TRANSFORM, use_weights=True)
    apply_frozen_instrument(model, structure, energies)
    freeze_structure(model, profile_h)

    for h in (*profile_h.height_vac, *profile_h.height_bulk, *profile_h.height_si):
        h.setp(vary=False)
    warm_heights = warm_start.heights if warm_start is not None else {}
    for k, free in enumerate(free_mask):
        if not free:
            continue
        label = peak_labels[k]
        seeds = (h_vac[k], h_bulk[k], h_si[k])
        starts = warm_heights.get(label, seeds)
        for h, h_seed, h_start in zip(
            (profile_h.height_vac[k], profile_h.height_bulk[k], profile_h.height_si[k]),
            seeds,
            starts,
            strict=True,
        ):
            h.setp(
                value=h_start,
                vary=True,
                bounds=(HEIGHT_FRAC_LO * h_seed, HEIGHT_FRAC_HI * h_seed),
            )
    correction_params = open_global_experiment_corrections(model, structure, energies)
    if warm_start is not None:
        offset_p, scale_s_p, scale_p_p, theta_s_p, theta_p_p = correction_params
        offset_p.value = warm_start.energy_offset
        scale_s_p.value = warm_start.scale_s
        scale_p_p.value = warm_start.scale_p
        theta_s_p.value = warm_start.theta_s
        theta_p_p.value = warm_start.theta_p
    return model, profile_h, objective, peak_labels, amps


def _capture_warm_start(
    profile: BookendedMultiPeakProfile,
    model: ReflectModel,
    peak_labels: list[str],
    free_labels: list[str],
    anchor_energy: float,
) -> WarmStart:
    heights = {
        lab: (
            float(profile.height_vac[k].value),
            float(profile.height_bulk[k].value),
            float(profile.height_si[k].value),
        )
        for k, lab in enumerate(peak_labels)
        if lab in free_labels
    }
    return WarmStart(
        heights=heights,
        energy_offset=float(model.energy_offset.value or 0.0),
        scale_s=float(model.scale_s.at(anchor_energy).value),
        scale_p=float(model.scale_p.at(anchor_energy).value),
        theta_s=float(model.theta_offset_s.at(anchor_energy).value),
        theta_p=float(model.theta_offset_p.at(anchor_energy).value),
    )


def _run_de(
    objective: Objective, *, workers: int, popsize: int, maxiter: int, seed: int
) -> None:
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            category=LinAlgWarning,
            message=r".*Parameters have no effect on Objective\.residuals.*",
        )
        CurveFitter(objective).fit(
            method="differential_evolution",
            workers=workers,
            popsize=popsize,
            maxiter=maxiter,
            polish=False,
            seed=seed,
            updating="deferred" if workers not in (1, None) else "immediate",
        )


def run_series(
    *,
    workers: int,
    popsize: int,
    maxiter: int,
    seed: int,
    patience: int,
    max_peaks: int | None,
    force: bool,
) -> list[FitSeriesStep]:
    if SUMMARY_JSON.exists() and not force:
        LOG.info("summary exists at %s (pass --force to overwrite)", SUMMARY_JSON)
        return [
            FitSeriesStep(**step)
            for step in json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))["steps"]
        ]

    LOG.info("loading structure %s", STRUCTURE_PKL)
    with STRUCTURE_PKL.open("rb") as fh:
        structure: GradientStructureSnapshot = pickle.load(fh)

    LOG.info("loading XRR data")
    data_all, energies = build_dataset()
    LOG.info("energies=%s  points=%d", energies.tolist(), len(data_all.q))

    LOG.info("building DFT BB optics")
    t0 = time.perf_counter()
    optics, ooc_energy = build_optics()
    LOG.info(
        "optics ready in %.1fs  n_peaks=%d", time.perf_counter() - t0, len(optics.peaks)
    )
    all_peaks = list(optics.peaks)
    n_peaks = len(all_peaks)
    limit = n_peaks if max_peaks is None else min(max_peaks, n_peaks)

    n_obs = len(data_all.q)
    free_labels: list[str] = []
    steps: list[FitSeriesStep] = []
    warm_start: WarmStart | None = None
    anchor_e = float(energies[0])
    best_aic: float | None = None
    best_step_idx: int | None = None
    worse_streak = 0

    for step_idx in range(limit + 1):
        added_label = free_labels[-1] if step_idx > 0 else None
        LOG.info(
            "step %d: free_labels=%s (%d/%d peaks open)",
            step_idx,
            free_labels,
            len(free_labels),
            n_peaks,
        )
        model, _profile, objective, peak_labels, amps = _build_model(
            structure=structure,
            optics=optics,
            ooc_energy=ooc_energy,
            data_all=data_all,
            energies=energies,
            free_labels=free_labels,
            warm_start=warm_start,
        )
        _run_de(objective, workers=workers, popsize=popsize, maxiter=maxiter, seed=seed)
        chi2 = float(objective.chisqr())
        warm_start = _capture_warm_start(
            _profile, model, peak_labels, free_labels, anchor_e
        )
        rmse_map = per_energy_rmse(objective, data_all)
        worst_energy = max(rmse_map, key=rmse_map.get)
        n_params = 3 * len(free_labels) + N_EXPERIMENT_CORRECTIONS
        aic = gaussian_ic(chi2, n_obs, n_params).aic
        is_best_aic = best_aic is None or aic < best_aic
        if is_best_aic:
            best_aic = aic
            best_step_idx = step_idx
            worse_streak = 0
        else:
            worse_streak += 1

        tag = f"series_step{step_idx:02d}" + (f"_{added_label}" if added_label else "")
        fit_pkl = CHECKPOINT_DIR / f"best_height_fit_{tag}.pkl"
        fit_json = CHECKPOINT_DIR / f"best_height_fit_{tag}.json"
        h_vac, h_bulk, h_si = bookend_height_seeds(
            amps,
            density_vac=structure.density_vac,
            density_bulk=structure.density_bulk,
            density_si=structure.density_si,
        )
        snap = MultiPeakHeightFitSnapshot(
            peak_labels=peak_labels,
            free_labels=list(free_labels),
            amplitudes=amps,
            height_vac=[float(h.value) for h in _profile.height_vac],
            height_bulk=[float(h.value) for h in _profile.height_bulk],
            height_si=[float(h.value) for h in _profile.height_si],
            height_vac_seed=list(h_vac),
            height_bulk_seed=list(h_bulk),
            height_si_seed=list(h_si),
            density_vac=float(structure.density_vac),
            density_bulk=float(structure.density_bulk),
            density_si=float(structure.density_si),
            chi2_initial=steps[-1].chi2 if steps else chi2,
            chi2_fit=chi2,
            chi2_fused=chi2,
            n_select=len(free_labels),
            de={
                "method": "differential_evolution",
                "workers": workers,
                "popsize": popsize,
                "maxiter": maxiter,
                "polish": False,
                "seed": seed,
                "mode": "series",
                "tag": tag,
            },
            structure_path=str(STRUCTURE_PKL),
            created_utc=datetime.now(UTC).isoformat(),
            source="run_alq3_reflectivity_fit_series",
            energy_offset=float(model.energy_offset.value or 0.0),
            scale_s=float(model.scale_s.at(anchor_e).value),
            scale_p=float(model.scale_p.at(anchor_e).value),
            theta_s=float(model.theta_offset_s.at(anchor_e).value),
            theta_p=float(model.theta_offset_p.at(anchor_e).value),
        )
        snap.save(fit_pkl, json_path=fit_json)

        step = FitSeriesStep(
            step=step_idx,
            added_label=added_label,
            free_labels=list(free_labels),
            chi2=chi2,
            n_params=n_params,
            aic=aic,
            is_best_aic=is_best_aic,
            per_energy_rmse=rmse_map,
            worst_energy=worst_energy,
            snapshot_path=str(fit_pkl),
        )
        steps.append(step)
        LOG.info(
            "step %d done: chi2=%.6g  n_params=%d  aic=%.6g  best=%s  "
            "worse_streak=%d  worst_energy=%.2f eV",
            step_idx,
            chi2,
            n_params,
            aic,
            is_best_aic,
            worse_streak,
            worst_energy,
        )
        _write_status(
            state="running",
            step=step_idx,
            chi2=chi2,
            aic=aic,
            best_aic=best_aic,
            worse_streak=worse_streak,
            free_labels=free_labels,
            worst_energy=worst_energy,
        )

        if worse_streak >= patience:
            LOG.info(
                "stopping: AIC has not improved on best=%.6g (step %d) for "
                "%d consecutive steps (patience=%d)",
                best_aic,
                best_step_idx,
                worse_streak,
                patience,
            )
            break
        if len(free_labels) >= n_peaks:
            LOG.info("stopping: all %d peaks open", n_peaks)
            break

        next_label = nearest_unopened_peak(worst_energy, all_peaks, free_labels)
        free_labels = [*free_labels, next_label]

    SUMMARY_JSON.write_text(
        json.dumps(
            {"steps": [s.to_dict() for s in steps], "best_step": best_step_idx},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    _write_status(
        state="done",
        n_steps=len(steps),
        final_chi2=steps[-1].chi2,
        best_step=best_step_idx,
        best_aic=best_aic,
    )
    LOG.info(
        "wrote summary %s (%d steps, best_step=%d, best_aic=%.6g)",
        SUMMARY_JSON,
        len(steps),
        best_step_idx,
        best_aic,
    )
    return steps


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Rerun even if summary exists")
    parser.add_argument("--workers", type=int, default=DE_WORKERS)
    parser.add_argument("--popsize", type=int, default=DE_POPSIZE)
    parser.add_argument("--maxiter", type=int, default=DE_MAXITER)
    parser.add_argument("--seed", type=int, default=DE_SEED)
    parser.add_argument(
        "--patience",
        type=int,
        default=DEFAULT_PATIENCE,
        help=(
            "Stop after this many consecutive steps with no AIC improvement "
            "over the best-so-far (default 2; a lone worse step keeps going "
            "in case it's DE noise)"
        ),
    )
    parser.add_argument(
        "--max-peaks",
        type=int,
        default=None,
        help="Cap the number of peaks opened (default: all)",
    )
    args = parser.parse_args(argv)
    try:
        run_series(
            workers=args.workers,
            popsize=args.popsize,
            maxiter=args.maxiter,
            seed=args.seed,
            patience=args.patience,
            max_peaks=args.max_peaks,
            force=args.force,
        )
    except Exception:
        LOG.exception("fit series failed")
        _write_status(state="failed")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
