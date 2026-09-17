#!/usr/bin/env python3
"""Multi-energy Alq3 BB height fit: full construct, subset of heights free.

Builds the DFT-cluster optical model (step KK + all Dawson peaks), freezes the
pickle density structure, and differential-evolution-fits bookend heights for
a selected peak subset together with five global experiment corrections
(``energy_offset``, linked ``scale_s`` / ``scale_p``, linked ``theta_offset_s``
/ ``theta_offset_p``). Differential evolution (``maxiter=60``) explores away
from the seed; ``polish=True`` finishes with L-BFGS-B. Writes a
``MultiPeakHeightFitSnapshot`` the notebook can reload without re-running DE.
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import sys
import time
import warnings
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from refloxide.data import ReflectDataset
from refloxide.model import BookendedComponent, MaterialSLD, ReflectModel
from refloxide.objective import Objective
from refloxide.pxr.energy.bookended import BookendedOrientationProfile
from refnx.analysis import CurveFitter, Transform
from scipy.linalg import LinAlgWarning

from optical_model import (
    BookendedMultiPeakProfile,
    ConstructionPolicy,
    GradientStructureSnapshot,
    MultiPeakFilmComponent,
    MultiPeakHeightFitSnapshot,
    NormalizedNexafs,
    OpticalModel,
    bookend_height_seeds,
    continuum_ooc,
    full_optics_ooc,
    height_fit_checkpoint_tag,
    load_ionization_step_params,
    peak_unit_ooc,
    peaks_from_dft_clusters,
    refine_peaks_staged,
    select_free_height_peaks,
    step_edge_from_ionization,
)
from optical_model.materials import ALQ3
from optical_model.normalize import bare_atom_beta
from utils.helpers.io import resolve_special_path

Q_MIN_FIT = 0.01
REL_ERR = 0.05
FIT_TRANSFORM = Transform("YX4")
POL_MAP = {100.0: "s", 190.0: "p"}
N_SELECT = 6
HEIGHT_FRAC_LO = 0.25
HEIGHT_FRAC_HI = 4.0
NUM_SLABS = 48
MESH_CONSTANT = 0.1
DE_POPSIZE = 15
DE_MAXITER = 60
DE_SEED = 0
DE_WORKERS = 8
DE_POLISH = True
MIN_SEP_EV = 0.35
MAX_DE_EV = 1.25
MIN_PEAK_AMP = 1e-6
ENERGY_OFFSET_BOUNDS = (-0.1, 0.1)
SCALE_BOUNDS = (0.5, 2.0)
THETA_BOUNDS = (-0.5, 0.5)
N_EXPERIMENT_CORRECTIONS = 5

STRUCTURE_DIR = resolve_special_path("@models/checkpoints/alq3_density_stratification")
STRUCTURE_PKL = STRUCTURE_DIR / "best_gradient_structure.pkl"
CHECKPOINT_DIR = resolve_special_path("@models/checkpoints/alq3_multenergy_bb_heights")
STATUS_JSON = CHECKPOINT_DIR / "fit_status.json"
RUN_LOG = CHECKPOINT_DIR / "background_run.log"
CANONICAL_HEIGHT_FIT_PKL = CHECKPOINT_DIR / "best_height_fit.pkl"
CANONICAL_HEIGHT_FIT_JSON = CHECKPOINT_DIR / "best_height_fit.json"

DATA_S = resolve_special_path("@data/xrr/tcta/TCTA_0_P100_XRR.dat")
DATA_P = resolve_special_path("@data/xrr/tcta/TCTA_0_P190_XRR.dat")

policy = ConstructionPolicy.for_edge(**ALQ3)
MATERIAL = policy.material
CHEMICAL = policy.chemical
EXP_DIR = resolve_special_path(f"@models/optical/{MATERIAL}/exp")


def _configure_logging() -> logging.Logger:
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    log = logging.getLogger("alq3_bb_heights")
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


def load_xrr(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t")


def select_primary_scans(frame: pd.DataFrame) -> pd.DataFrame:
    counts = (
        frame.groupby(["energy", "scan"], sort=False)
        .size()
        .reset_index(name="n")
        .sort_values(["energy", "n"], ascending=[True, False])
    )
    keep = (
        counts.groupby("energy", sort=False).first().reset_index()[["energy", "scan"]]
    )
    return frame.merge(keep, on=["energy", "scan"], how="inner")


def attach_pol(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["pol"] = out["polarization"].astype(float).map(POL_MAP)
    return out


def build_dataset() -> tuple[ReflectDataset, np.ndarray]:
    xrr = pd.concat(
        [
            attach_pol(select_primary_scans(load_xrr(DATA_S))),
            attach_pol(select_primary_scans(load_xrr(DATA_P))),
        ],
        ignore_index=True,
    )
    xrr_fit = xrr[xrr["q"] >= Q_MIN_FIT].copy()
    energies = np.array(sorted(xrr_fit["energy"].unique()), dtype=float)
    parts = []
    for energy in energies:
        for pol in ("s", "p"):
            sub = xrr_fit[
                (xrr_fit["energy"] == energy) & (xrr_fit["pol"] == pol)
            ].sort_values("q")
            if sub.empty:
                continue
            r = sub["R"].to_numpy(dtype=float)
            parts.append(
                pd.DataFrame(
                    {
                        "q": sub["q"].to_numpy(dtype=float),
                        "energy": float(energy),
                        "pol": pol,
                        "r": r,
                        "r_err": np.maximum(REL_ERR * np.abs(r), 1e-8),
                    }
                )
            )
    data_all = ReflectDataset.from_pandas(pd.concat(parts, ignore_index=True))
    return data_all, energies


def build_optics() -> tuple[OpticalModel, np.ndarray]:
    tey_policy = policy.with_anchors(policy.anchors.with_far_post((312.0, 320.0)))
    tey = pd.read_csv(EXP_DIR / "alq3_TEY_Dec2025_short.csv")
    tey_data = NormalizedNexafs.from_grids(
        material=MATERIAL,
        chemical=CHEMICAL,
        energy=tey["energy"].to_numpy(dtype=float),
        beta=tey["n_ixx"].to_numpy(dtype=float),
        delta=tey["n_xx"].to_numpy(dtype=float),
        density=1.0,
    )
    energy_grid = pd.read_csv(EXP_DIR / "Alq3_model_oc.csv")["energy"].to_numpy(
        dtype=float
    )
    ba = bare_atom_beta(CHEMICAL, energy_grid, density=1.0)
    ip_center, ip_width = load_ionization_step_params(
        EXP_DIR / "ionization_energies.csv"
    )
    k_step = step_edge_from_ionization(energy_grid, ba, ip_center, ip_width)
    dft_peaks = peaks_from_dft_clusters(EXP_DIR / "dft_clusters.csv")
    staged = refine_peaks_staged(
        tey_data.energy,
        tey_data.beta,
        k_step,
        dft_peaks,
        constraints=tey_policy.constraints,
        fit_mask=tey_policy.energy_fit_mask(tey_data.energy),
    )
    optics = OpticalModel(
        chemical=CHEMICAL,
        step_edge=staged.step_edge,
        peaks=staged.peaks,
        material=MATERIAL,
    )
    ooc_energy = energy_grid[(energy_grid >= 240.0) & (energy_grid <= 320.0)]
    return optics, ooc_energy


def apply_frozen_instrument(
    model: ReflectModel, structure: GradientStructureSnapshot, energies: np.ndarray
) -> None:
    """Seed per-energy instrument channels from the structure pickle; hold fixed."""
    model.ensure_energies([float(e) for e in energies])
    for param in model.parameters.flattened():
        if param.constraint is None:
            param.vary = False
    model.energy_offset.setp(value=0.0, vary=False)
    for energy in energies:
        e = float(energy)
        model.scale_s.at(e).setp(value=structure.scale_s, vary=False)
        model.scale_p.at(e).setp(value=structure.scale_p, vary=False)
        model.bkg.at(e).setp(value=structure.bkg, vary=False)
        model.theta_offset_s.at(e).setp(value=structure.theta_s, vary=False)
        model.theta_offset_p.at(e).setp(value=structure.theta_p, vary=False)


def open_global_experiment_corrections(
    model: ReflectModel,
    structure: GradientStructureSnapshot,
    energies: np.ndarray,
) -> list:
    """Free five global experiment corrections and link them across energies.

    Parameters
    ----------
    model : ReflectModel
        Multi-energy reflectivity model already seeded by
        :func:`apply_frozen_instrument`.
    structure : GradientStructureSnapshot
        Provides scale/theta seeds from the density stratification fit.
    energies : ndarray
        Photon energies (eV) present in the objective.

    Returns
    -------
    list
        The five free :class:`~refnx.analysis.Parameter` objects
        (``energy_offset``, linked ``scale_s``, ``scale_p``,
        ``theta_offset_s``, ``theta_offset_p``).
    """
    energy_list = [float(e) for e in energies]
    model.ensure_energies(energy_list)
    anchor = energy_list[0]
    model.energy_offset.setp(value=0.0, vary=True, bounds=ENERGY_OFFSET_BOUNDS)
    model.scale_s.at(anchor).setp(
        value=float(np.clip(structure.scale_s, *SCALE_BOUNDS)),
        vary=True,
        bounds=SCALE_BOUNDS,
    )
    model.scale_p.at(anchor).setp(
        value=float(np.clip(structure.scale_p, *SCALE_BOUNDS)),
        vary=True,
        bounds=SCALE_BOUNDS,
    )
    model.theta_offset_s.at(anchor).setp(
        value=float(np.clip(structure.theta_s, *THETA_BOUNDS)),
        vary=True,
        bounds=THETA_BOUNDS,
    )
    model.theta_offset_p.at(anchor).setp(
        value=float(np.clip(structure.theta_p, *THETA_BOUNDS)),
        vary=True,
        bounds=THETA_BOUNDS,
    )
    model.scale_s.link(anchor=anchor)
    model.scale_p.link(anchor=anchor)
    model.theta_offset_s.link(anchor=anchor)
    model.theta_offset_p.link(anchor=anchor)
    return [
        model.energy_offset,
        model.scale_s.at(anchor),
        model.scale_p.at(anchor),
        model.theta_offset_s.at(anchor),
        model.theta_offset_p.at(anchor),
    ]


def oxide_si_slabs(structure: GradientStructureSnapshot):
    oxide = MaterialSLD("SiO2", density=structure.oxide_density, name="oxide")(
        structure.oxide_thick, structure.oxide_rough
    )
    substrate = MaterialSLD("Si", density=structure.si_density, name="substrate")(
        0.0, structure.si_rough
    )
    return oxide, substrate


def freeze_structure(model: ReflectModel, profile: BookendedMultiPeakProfile) -> None:
    for name in (
        "total_thick",
        "surface_roughness",
        "tau_vac",
        "tau_si",
        "density_vac",
        "density_bulk",
        "density_si",
    ):
        getattr(profile, name).setp(vary=False)
    ox = model.structure.slab("oxide")
    si = model.structure.slab("substrate")
    ox.thick.setp(vary=False)
    ox.rough.setp(vary=False)
    ox.sld.density.setp(vary=False)
    si.thick.setp(vary=False)
    si.rough.setp(vary=False)
    si.sld.density.setp(vary=False)


def run_fit(  # noqa: PLR0915
    *,
    workers: int,
    popsize: int,
    maxiter: int,
    seed: int,
    force: bool,
    mode: str,
    n_select: int,
    labels: tuple[str, ...] | None,
    energy_slice: tuple[int, int] | None,
) -> MultiPeakHeightFitSnapshot:
    tag = None  # set after selection; used for early-exit path below
    # Placeholder paths updated once selection is known; for --force skip we
    # resolve tag first from CLI args when possible.
    if mode == "overlap":
        tag = f"overlap_n{n_select}"
    elif labels is not None:
        tag = height_fit_checkpoint_tag("slice", labels)
    elif energy_slice is not None:
        tag = height_fit_checkpoint_tag(
            "slice",
            [f"p{i}" for i in range(energy_slice[0], energy_slice[1])],
            energy_slice=energy_slice,
        )
    else:
        raise ValueError("slice mode requires --labels or --energy-slice")
    fit_pkl = CHECKPOINT_DIR / f"best_height_fit_{tag}.pkl"
    fit_json = CHECKPOINT_DIR / f"best_height_fit_{tag}.json"
    if fit_pkl.exists() and not force:
        LOG.info("checkpoint exists at %s (pass --force to overwrite)", fit_pkl)
        return MultiPeakHeightFitSnapshot.load(fit_pkl)

    _write_status(state="starting", generation=0, best_chi2=None, tag=tag)
    LOG.info("loading structure %s", STRUCTURE_PKL)
    with STRUCTURE_PKL.open("rb") as fh:
        structure: GradientStructureSnapshot = pickle.load(fh)

    LOG.info("loading XRR data")
    data_all, energies = build_dataset()
    resonant_energies = energies[energies > 280.0]
    LOG.info("energies=%s  points=%d", energies.tolist(), len(data_all.q))

    LOG.info("building DFT BB optics")
    t0 = time.perf_counter()
    optics, ooc_energy = build_optics()
    LOG.info(
        "optics ready in %.1fs  n_peaks=%d", time.perf_counter() - t0, len(optics.peaks)
    )

    dft_ooc = full_optics_ooc(optics, ooc_energy)
    vacuum = MaterialSLD("", 0.0, name="vacuum")(0.0, 0.0)
    oxide, substrate = oxide_si_slabs(structure)
    profile_dft = BookendedOrientationProfile(
        ooc=dft_ooc,
        energy=float(structure.energy_ev),
        total_thick=structure.total_thick,
        surface_roughness=structure.surface_roughness,
        density_bulk=structure.density_bulk,
        density_si=structure.density_si,
        density_vac=structure.density_vac,
        tau_si=structure.tau_si,
        tau_vac=structure.tau_vac,
        alpha_bulk=0.0,
        alpha_si=0.0,
        alpha_vac=0.0,
        num_slabs=NUM_SLABS,
        mesh_constant=MESH_CONSTANT,
        name="alq3_dft_full",
    )
    model_dft = ReflectModel(
        vacuum | BookendedComponent(profile_dft) | oxide | substrate
    )
    apply_frozen_instrument(model_dft, structure, energies)
    objective_dft = Objective(
        model_dft, data_all, transform=FIT_TRANSFORM, use_weights=True
    )
    chi2_fused = float(objective_dft.chisqr())
    LOG.info("fused full-BB chi2=%.6g", chi2_fused)

    slice_labels = labels if mode == "slice" else None
    slice_energy = energy_slice if mode == "slice" and labels is None else None
    selected = select_free_height_peaks(
        optics.peaks,
        mode=mode,
        xrr_energies=resonant_energies,
        labels=slice_labels,
        energy_slice=slice_energy,
        n_select=n_select,
        min_sep_ev=MIN_SEP_EV,
        max_de_ev=MAX_DE_EV,
        min_amplitude=MIN_PEAK_AMP,
    )
    free_labels = [p.label for p in selected]
    tag = height_fit_checkpoint_tag(mode, selected, energy_slice=slice_energy)
    fit_pkl = CHECKPOINT_DIR / f"best_height_fit_{tag}.pkl"
    fit_json = CHECKPOINT_DIR / f"best_height_fit_{tag}.json"
    LOG.info("free peaks (mode=%s tag=%s)=%s", mode, tag, free_labels)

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
        name="alq3_bb_heights",
        energy=float(structure.energy_ev),
    )
    vacuum = MaterialSLD("", 0.0, name="vacuum")(0.0, 0.0)
    oxide, substrate = oxide_si_slabs(structure)
    model_h = ReflectModel(
        vacuum | MultiPeakFilmComponent(profile_h) | oxide | substrate
    )
    objective_h = Objective(
        model_h, data_all, transform=FIT_TRANSFORM, use_weights=True
    )
    apply_frozen_instrument(model_h, structure, energies)
    freeze_structure(model_h, profile_h)

    for h in (*profile_h.height_vac, *profile_h.height_bulk, *profile_h.height_si):
        h.setp(vary=False)
    chi2_initial = float(objective_h.chisqr())
    LOG.info(
        "initial multi-peak chi2=%.6g  rel_diff_vs_fused=%.3g",
        chi2_initial,
        abs(chi2_initial - chi2_fused) / max(chi2_fused, 1.0),
    )

    for k, free in enumerate(free_mask):
        if not free:
            continue
        for h, h_seed in (
            (profile_h.height_vac[k], h_vac[k]),
            (profile_h.height_bulk[k], h_bulk[k]),
            (profile_h.height_si[k], h_si[k]),
        ):
            h.setp(vary=True, bounds=(HEIGHT_FRAC_LO * h_seed, HEIGHT_FRAC_HI * h_seed))

    correction_params = open_global_experiment_corrections(model_h, structure, energies)
    varying = [p for p in model_h.parameters.flattened() if p.vary]
    n_free = 3 * len(free_labels) + N_EXPERIMENT_CORRECTIONS
    if len(varying) != n_free:
        raise RuntimeError(
            f"expected {n_free} free params, got {[p.name for p in varying]}"
        )
    LOG.info(
        "free heights=%s  corrections=%s",
        [p.name for p in varying if p.name not in {c.name for c in correction_params}],
        [p.name for p in correction_params],
    )

    state = {"generation": 0, "best_chi2": None, "t0": time.perf_counter()}

    def _callback(xk, convergence):  # noqa: ARG001
        state["generation"] += 1
        chi2 = float(objective_h.chisqr())
        if state["best_chi2"] is None or chi2 < state["best_chi2"]:
            state["best_chi2"] = chi2
        if state["generation"] == 1 or state["generation"] % 5 == 0:
            elapsed = time.perf_counter() - state["t0"]
            LOG.info(
                "DE gen=%d  chi2=%.6g  best=%.6g  conv=%.4g  elapsed=%.0fs",
                state["generation"],
                chi2,
                state["best_chi2"],
                float(convergence),
                elapsed,
            )
            _write_status(
                state="running",
                generation=state["generation"],
                chi2=chi2,
                best_chi2=state["best_chi2"],
                convergence=float(convergence),
                elapsed_s=elapsed,
                free_labels=free_labels,
                tag=tag,
            )
        return False

    LOG.info(
        "starting differential_evolution workers=%d popsize=%d maxiter=%d "
        "polish=%s (L-BFGS-B)",
        workers,
        popsize,
        maxiter,
        DE_POLISH,
    )
    _write_status(
        state="running",
        generation=0,
        best_chi2=chi2_initial,
        free_labels=free_labels,
        tag=tag,
        n_free=n_free,
    )
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            category=LinAlgWarning,
            message=r".*Parameters have no effect on Objective\.residuals.*",
        )
        CurveFitter(objective_h).fit(
            method="differential_evolution",
            workers=workers,
            popsize=popsize,
            maxiter=maxiter,
            polish=DE_POLISH,
            seed=seed,
            updating="deferred" if workers not in (1, None) else "immediate",
            callback=_callback,
        )

    chi2_fit = float(objective_h.chisqr())
    anchor_e = float(energies[0])
    snap = MultiPeakHeightFitSnapshot(
        peak_labels=peak_labels,
        free_labels=free_labels,
        amplitudes=amps,
        height_vac=[float(h.value) for h in profile_h.height_vac],
        height_bulk=[float(h.value) for h in profile_h.height_bulk],
        height_si=[float(h.value) for h in profile_h.height_si],
        height_vac_seed=list(h_vac),
        height_bulk_seed=list(h_bulk),
        height_si_seed=list(h_si),
        density_vac=float(structure.density_vac),
        density_bulk=float(structure.density_bulk),
        density_si=float(structure.density_si),
        chi2_initial=chi2_initial,
        chi2_fit=chi2_fit,
        chi2_fused=chi2_fused,
        n_select=len(free_labels),
        de={
            "method": "differential_evolution",
            "workers": workers,
            "popsize": popsize,
            "maxiter": maxiter,
            "polish": DE_POLISH,
            "polish_method": "L-BFGS-B",
            "seed": seed,
            "mode": mode,
            "tag": tag,
            "experiment_corrections": {
                "energy_offset_bounds": list(ENERGY_OFFSET_BOUNDS),
                "scale_bounds": list(SCALE_BOUNDS),
                "theta_bounds": list(THETA_BOUNDS),
            },
        },
        structure_path=str(STRUCTURE_PKL),
        created_utc=datetime.now(UTC).isoformat(),
        energy_offset=float(model_h.energy_offset.value or 0.0),
        scale_s=float(model_h.scale_s.at(anchor_e).value),
        scale_p=float(model_h.scale_p.at(anchor_e).value),
        theta_s=float(model_h.theta_offset_s.at(anchor_e).value),
        theta_p=float(model_h.theta_offset_p.at(anchor_e).value),
    )
    snap.save(fit_pkl, json_path=fit_json)
    if free_labels == ["dft2", "dft6", "dft8"]:
        snap.save(CANONICAL_HEIGHT_FIT_PKL, json_path=CANONICAL_HEIGHT_FIT_JSON)
        LOG.info("also wrote canonical %s", CANONICAL_HEIGHT_FIT_PKL)
    LOG.info(
        "wrote %s  chi2_fit=%.6g  (initial=%.6g)  "
        "E0=%.4g  scale_s=%.4g  scale_p=%.4g  theta_s=%.4g  theta_p=%.4g",
        fit_pkl,
        chi2_fit,
        chi2_initial,
        snap.energy_offset,
        snap.scale_s,
        snap.scale_p,
        snap.theta_s,
        snap.theta_p,
    )
    _write_status(
        state="done",
        generation=state["generation"],
        best_chi2=chi2_fit,
        chi2_initial=chi2_initial,
        chi2_fused=chi2_fused,
        free_labels=free_labels,
        fit_pkl=str(fit_pkl),
        tag=tag,
        elapsed_s=time.perf_counter() - state["t0"],
        energy_offset=snap.energy_offset,
        scale_s=snap.scale_s,
        scale_p=snap.scale_p,
        theta_s=snap.theta_s,
        theta_p=snap.theta_p,
    )
    return snap


def _parse_energy_slice(text: str | None) -> tuple[int, int] | None:
    if text is None:
        return None
    left, right = text.split(":", maxsplit=1)
    return int(left), int(right)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force", action="store_true", help="Overwrite existing checkpoint"
    )
    parser.add_argument("--workers", type=int, default=DE_WORKERS)
    parser.add_argument("--popsize", type=int, default=DE_POPSIZE)
    parser.add_argument("--maxiter", type=int, default=DE_MAXITER)
    parser.add_argument("--seed", type=int, default=DE_SEED)
    parser.add_argument(
        "--mode",
        choices=("overlap", "slice"),
        default="slice",
        help="Free-peak selection (default: slice = peaks 2-7 showcase)",
    )
    parser.add_argument(
        "--n-select", type=int, default=N_SELECT, help="overlap mode count"
    )
    parser.add_argument(
        "--labels",
        type=str,
        default=None,
        help="Comma-separated peak labels for slice mode",
    )
    parser.add_argument(
        "--energy-slice",
        type=str,
        default="2:8",
        help="i0:i1 on energy-ordered peaks (default 2:8 = peaks 2-7 showcase)",
    )
    args = parser.parse_args(argv)
    labels = tuple(args.labels.split(",")) if args.labels else None
    energy_slice = (
        None if labels is not None else _parse_energy_slice(args.energy_slice)
    )
    if args.mode == "slice" and labels is None and energy_slice is None:
        parser.error("slice mode needs --labels or --energy-slice")
    try:
        run_fit(
            workers=args.workers,
            popsize=args.popsize,
            maxiter=args.maxiter,
            seed=args.seed,
            force=args.force,
            mode=args.mode,
            n_select=args.n_select,
            labels=labels,
            energy_slice=energy_slice,
        )
    except Exception:
        LOG.exception("fit failed")
        _write_status(state="failed")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
