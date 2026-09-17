#!/usr/bin/env python3
"""Alq3 250 eV stratification: freeze substrate, expand Alq3 only, vs bookended gradient."""

from __future__ import annotations

import json
import logging
import sys
import time
import warnings
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from refloxide.data import ReflectDataset
from refloxide.model import BookendedComponent, MaterialSLD, ReflectModel
from refloxide.objective import Objective
from refloxide.pxr.energy.bookended import BookendedOrientationProfile
from refloxide.pxr.energy.ooc import OocAnchor
from refnx.analysis import CurveFitter, Transform
from scipy.linalg import LinAlgWarning

from optical_model import ConstructionPolicy
from optical_model.materials import ALQ3
from utils.helpers.io import resolve_special_path

ENERGY_FIT = 250.0
Q_MIN_FIT = 0.01
REL_ERR = 0.05
ALQ3_DENSITY = 1.5
N_SLABS_MAX = 35
FORCE_RESTART = False
ALQ3_THICK_BOUNDS = (120.0, 320.0)
ALQ3_ROUGH_BOUNDS = (0.0, 25.0)
DENSITY_BOUNDS = (0.1, 3.5)
ALQ3_DENSITY_BOUNDS = (0.5, 2.5)
OXIDE_THICK_BOUNDS = (0.0, 20.0)
OXIDE_THICK_SEED = 10.0
OXIDE_ROUGH_BOUNDS = (0.0, 15.0)
OXIDE_DENSITY_BOUNDS = (1.5, 2.65)
SI_ROUGH_BOUNDS = (0.5, 4.0)
SI_DENSITY_BOUNDS = (2.1, 2.5)
SI_DENSITY = 2.33
SCALE_BOUNDS = (0.3, 2.0)
THETA_BOUNDS = (-0.05, 0.05)
BKG_BOUNDS = (0.0, 1e-4)
TAU_BOUNDS = (1.0, 250.0)
FIT_TRANSFORM = Transform("YX4")
POL_MAP = {100.0: "s", 190.0: "p"}
GRADIENT_NUM_SLABS = 48
GRADIENT_MESH_CONSTANT = 0.1

CHECKPOINT_DIR = resolve_special_path("@models/checkpoints/alq3_density_stratification")
RUN_LOG = CHECKPOINT_DIR / "background_run.log"

policy = ConstructionPolicy.for_edge(**ALQ3)
ALQ3_FORMULA = policy.chemical
MATERIAL = policy.material
DATA_S = resolve_special_path("@data/xrr/tcta/TCTA_0_P100_XRR.dat")
DATA_P = resolve_special_path("@data/xrr/tcta/TCTA_0_P190_XRR.dat")


def _configure_logging() -> logging.Logger:
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    log = logging.getLogger("alq3_ladder")
    log.handlers.clear()
    log.setLevel(logging.INFO)
    log.propagate = False
    formatter = logging.Formatter("%(asctime)s  %(message)s", "%Y-%m-%d %H:%M:%S")
    file_handler = logging.FileHandler(RUN_LOG, encoding="utf-8")
    file_handler.setFormatter(formatter)
    log.addHandler(file_handler)
    if sys.stdout.isatty():
        stream = logging.StreamHandler(sys.stdout)
        stream.setFormatter(formatter)
        log.addHandler(stream)
    return log


LOG = _configure_logging()


@dataclass
class SlabSeed:
    thick: float
    rough: float
    density: float


@dataclass
class SlabLadderResult:
    n_slabs: int
    chi2: float
    n_params: int
    aic: float
    bic: float
    layers: list[SlabSeed]
    z: np.ndarray
    density: np.ndarray
    q: np.ndarray
    rs: np.ndarray
    rp: np.ndarray
    elapsed_s: float = 0.0


@dataclass
class FrozenStack:
    oxide_thick: float
    oxide_rough: float
    oxide_density: float
    si_rough: float
    si_density: float
    scale_s: float
    scale_p: float
    bkg: float
    theta_s: float
    theta_p: float
    alq3_thick: float
    alq3_rough: float
    alq3_density: float


@contextmanager
def suppress_inert_param_warnings():
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            category=LinAlgWarning,
            message=r".*Parameters have no effect on Objective\.residuals.*",
        )
        warnings.filterwarnings("ignore", category=LinAlgWarning, module=r"refnx(\.|$)")
        yield


def load_xrr(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, sep="\t")
    required = {"energy", "polarization", "scan", "q", "R"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path.name} missing columns: {sorted(missing)}")
    return frame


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
    pols = out["polarization"].astype(float)
    unknown = sorted(set(pols) - set(POL_MAP))
    if unknown:
        raise ValueError(f"unexpected polarization values: {unknown}")
    out["pol"] = pols.map(POL_MAP)
    return out


def load_data_250() -> ReflectDataset:
    xrr = pd.concat(
        [
            attach_pol(select_primary_scans(load_xrr(DATA_S))),
            attach_pol(select_primary_scans(load_xrr(DATA_P))),
        ],
        ignore_index=True,
    )
    parts = []
    for pol in ("s", "p"):
        sub = xrr[
            (xrr["energy"] == ENERGY_FIT)
            & (xrr["pol"] == pol)
            & (xrr["q"] >= Q_MIN_FIT)
        ].sort_values("q")
        r = sub["R"].to_numpy(dtype=float)
        parts.append(
            pd.DataFrame(
                {
                    "q": sub["q"].to_numpy(dtype=float),
                    "energy": ENERGY_FIT,
                    "pol": pol,
                    "r": r,
                    "r_err": np.maximum(REL_ERR * np.abs(r), 1e-8),
                }
            )
        )
    return ReflectDataset.from_pandas(pd.concat(parts, ignore_index=True))


def henke_unit_density_ooc(formula: str, energies: np.ndarray) -> OocAnchor:
    """Henke OOC at density=1 so bookended rho scaling matches MaterialSLD."""
    sld = MaterialSLD(formula, density=1.0, name="henke_unit")
    rows = []
    for energy in np.asarray(energies, dtype=float):
        n = sld.tensor_at(float(energy))[0, 0]
        rows.append(
            {
                "energy": float(energy),
                "n_xx": float(n.real),
                "n_ixx": float(n.imag),
                "n_zz": float(n.real),
                "n_izz": float(n.imag),
            }
        )
    return OocAnchor.from_dataframe(pd.DataFrame(rows))


def _clamp_seed(layer: SlabSeed) -> SlabSeed:
    return SlabSeed(
        thick=float(np.clip(layer.thick, 2.0, 400.0)),
        rough=float(np.clip(layer.rough, 0.0, 25.0)),
        density=float(np.clip(layer.density, DENSITY_BOUNDS[0], DENSITY_BOUNDS[1])),
    )


def equal_split_layers(
    total_thick: float, n_slabs: int, rough: float, density: float
) -> list[SlabSeed]:
    d = float(total_thick) / float(n_slabs)
    r = max(float(rough) / float(n_slabs), 2.0)
    return [
        _clamp_seed(SlabSeed(thick=d, rough=r, density=float(density)))
        for _ in range(n_slabs)
    ]


def build_alq3_stack(
    layers: list[SlabSeed],
    *,
    oxide_thick: float,
    oxide_rough: float,
    oxide_density: float,
    si_rough: float,
    si_density: float,
):
    stack = MaterialSLD("", 0.0, name="vacuum")(0.0, 0.0)
    for i, layer in enumerate(layers):
        layer = _clamp_seed(layer)
        stack = stack | MaterialSLD(
            ALQ3_FORMULA, density=float(layer.density), name=f"alq3_{i}"
        )(float(layer.thick), float(layer.rough))
    stack = stack | MaterialSLD("SiO2", density=float(oxide_density), name="oxide")(
        float(np.clip(oxide_thick, *OXIDE_THICK_BOUNDS)),
        float(np.clip(oxide_rough, *OXIDE_ROUGH_BOUNDS)),
    )
    stack = stack | MaterialSLD("Si", density=float(si_density), name="substrate")(
        0.0, float(np.clip(si_rough, *SI_ROUGH_BOUNDS))
    )
    return stack


def apply_instrument(model: ReflectModel, frozen: FrozenStack, *, vary: bool) -> None:
    model.scale_s.at(ENERGY_FIT).setp(
        value=float(np.clip(frozen.scale_s, *SCALE_BOUNDS)),
        vary=vary,
        bounds=SCALE_BOUNDS,
    )
    model.scale_p.at(ENERGY_FIT).setp(
        value=float(np.clip(frozen.scale_p, *SCALE_BOUNDS)),
        vary=vary,
        bounds=SCALE_BOUNDS,
    )
    model.bkg.at(ENERGY_FIT).setp(
        value=float(np.clip(frozen.bkg, *BKG_BOUNDS)),
        vary=vary,
        bounds=BKG_BOUNDS,
    )
    model.theta_offset_s.at(ENERGY_FIT).setp(
        value=float(np.clip(frozen.theta_s, *THETA_BOUNDS)),
        vary=vary,
        bounds=THETA_BOUNDS,
    )
    model.theta_offset_p.at(ENERGY_FIT).setp(
        value=float(np.clip(frozen.theta_p, *THETA_BOUNDS)),
        vary=vary,
        bounds=THETA_BOUNDS,
    )


def freeze_all(model: ReflectModel) -> None:
    for param in model.parameters.flattened():
        if param.constraint is None:
            param.vary = False


def configure_stage1_without_oxide_thick(model: ReflectModel) -> None:
    """Open Alq3, oxide rough/density, Si, and instrument; keep oxide thickness fixed."""
    freeze_all(model)
    film = model.structure.slab("alq3_0")
    film.thick.setp(vary=True, bounds=ALQ3_THICK_BOUNDS)
    film.rough.setp(vary=True, bounds=ALQ3_ROUGH_BOUNDS)
    film.sld.density.setp(vary=True, bounds=ALQ3_DENSITY_BOUNDS)
    oxide = model.structure.slab("oxide")
    oxide.thick.setp(vary=False)
    oxide.rough.setp(vary=True, bounds=OXIDE_ROUGH_BOUNDS)
    oxide.sld.density.setp(vary=True, bounds=OXIDE_DENSITY_BOUNDS)
    substrate = model.structure.slab("substrate")
    substrate.thick.setp(vary=False)
    substrate.rough.setp(vary=True, bounds=SI_ROUGH_BOUNDS)
    substrate.sld.density.setp(vary=True, bounds=SI_DENSITY_BOUNDS)


def configure_stage1_oxide_thick_last(model: ReflectModel) -> None:
    """Final stage-1 unlock: oxide thickness last, all other structure knobs stay free."""
    configure_stage1_without_oxide_thick(model)
    model.structure.slab("oxide").thick.setp(vary=True, bounds=OXIDE_THICK_BOUNDS)


def configure_alq3_only_ladder(model: ReflectModel, n_slabs: int) -> None:
    freeze_all(model)
    for i in range(n_slabs):
        slab = model.structure.slab(f"alq3_{i}")
        slab.thick.setp(vary=True, bounds=(2.0, 400.0))
        slab.rough.setp(vary=True, bounds=(0.0, 40.0))
        slab.sld.density.setp(vary=True, bounds=DENSITY_BOUNDS)


def bound_hit(name: str, value: float, lo: float, hi: float) -> dict | None:
    span = max(abs(hi - lo), 1.0)
    atol = max(1e-3, 1e-4 * span)
    if abs(value - lo) <= atol:
        return {"parameter": name, "value": value, "side": "lo", "lo": lo, "hi": hi}
    if abs(value - hi) <= atol:
        return {"parameter": name, "value": value, "side": "hi", "lo": lo, "hi": hi}
    return None


def report_stage1_bound_hits(frozen: FrozenStack) -> list[dict]:
    checks = [
        ("oxide_thick", frozen.oxide_thick, *OXIDE_THICK_BOUNDS),
        ("oxide_rough", frozen.oxide_rough, *OXIDE_ROUGH_BOUNDS),
        ("oxide_density", frozen.oxide_density, *OXIDE_DENSITY_BOUNDS),
        ("si_rough", frozen.si_rough, *SI_ROUGH_BOUNDS),
        ("si_density", frozen.si_density, *SI_DENSITY_BOUNDS),
        ("scale_s", frozen.scale_s, *SCALE_BOUNDS),
        ("scale_p", frozen.scale_p, *SCALE_BOUNDS),
        ("theta_s", frozen.theta_s, *THETA_BOUNDS),
        ("theta_p", frozen.theta_p, *THETA_BOUNDS),
        ("bkg", frozen.bkg, *BKG_BOUNDS),
        ("alq3_thick", frozen.alq3_thick, *ALQ3_THICK_BOUNDS),
        ("alq3_rough", frozen.alq3_rough, *ALQ3_ROUGH_BOUNDS),
        ("alq3_density", frozen.alq3_density, *ALQ3_DENSITY_BOUNDS),
    ]
    hits = []
    for item in checks:
        hit = bound_hit(*item)
        if hit is not None:
            hits.append(hit)
    return hits


def extract_alq3_layers(model: ReflectModel, n_slabs: int) -> list[SlabSeed]:
    return [
        _clamp_seed(
            SlabSeed(
                thick=float(model.structure.slab(f"alq3_{i}").thick.value),
                rough=float(model.structure.slab(f"alq3_{i}").rough.value),
                density=float(model.structure.slab(f"alq3_{i}").sld.density.value),
            )
        )
        for i in range(n_slabs)
    ]


def profile_arrays(model: ReflectModel) -> tuple[np.ndarray, np.ndarray]:
    """Return (z, density) for checkpoint plots.

    Use ``roughness=False``: refloxide's roughness-smeared density profile drops the
    semi-infinite Si substrate after a ``BookendedComponent``, which falsely makes
    gradient and slab stacks look like they disagree on oxide/Si.
    """
    z = model.structure.depth_grid(num_points=512, pad=40.0)
    dens = model.structure.named_profiles_at(z=z, roughness=False)["density"]
    return np.asarray(z, dtype=float), np.asarray(dens, dtype=float)


def reflectivity_curves(
    model: ReflectModel, data: ReflectDataset
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    q = np.linspace(float(data.q.min()), float(data.q.max()), 400)
    rr = model(q, ENERGY_FIT)
    return q, np.asarray(rr.s, dtype=float), np.asarray(rr.p, dtype=float)


def information_criteria(objective: Objective) -> tuple[float, int, float, float]:
    chi2 = float(objective.chisqr())
    n_params = len(objective.varying_parameters())
    n_pts = int(objective.npoints)
    aic = chi2 + 2.0 * n_params
    bic = chi2 + n_params * np.log(n_pts)
    return chi2, n_params, aic, bic


def fit_single_slab(data: ReflectDataset) -> tuple[FrozenStack, SlabLadderResult, list[dict]]:
    layers = [SlabSeed(thick=240.0, rough=8.0, density=ALQ3_DENSITY)]
    model = ReflectModel(
        build_alq3_stack(
            layers,
            oxide_thick=OXIDE_THICK_SEED,
            oxide_rough=5.0,
            oxide_density=2.2,
            si_rough=1.35,
            si_density=SI_DENSITY,
        )
    )
    objective = Objective(model, data, transform=FIT_TRANSFORM, use_weights=True)
    seed = FrozenStack(
        oxide_thick=OXIDE_THICK_SEED,
        oxide_rough=5.0,
        oxide_density=2.2,
        si_rough=1.35,
        si_density=SI_DENSITY,
        scale_s=1.0,
        scale_p=1.0,
        bkg=0.0,
        theta_s=0.0,
        theta_p=0.0,
        alq3_thick=240.0,
        alq3_rough=8.0,
        alq3_density=ALQ3_DENSITY,
    )

    t0 = time.perf_counter()
    with suppress_inert_param_warnings():
        LOG.info(
            "stage-1a: free Alq3/oxide-rough/oxide-density/Si/instrument; "
            "oxide_thick fixed at %.1f A",
            OXIDE_THICK_SEED,
        )
        configure_stage1_without_oxide_thick(model)
        apply_instrument(model, seed, vary=True)
        CurveFitter(objective).fit(
            method="differential_evolution",
            workers=1,
            popsize=15,
            maxiter=120,
            polish=True,
            seed=0,
        )
        LOG.info(
            "stage-1a done chi2=%.4g; unlocking oxide_thick last (cap %.1f A)",
            float(objective.chisqr()),
            OXIDE_THICK_BOUNDS[1],
        )
        configure_stage1_oxide_thick_last(model)
        apply_instrument(
            model,
            FrozenStack(
                oxide_thick=float(model.structure.slab("oxide").thick.value),
                oxide_rough=float(model.structure.slab("oxide").rough.value),
                oxide_density=float(model.structure.slab("oxide").sld.density.value),
                si_rough=float(model.structure.slab("substrate").rough.value),
                si_density=float(model.structure.slab("substrate").sld.density.value),
                scale_s=float(model.scale_s.at(ENERGY_FIT).value),
                scale_p=float(model.scale_p.at(ENERGY_FIT).value),
                bkg=float(model.bkg.at(ENERGY_FIT).value),
                theta_s=float(model.theta_offset_s.at(ENERGY_FIT).value),
                theta_p=float(model.theta_offset_p.at(ENERGY_FIT).value),
                alq3_thick=float(model.structure.slab("alq3_0").thick.value),
                alq3_rough=float(model.structure.slab("alq3_0").rough.value),
                alq3_density=float(model.structure.slab("alq3_0").sld.density.value),
            ),
            vary=True,
        )
        CurveFitter(objective).fit(method="least_squares")
    elapsed_s = float(time.perf_counter() - t0)

    film = model.structure.slab("alq3_0")
    oxide = model.structure.slab("oxide")
    substrate = model.structure.slab("substrate")
    frozen = FrozenStack(
        oxide_thick=float(oxide.thick.value),
        oxide_rough=float(oxide.rough.value),
        oxide_density=float(oxide.sld.density.value),
        si_rough=float(substrate.rough.value),
        si_density=float(substrate.sld.density.value),
        scale_s=float(model.scale_s.at(ENERGY_FIT).value),
        scale_p=float(model.scale_p.at(ENERGY_FIT).value),
        bkg=float(model.bkg.at(ENERGY_FIT).value),
        theta_s=float(model.theta_offset_s.at(ENERGY_FIT).value),
        theta_p=float(model.theta_offset_p.at(ENERGY_FIT).value),
        alq3_thick=float(film.thick.value),
        alq3_rough=float(film.rough.value),
        alq3_density=float(film.sld.density.value),
    )
    hits = report_stage1_bound_hits(frozen)
    chi2, n_params, aic, bic = information_criteria(objective)
    z, dens = profile_arrays(model)
    q, rs, rp = reflectivity_curves(model, data)
    result = SlabLadderResult(
        n_slabs=1,
        chi2=chi2,
        n_params=n_params,
        aic=aic,
        bic=bic,
        layers=extract_alq3_layers(model, 1),
        z=z,
        density=dens,
        q=q,
        rs=rs,
        rp=rp,
        elapsed_s=elapsed_s,
    )
    return frozen, result, hits


def fit_alq3_ladder_member(
    data: ReflectDataset,
    frozen: FrozenStack,
    layers: list[SlabSeed],
) -> SlabLadderResult:
    n_slabs = len(layers)
    model = ReflectModel(
        build_alq3_stack(
            layers,
            oxide_thick=frozen.oxide_thick,
            oxide_rough=frozen.oxide_rough,
            oxide_density=frozen.oxide_density,
            si_rough=frozen.si_rough,
            si_density=frozen.si_density,
        )
    )
    objective = Objective(model, data, transform=FIT_TRANSFORM, use_weights=True)
    configure_alq3_only_ladder(model, n_slabs)
    apply_instrument(model, frozen, vary=False)

    t0 = time.perf_counter()
    with suppress_inert_param_warnings():
        CurveFitter(objective).fit(method="least_squares")
    elapsed_s = float(time.perf_counter() - t0)

    chi2, n_params, aic, bic = information_criteria(objective)
    z, dens = profile_arrays(model)
    q, rs, rp = reflectivity_curves(model, data)
    return SlabLadderResult(
        n_slabs=n_slabs,
        chi2=chi2,
        n_params=n_params,
        aic=aic,
        bic=bic,
        layers=extract_alq3_layers(model, n_slabs),
        z=z,
        density=dens,
        q=q,
        rs=rs,
        rp=rp,
        elapsed_s=elapsed_s,
    )


def build_gradient_model(
    frozen: FrozenStack,
    *,
    density_vac: float,
    density_bulk: float,
    density_si_film: float,
    tau_vac: float,
    tau_si: float,
) -> ReflectModel:
    energies = np.linspace(ENERGY_FIT - 5.0, ENERGY_FIT + 5.0, 21)
    ooc = henke_unit_density_ooc(ALQ3_FORMULA, energies)
    profile = BookendedOrientationProfile(
        ooc=ooc,
        energy=ENERGY_FIT,
        total_thick=float(frozen.alq3_thick),
        surface_roughness=float(frozen.alq3_rough),
        density_bulk=float(density_bulk),
        density_si=float(density_si_film),
        density_vac=float(density_vac),
        tau_si=float(tau_si),
        tau_vac=float(tau_vac),
        alpha_bulk=0.0,
        alpha_si=0.0,
        alpha_vac=0.0,
        num_slabs=GRADIENT_NUM_SLABS,
        mesh_constant=GRADIENT_MESH_CONSTANT,
        name="alq3_gradient",
    )
    vacuum = MaterialSLD("", 0.0, name="vacuum")(0.0, 0.0)
    oxide = MaterialSLD("SiO2", density=float(frozen.oxide_density), name="oxide")(
        float(frozen.oxide_thick), float(frozen.oxide_rough)
    )
    substrate = MaterialSLD("Si", density=float(frozen.si_density), name="substrate")(
        0.0, float(frozen.si_rough)
    )
    return ReflectModel(vacuum | BookendedComponent(profile) | oxide | substrate)


def configure_gradient_fit(model: ReflectModel) -> BookendedOrientationProfile:
    freeze_all(model)
    profile = next(
        component.profile
        for component in model.structure
        if isinstance(component, BookendedComponent)
    )
    profile.total_thick.setp(vary=True, bounds=(50.0, 500.0))
    profile.surface_roughness.setp(vary=True, bounds=(0.0, 40.0))
    profile.density_bulk.setp(vary=True, bounds=DENSITY_BOUNDS)
    profile.density_vac.setp(vary=True, bounds=DENSITY_BOUNDS)
    profile.density_si.setp(vary=True, bounds=DENSITY_BOUNDS)
    profile.tau_vac.setp(vary=True, bounds=TAU_BOUNDS)
    profile.tau_si.setp(vary=True, bounds=TAU_BOUNDS)
    profile.alpha_bulk.setp(vary=False)
    profile.alpha_vac.setp(vary=False)
    profile.alpha_si.setp(vary=False)
    profile.energy_offset.setp(vary=False)
    return profile


def fit_gradient_model(
    data: ReflectDataset,
    frozen: FrozenStack,
    *,
    best_layers: list[SlabSeed] | None,
) -> dict:
    if best_layers and len(best_layers) >= 2:
        density_vac0 = float(best_layers[0].density)
        density_si0 = float(best_layers[-1].density)
        density_bulk0 = float(np.median([layer.density for layer in best_layers]))
        tau_vac0 = float(np.clip(best_layers[0].thick, *TAU_BOUNDS))
        tau_si0 = float(np.clip(best_layers[-1].thick, *TAU_BOUNDS))
    else:
        density_vac0 = min(frozen.alq3_density * 1.25, DENSITY_BOUNDS[1])
        density_bulk0 = float(frozen.alq3_density)
        density_si0 = float(frozen.alq3_density)
        tau_vac0 = 20.0
        tau_si0 = 20.0

    model = build_gradient_model(
        frozen,
        density_vac=density_vac0,
        density_bulk=density_bulk0,
        density_si_film=density_si0,
        tau_vac=tau_vac0,
        tau_si=tau_si0,
    )
    objective = Objective(model, data, transform=FIT_TRANSFORM, use_weights=True)
    profile = configure_gradient_fit(model)
    apply_instrument(model, frozen, vary=False)

    t0 = time.perf_counter()
    with suppress_inert_param_warnings():
        CurveFitter(objective).fit(method="least_squares")
    elapsed_s = float(time.perf_counter() - t0)

    chi2, n_params, aic, bic = information_criteria(objective)
    z, dens = profile_arrays(model)
    q, rs, rp = reflectivity_curves(model, data)
    return {
        "chi2": chi2,
        "n_params": n_params,
        "aic": aic,
        "bic": bic,
        "elapsed_s": elapsed_s,
        "total_thick": float(profile.total_thick.value),
        "surface_roughness": float(profile.surface_roughness.value),
        "density_bulk": float(profile.density_bulk.value),
        "density_vac": float(profile.density_vac.value),
        "density_si": float(profile.density_si.value),
        "tau_vac": float(profile.tau_vac.value),
        "tau_si": float(profile.tau_si.value),
        "surface_denser_than_bulk": float(profile.density_vac.value)
        > float(profile.density_bulk.value),
        "z": z,
        "density": dens,
        "q": q,
        "rs": rs,
        "rp": rp,
    }


def checkpoint_path(n_slabs: int) -> Path:
    return CHECKPOINT_DIR / f"n_{int(n_slabs):03d}.npz"


def save_n_checkpoint(result: SlabLadderResult) -> Path:
    path = checkpoint_path(result.n_slabs)
    np.savez_compressed(
        path,
        n_slabs=np.asarray(result.n_slabs, dtype=np.int64),
        chi2=np.asarray(result.chi2, dtype=np.float64),
        n_params=np.asarray(result.n_params, dtype=np.int64),
        aic=np.asarray(result.aic, dtype=np.float64),
        bic=np.asarray(result.bic, dtype=np.float64),
        elapsed_s=np.asarray(result.elapsed_s, dtype=np.float64),
        thick=np.asarray([layer.thick for layer in result.layers], dtype=np.float64),
        rough=np.asarray([layer.rough for layer in result.layers], dtype=np.float64),
        density_layers=np.asarray(
            [layer.density for layer in result.layers], dtype=np.float64
        ),
        z=np.asarray(result.z, dtype=np.float64),
        density=np.asarray(result.density, dtype=np.float64),
        q=np.asarray(result.q, dtype=np.float64),
        rs=np.asarray(result.rs, dtype=np.float64),
        rp=np.asarray(result.rp, dtype=np.float64),
    )
    return path


def load_n_checkpoint(n_slabs: int) -> SlabLadderResult | None:
    path = checkpoint_path(n_slabs)
    if not path.exists():
        return None
    with np.load(path) as data:
        layers = [
            SlabSeed(
                thick=float(data["thick"][i]),
                rough=float(data["rough"][i]),
                density=float(data["density_layers"][i]),
            )
            for i in range(int(data["n_slabs"]))
        ]
        return SlabLadderResult(
            n_slabs=int(data["n_slabs"]),
            chi2=float(data["chi2"]),
            n_params=int(data["n_params"]),
            aic=float(data["aic"]),
            bic=float(data["bic"]),
            layers=layers,
            z=np.asarray(data["z"], dtype=float),
            density=np.asarray(data["density"], dtype=float),
            q=np.asarray(data["q"], dtype=float),
            rs=np.asarray(data["rs"], dtype=float),
            rp=np.asarray(data["rp"], dtype=float),
            elapsed_s=float(data["elapsed_s"]) if "elapsed_s" in data.files else 0.0,
        )


def save_gradient_checkpoint(result: dict) -> None:
    np.savez_compressed(
        CHECKPOINT_DIR / "gradient.npz",
        chi2=np.asarray(result["chi2"], dtype=np.float64),
        n_params=np.asarray(result["n_params"], dtype=np.int64),
        aic=np.asarray(result["aic"], dtype=np.float64),
        bic=np.asarray(result["bic"], dtype=np.float64),
        elapsed_s=np.asarray(result["elapsed_s"], dtype=np.float64),
        total_thick=np.asarray(result["total_thick"], dtype=np.float64),
        surface_roughness=np.asarray(result["surface_roughness"], dtype=np.float64),
        density_bulk=np.asarray(result["density_bulk"], dtype=np.float64),
        density_vac=np.asarray(result["density_vac"], dtype=np.float64),
        density_si=np.asarray(result["density_si"], dtype=np.float64),
        tau_vac=np.asarray(result["tau_vac"], dtype=np.float64),
        tau_si=np.asarray(result["tau_si"], dtype=np.float64),
        z=np.asarray(result["z"], dtype=np.float64),
        density=np.asarray(result["density"], dtype=np.float64),
        q=np.asarray(result["q"], dtype=np.float64),
        rs=np.asarray(result["rs"], dtype=np.float64),
        rp=np.asarray(result["rp"], dtype=np.float64),
    )
    scalar = {
        key: result[key]
        for key in (
            "chi2",
            "n_params",
            "aic",
            "bic",
            "elapsed_s",
            "total_thick",
            "surface_roughness",
            "density_bulk",
            "density_vac",
            "density_si",
            "tau_vac",
            "tau_si",
            "surface_denser_than_bulk",
        )
    }
    (CHECKPOINT_DIR / "gradient.json").write_text(json.dumps(scalar, indent=2) + "\n")


def append_trace(message: str) -> None:
    stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    with (CHECKPOINT_DIR / "ladder_trace.log").open("a", encoding="utf-8") as handle:
        handle.write(f"{stamp}  {message}\n")


def write_ladder_table(ladder: dict[int, SlabLadderResult]) -> pd.DataFrame:
    rows = [
        {
            "n_slabs": n,
            "chi2": ladder[n].chi2,
            "k": ladder[n].n_params,
            "AIC": ladder[n].aic,
            "BIC": ladder[n].bic,
            "Alq3_thick": sum(layer.thick for layer in ladder[n].layers),
            "elapsed_s": ladder[n].elapsed_s,
        }
        for n in sorted(ladder.keys(), reverse=True)
    ]
    table = pd.DataFrame(rows)
    table.to_csv(CHECKPOINT_DIR / "ladder_table.csv", index=False)
    return table


def format_eta(seconds: float) -> str:
    if not np.isfinite(seconds) or seconds < 0:
        return "?"
    seconds = float(seconds)
    if seconds < 60:
        return f"{seconds:.0f}s"
    if seconds < 3600:
        return f"{seconds / 60:.1f}m"
    return f"{seconds / 3600:.1f}h"


def maybe_clear_checkpoints() -> None:
    if not FORCE_RESTART:
        return
    for stale in CHECKPOINT_DIR.glob("n_*.npz"):
        stale.unlink()
    for name in (
        "ladder_table.csv",
        "best.json",
        "meta.json",
        "frozen.json",
        "gradient.json",
        "gradient.npz",
        "comparison.json",
        "single_slab.npz",
        "stage1_bound_hits.json",
    ):
        path = CHECKPOINT_DIR / name
        if path.exists():
            path.unlink()
    LOG.info("FORCE_RESTART cleared checkpoints")


def main() -> int:  # noqa: PLR0915
    LOG.info("start frozen-substrate Alq3 ladder + gradient  dir=%s", CHECKPOINT_DIR)
    maybe_clear_checkpoints()
    data = load_data_250()
    n_points = len(data.q)

    frozen_path = CHECKPOINT_DIR / "frozen.json"
    if frozen_path.exists():
        frozen = FrozenStack(**json.loads(frozen_path.read_text()))
        LOG.info("loaded frozen stack from %s", frozen_path)
    else:
        LOG.info(
            "stage-1 remediated fit: open bounds; oxide_thick varies last (cap %.1f A)",
            OXIDE_THICK_BOUNDS[1],
        )
        frozen, single, stage1_hits = fit_single_slab(data)
        frozen_path.write_text(json.dumps(asdict(frozen), indent=2) + "\n")
        (CHECKPOINT_DIR / "stage1_bound_hits.json").write_text(
            json.dumps(stage1_hits, indent=2) + "\n"
        )
        np.savez_compressed(
            CHECKPOINT_DIR / "single_slab.npz",
            chi2=np.asarray(single.chi2, dtype=np.float64),
            n_params=np.asarray(single.n_params, dtype=np.int64),
            aic=np.asarray(single.aic, dtype=np.float64),
            bic=np.asarray(single.bic, dtype=np.float64),
            elapsed_s=np.asarray(single.elapsed_s, dtype=np.float64),
            thick=np.asarray(
                [layer.thick for layer in single.layers], dtype=np.float64
            ),
            rough=np.asarray(
                [layer.rough for layer in single.layers], dtype=np.float64
            ),
            density_layers=np.asarray(
                [layer.density for layer in single.layers], dtype=np.float64
            ),
            z=np.asarray(single.z, dtype=np.float64),
            density=np.asarray(single.density, dtype=np.float64),
            q=np.asarray(single.q, dtype=np.float64),
            rs=np.asarray(single.rs, dtype=np.float64),
            rp=np.asarray(single.rp, dtype=np.float64),
        )
        LOG.info(
            "single-slab chi2=%.4g  Alq3=%.1fA  oxide=%.2fA  dens=%.3f  "
            "bound_hits=%d  (freeze corrections + oxide/Si for Alq3 ladder)",
            single.chi2,
            frozen.alq3_thick,
            frozen.oxide_thick,
            frozen.alq3_density,
            len(stage1_hits),
        )
        for hit in stage1_hits:
            LOG.warning(
                "stage-1 still on bound: %s=%g (%s of [%g, %g])",
                hit["parameter"],
                hit["value"],
                hit["side"],
                hit["lo"],
                hit["hi"],
            )
        append_trace(
            f"single_slab chi2={single.chi2:.6g} Alq3={frozen.alq3_thick:.3f}A "
            f"oxide={frozen.oxide_thick:.3f}A hits={len(stage1_hits)}"
        )

    meta = {
        "material": MATERIAL,
        "energy_ev": float(ENERGY_FIT),
        "n_points": n_points,
        "N_SLABS_MAX": int(N_SLABS_MAX),
        "protocol": (
            "remediated_bounds_oxide_thick_last_freeze_substrate_"
            "expand_alq3_vs_bookended_gradient"
        ),
        "computed_in_notebook": False,
        "runner": "scripts/run_alq3_density_ladder.py",
        "bounds": {
            "ALQ3_THICK_BOUNDS": list(ALQ3_THICK_BOUNDS),
            "ALQ3_ROUGH_BOUNDS": list(ALQ3_ROUGH_BOUNDS),
            "DENSITY_BOUNDS": list(DENSITY_BOUNDS),
            "ALQ3_DENSITY_BOUNDS": list(ALQ3_DENSITY_BOUNDS),
            "OXIDE_THICK_BOUNDS": list(OXIDE_THICK_BOUNDS),
            "OXIDE_ROUGH_BOUNDS": list(OXIDE_ROUGH_BOUNDS),
            "OXIDE_DENSITY_BOUNDS": list(OXIDE_DENSITY_BOUNDS),
            "SI_ROUGH_BOUNDS": list(SI_ROUGH_BOUNDS),
            "SI_DENSITY_BOUNDS": list(SI_DENSITY_BOUNDS),
            "SCALE_BOUNDS": list(SCALE_BOUNDS),
            "THETA_BOUNDS": list(THETA_BOUNDS),
            "BKG_BOUNDS": list(BKG_BOUNDS),
            "TAU_BOUNDS": list(TAU_BOUNDS),
        },
        "frozen": asdict(frozen),
        "transform": "YX4",
        "rel_err": float(REL_ERR),
        "updated_utc": datetime.now(UTC).isoformat(),
    }
    (CHECKPOINT_DIR / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    ladder: dict[int, SlabLadderResult] = {}
    for n_done in range(N_SLABS_MAX, 0, -1):
        loaded = load_n_checkpoint(n_done)
        if loaded is not None:
            ladder[n_done] = loaded
    pending = [n for n in range(N_SLABS_MAX, 0, -1) if n not in ladder]
    LOG.info(
        "ladder resume completed=%d/%d pending=%d (Alq3-only; substrate frozen)",
        len(ladder),
        N_SLABS_MAX,
        len(pending),
    )
    append_trace(
        f"ladder start completed={len(ladder)} pending={len(pending)} N_max={N_SLABS_MAX}"
    )

    fit_times: list[float] = []
    for step, n_target in enumerate(pending, start=1):
        layers = equal_split_layers(
            frozen.alq3_thick, n_target, frozen.alq3_rough, frozen.alq3_density
        )
        LOG.info("[%d/%d] fitting n=%d (Alq3 only)", step, len(pending), n_target)
        result = fit_alq3_ladder_member(data, frozen, layers)
        ladder[n_target] = result
        save_n_checkpoint(result)
        write_ladder_table(ladder)
        fit_times.append(result.elapsed_s)
        eta = float(np.mean(fit_times)) * (len(pending) - step)
        msg = (
            f"n={n_target:02d}  chi2={result.chi2:.4g}  "
            f"AIC={result.aic:.4g}  BIC={result.bic:.4g}  "
            f"k={result.n_params}  "
            f"Alq3={sum(layer.thick for layer in result.layers):.1f}A  "
            f"{result.elapsed_s:.1f}s  ETA {format_eta(eta)}"
        )
        LOG.info("[%d/%d] %s", step, len(pending), msg)
        append_trace(msg)

    if len(ladder) != N_SLABS_MAX:
        missing = [n for n in range(N_SLABS_MAX, 0, -1) if n not in ladder]
        raise RuntimeError(f"ladder incomplete, missing n={missing}")

    write_ladder_table(ladder)
    best_n = int(min(ladder.keys(), key=lambda n: ladder[n].bic))
    best = ladder[best_n]
    (CHECKPOINT_DIR / "best.json").write_text(
        json.dumps(
            {
                "best_n_slabs": best_n,
                "AIC": best.aic,
                "BIC": best.bic,
                "chi2": best.chi2,
                "n_params": best.n_params,
                "layers": [asdict(layer) for layer in best.layers],
            },
            indent=2,
        )
        + "\n"
    )
    LOG.info("best discrete BIC at n=%d BIC=%.4g", best_n, best.bic)

    if (CHECKPOINT_DIR / "gradient.json").exists():
        gradient = json.loads((CHECKPOINT_DIR / "gradient.json").read_text())
        LOG.info("loaded existing gradient checkpoint")
    else:
        LOG.info(
            "fitting bookended density gradient (surface denser than bulk allowed)"
        )
        gradient_full = fit_gradient_model(data, frozen, best_layers=best.layers)
        save_gradient_checkpoint(gradient_full)
        gradient = {
            key: gradient_full[key]
            for key in (
                "chi2",
                "n_params",
                "aic",
                "bic",
                "elapsed_s",
                "total_thick",
                "surface_roughness",
                "density_bulk",
                "density_vac",
                "density_si",
                "tau_vac",
                "tau_si",
                "surface_denser_than_bulk",
            )
        }
        LOG.info(
            "gradient chi2=%.4g BIC=%.4g  rho_vac=%.3f rho_bulk=%.3f rho_si=%.3f",
            gradient["chi2"],
            gradient["bic"],
            gradient["density_vac"],
            gradient["density_bulk"],
            gradient["density_si"],
        )

    comparison = {
        "best_n_slabs": best_n,
        "discrete_BIC": best.bic,
        "discrete_AIC": best.aic,
        "discrete_chi2": best.chi2,
        "gradient_BIC": gradient["bic"],
        "gradient_AIC": gradient["aic"],
        "gradient_chi2": gradient["chi2"],
        "preferred": (
            "gradient" if gradient["bic"] < best.bic else f"discrete_n={best_n}"
        ),
        "delta_BIC_gradient_minus_discrete": gradient["bic"] - best.bic,
        "surface_denser_than_bulk": gradient["surface_denser_than_bulk"],
    }
    (CHECKPOINT_DIR / "comparison.json").write_text(
        json.dumps(comparison, indent=2) + "\n"
    )
    meta["best_n_slabs"] = best_n
    meta["updated_utc"] = datetime.now(UTC).isoformat()
    (CHECKPOINT_DIR / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    LOG.info(
        "DONE preferred=%s  discrete n=%d BIC=%.4g  gradient BIC=%.4g  "
        "surface_denser=%s",
        comparison["preferred"],
        best_n,
        best.bic,
        gradient["bic"],
        gradient["surface_denser_than_bulk"],
    )
    append_trace(
        f"complete preferred={comparison['preferred']} "
        f"best_n={best_n} discrete_BIC={best.bic:.6g} "
        f"gradient_BIC={gradient['bic']:.6g}"
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        LOG.exception("ladder+gradient failed")
        raise
