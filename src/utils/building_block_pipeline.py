"""Experimental-to-bare-atom normalization and building-block optical-model pipeline."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

import numpy as np
import pandas as pd
from kkcalc2 import stoichiometry
from kkcalc2.models import asf_im, asp_db_im, asp_db_im_extended
from periodictable.xsf import index_of_refraction
from scipy.special import dawsn

from utils.helpers.io import (
    optical_artifact_relpath,
    read_oc,
    resolve_artifact_file,
    write_exp_csv,
    write_optical_csv,
)

_SQRT2: Final = np.sqrt(2.0)
_FWHM_FACTOR: Final = 2.0 * np.sqrt(2.0 * np.log(2.0))
_WIDTH_RULES: Final[dict[str, Callable[[np.ndarray], np.ndarray]]] = {
    "width = sigma": lambda widths: widths,
    "width = FWHM": lambda widths: widths / _FWHM_FACTOR,
    "width = 1/e half (Igor)": lambda widths: widths / _SQRT2,
}
_NORM_RULE_NAMES: Final = ("height = peak", "height = area")


@dataclass(frozen=True)
class AffineNorm:
    """Affine map from experimental beta to bare-atom beta off resonance."""

    scale: float
    shift: float


@dataclass(frozen=True)
class PeakRuleChoice:
    """Selected width and amplitude conventions for Gaussian building blocks."""

    width_rule: str
    norm_rule: str
    rmse: float


@dataclass(frozen=True)
class BuildingBlockPipelineResult:
    """Outputs from normalization, Kramers-Kronig recovery, and model assembly."""

    material: str
    element: str
    affine: AffineNorm
    peak_rules: PeakRuleChoice
    energy_model: np.ndarray
    bkg_beta: np.ndarray
    bkg_delta: np.ndarray
    beta_exp_model: np.ndarray
    delta_exp_model: np.ndarray
    beta_model: np.ndarray
    delta_model: np.ndarray
    df_beta_out: pd.DataFrame
    df_bkg_out: pd.DataFrame
    df_oc_out: pd.DataFrame
    df_bb_out: pd.DataFrame
    rule_table: pd.DataFrame


def bare_atom_beta(
    element: str,
    energy_ev: np.ndarray,
    *,
    density: float = 1.0,
) -> np.ndarray:
    """
    Compute bare-atom beta on an energy grid in eV.

    Parameters
    ----------
    element : str
        Periodic-table symbol passed to ``periodictable`` (for example ``"Cu"``).
    energy_ev : numpy.ndarray
        Photon energies in eV.
    density : float, optional
        Mass density in g/cm^3 for the bare-atom tabulation.

    Returns
    -------
    numpy.ndarray
        Bare-atom beta values aligned with ``energy_ev``.
    """
    energy_kev = np.asarray(energy_ev) * 1e-3
    n = index_of_refraction(element, density=density, energy=energy_kev)
    return -np.asarray(n.imag)


def fit_affine_beta_norm(
    energy_ev: np.ndarray,
    beta_exp: np.ndarray,
    beta_ba: np.ndarray,
    *,
    pre_cutoff: float,
    post_cutoff: float,
) -> AffineNorm:
    """
    Fit ``beta_ba ~= scale * beta_exp + shift`` using off-resonance points.

    Parameters
    ----------
    energy_ev : numpy.ndarray
        Energy grid in eV.
    beta_exp : numpy.ndarray
        Experimental beta.
    beta_ba : numpy.ndarray
        Bare-atom reference beta on the same grid.
    pre_cutoff : float
        Upper energy bound of the low-energy normalization window (eV).
    post_cutoff : float
        Lower energy bound of the high-energy normalization window (eV).

    Returns
    -------
    AffineNorm
        Fitted scale and shift.
    """
    energy = np.asarray(energy_ev)
    mask = (energy <= pre_cutoff) | (energy >= post_cutoff)
    design = np.column_stack([beta_exp[mask], np.ones(mask.sum())])
    scale, shift = np.linalg.lstsq(design, beta_ba[mask], rcond=None)[0]
    return AffineNorm(scale=float(scale), shift=float(shift))


def apply_affine_beta(beta: np.ndarray, affine: AffineNorm) -> np.ndarray:
    """Map experimental beta to the bare-atom scale using ``affine``."""
    return affine.scale * np.asarray(beta) + affine.shift


def _kk_extended(
    energy_ev: np.ndarray,
    beta: np.ndarray,
    element: str,
    *,
    density: float = 1.0,
    tolerance: float = 0.01,
    max_iter: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    stoich = stoichiometry(element)
    asp_db = asp_db_im(stoich)
    asf = asf_im.from_betas(
        energies=np.asarray(energy_ev),
        absorption=np.asarray(beta),
        stoichiometry=stoich,
        density=density,
    )
    extended = asp_db_im_extended(data_asf=asf, database=asp_db)
    kk = extended.kk_transform(
        relativistic_correction=0.0,
        tolerance=tolerance,
        max_iter=max_iter,
    )
    energies = np.asarray(kk.energies)
    return (
        energies,
        np.asarray(kk.deltas),
        np.asarray(extended.eval_betas(energies)),
    )


def kk_delta(
    energy_ev: np.ndarray,
    beta: np.ndarray,
    element: str,
    *,
    density: float = 1.0,
    tolerance: float = 0.01,
    max_iter: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Recover delta from beta with kkcalc2 on the supplied energy grid.

    Parameters
    ----------
    energy_ev : numpy.ndarray
        Photon energies in eV.
    beta : numpy.ndarray
        Absorption term beta aligned with ``energy_ev``.
    element : str
        Stoichiometry string for kkcalc2 (for example ``"Cu"``).
    density : float, optional
        Mass density in g/cm^3 passed to kkcalc2.
    tolerance : float, optional
        kkcalc2 convergence tolerance.
    max_iter : int, optional
        Maximum kkcalc2 iterations.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        ``(energies, deltas)`` from the kkcalc2 transform.
    """
    energies, deltas, _ = _kk_extended(
        energy_ev,
        beta,
        element,
        density=density,
        tolerance=tolerance,
        max_iter=max_iter,
    )
    return energies, deltas


def _norm_amplitude(
    heights: np.ndarray,
    sigmas: np.ndarray,
    rule: str,
    scale: float,
) -> np.ndarray:
    if rule == "height = peak":
        return heights * scale
    if rule == "height = area":
        return heights / (sigmas * np.sqrt(2.0 * np.pi)) * scale
    raise ValueError(f"Unknown norm rule: {rule}")


def _peak_beta_grid(
    energy: np.ndarray,
    locations: np.ndarray,
    sigmas: np.ndarray,
    amplitudes: np.ndarray,
) -> np.ndarray:
    delta_e = energy[:, None] - locations[None, :]
    kernels = np.exp(-0.5 * (delta_e / sigmas[None, :]) ** 2)
    return kernels @ amplitudes


def _peak_delta_grid(
    energy: np.ndarray,
    locations: np.ndarray,
    sigmas: np.ndarray,
    amplitudes: np.ndarray,
) -> np.ndarray:
    delta_e = energy[:, None] - locations[None, :]
    kernels = (2.0 / np.sqrt(np.pi)) * dawsn(delta_e / (_SQRT2 * sigmas[None, :]))
    return kernels @ amplitudes


def select_peak_rules(
    energy: np.ndarray,
    bkg_beta: np.ndarray,
    beta_exp: np.ndarray,
    locations: np.ndarray,
    widths: np.ndarray,
    heights: np.ndarray,
    affine: AffineNorm,
    *,
    window_half_width: float = 4.0,
) -> tuple[PeakRuleChoice, pd.DataFrame]:
    """
    Choose width and amplitude conventions by minimum RMSE over a resonance window.

    Parameters
    ----------
    energy : numpy.ndarray
        Model energy grid in eV.
    bkg_beta : numpy.ndarray
        Background beta on ``energy``.
    beta_exp : numpy.ndarray
        Normalized experimental beta interpolated onto ``energy``.
    locations : numpy.ndarray
        Gaussian peak centers in eV.
    widths : numpy.ndarray
        Stored peak widths from the building-block table.
    heights : numpy.ndarray
        Stored peak heights from the building-block table.
    affine : AffineNorm
        Beta normalization used for amplitude rules.
    window_half_width : float, optional
        Multiple of each peak width used to bound the fit window.

    Returns
    -------
    tuple[PeakRuleChoice, pandas.DataFrame]
        Best rule choice and the full RMSE comparison table.
    """
    lo = (locations - window_half_width * widths).min()
    hi = (locations + window_half_width * widths).max()
    window = (energy >= lo) & (energy <= hi)
    rows: list[dict[str, float | str]] = []
    best: PeakRuleChoice | None = None
    for width_name, width_fn in _WIDTH_RULES.items():
        sigmas = width_fn(widths)
        for norm_name in _NORM_RULE_NAMES:
            amps = _norm_amplitude(heights, sigmas, norm_name, affine.scale)
            model = bkg_beta + _peak_beta_grid(energy, locations, sigmas, amps)
            rmse = float(np.sqrt(np.mean((model[window] - beta_exp[window]) ** 2)))
            rows.append(
                {"width_rule": width_name, "norm_rule": norm_name, "rmse": rmse}
            )
            choice = PeakRuleChoice(width_name, norm_name, rmse)
            if best is None or rmse < best.rmse:
                best = choice
    if best is None:
        raise RuntimeError("Peak-rule search produced no candidates.")
    table = pd.DataFrame(rows).sort_values("rmse").reset_index(drop=True)
    return best, table


def build_bb_model(
    energy: np.ndarray,
    bkg_beta: np.ndarray,
    bkg_delta: np.ndarray,
    locations: np.ndarray,
    widths: np.ndarray,
    heights: np.ndarray,
    peak_rules: PeakRuleChoice,
    affine: AffineNorm,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Assemble beta and delta building-block models on ``energy``.

    Parameters
    ----------
    energy : numpy.ndarray
        Model energy grid in eV.
    bkg_beta : numpy.ndarray
        KK background beta on ``energy``.
    bkg_delta : numpy.ndarray
        KK background delta on ``energy``.
    locations : numpy.ndarray
        Gaussian peak centers in eV.
    widths : numpy.ndarray
        Stored peak widths from the building-block table.
    heights : numpy.ndarray
        Stored peak heights from the building-block table.
    peak_rules : PeakRuleChoice
        Width and amplitude conventions selected by :func:`select_peak_rules`.
    affine : AffineNorm
        Beta normalization used for amplitude rules.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        ``(beta_model, delta_model)`` on ``energy``.
    """
    sigmas = _WIDTH_RULES[peak_rules.width_rule](widths)
    amps = _norm_amplitude(heights, sigmas, peak_rules.norm_rule, affine.scale)
    beta_model = bkg_beta + _peak_beta_grid(energy, locations, sigmas, amps)
    delta_model = bkg_delta + _peak_delta_grid(energy, locations, sigmas, amps)
    return beta_model, delta_model


def run_building_block_pipeline(
    material: str,
    *,
    element: str | None = None,
    pre_cutoff: float = 920.0,
    post_cutoff: float = 1000.0,
    density: float = 1.0,
    source: Literal["local", "hub", "auto"] = "auto",
) -> BuildingBlockPipelineResult:
    """
    Run load, normalize, KK, and building-block assembly for one material.

    Parameters
    ----------
    material : str
        Material slug (for example ``"cu"``).
    element : str or None, optional
        Periodic-table symbol for bare-atom and kkcalc2 inputs. Defaults to
        uppercased ``material``.
    pre_cutoff : float, optional
        Low-energy bound of the off-resonance normalization window (eV).
    post_cutoff : float, optional
        High-energy bound of the off-resonance normalization window (eV).
    density : float, optional
        Mass density in g/cm^3 for bare-atom and kkcalc2 calculations.
    source : {"local", "hub", "auto"}, optional
        Artifact resolution policy forwarded to :func:`read_oc`.

    Returns
    -------
    BuildingBlockPipelineResult
        Normalized tables, assembled model arrays, and rule-selection metadata.
    """
    element_key = element or material.upper()
    df_beta = read_oc(material, "exp", "beta", source=source)
    df_bkg = read_oc(material, "exp", "bkg", source=source)
    df_oc = read_oc(material, "exp", "oc", source=source)
    df_bb = read_oc(material, "bb", "buildingblock", source=source)

    energy_beta = df_beta["energy"].to_numpy()
    beta_ba = bare_atom_beta(element_key, energy_beta, density=density)
    affine = fit_affine_beta_norm(
        energy_beta,
        df_beta["beta"].to_numpy(),
        beta_ba,
        pre_cutoff=pre_cutoff,
        post_cutoff=post_cutoff,
    )

    beta_norm_beta = apply_affine_beta(df_beta["beta"].to_numpy(), affine)
    beta_norm_bkg = apply_affine_beta(df_bkg["beta"].to_numpy(), affine)
    beta_norm_oc = apply_affine_beta(df_oc["beta"].to_numpy(), affine)

    energy_model, bkg_delta, bkg_beta = _kk_extended(
        df_bkg["energy"].to_numpy(),
        beta_norm_bkg,
        element_key,
        density=density,
    )
    kk_energy_oc, kk_delta_oc = kk_delta(
        df_oc["energy"].to_numpy(),
        beta_norm_oc,
        element_key,
        density=density,
    )
    delta_norm_oc = np.interp(df_oc["energy"].to_numpy(), kk_energy_oc, kk_delta_oc)
    beta_exp_model = np.interp(energy_model, energy_beta, beta_norm_beta)
    delta_exp_model = np.interp(energy_model, df_oc["energy"].to_numpy(), delta_norm_oc)

    locations = df_bb["location"].to_numpy()
    widths = df_bb["width"].to_numpy()
    heights = df_bb["height"].to_numpy()
    peak_rules, rule_table = select_peak_rules(
        energy_model,
        bkg_beta,
        beta_exp_model,
        locations,
        widths,
        heights,
        affine,
    )
    beta_model, delta_model = build_bb_model(
        energy_model,
        bkg_beta,
        bkg_delta,
        locations,
        widths,
        heights,
        peak_rules,
        affine,
    )

    sigmas = _WIDTH_RULES[peak_rules.width_rule](widths)
    heights_norm = _norm_amplitude(heights, sigmas, peak_rules.norm_rule, affine.scale)
    height_err_scale = (
        affine.scale
        if peak_rules.norm_rule == "height = peak"
        else affine.scale / (sigmas * np.sqrt(2.0 * np.pi))
    )

    df_beta_out = df_beta.copy()
    df_beta_out["beta"] = beta_norm_beta
    df_bkg_out = df_bkg.copy()
    df_bkg_out["beta"] = beta_norm_bkg
    df_oc_out = df_oc.copy()
    df_oc_out["beta"] = beta_norm_oc
    df_oc_out["delta"] = delta_norm_oc
    df_bb_out = df_bb.copy()
    df_bb_out["height"] = heights_norm
    df_bb_out["height_err"] = df_bb_out["height_err"].to_numpy() * height_err_scale

    return BuildingBlockPipelineResult(
        material=material,
        element=element_key,
        affine=affine,
        peak_rules=peak_rules,
        energy_model=energy_model,
        bkg_beta=bkg_beta,
        bkg_delta=bkg_delta,
        beta_exp_model=beta_exp_model,
        delta_exp_model=delta_exp_model,
        beta_model=beta_model,
        delta_model=delta_model,
        df_beta_out=df_beta_out,
        df_bkg_out=df_bkg_out,
        df_oc_out=df_oc_out,
        df_bb_out=df_bb_out,
        rule_table=rule_table,
    )


def save_building_block_pipeline(
    result: BuildingBlockPipelineResult,
    *,
    source: Literal["local", "hub", "auto"] = "auto",
) -> dict[str, Path]:
    """
    Write normalized experimental products and peak amplitudes to artifact CSVs.

    Parameters
    ----------
    result : BuildingBlockPipelineResult
        Pipeline output from :func:`run_building_block_pipeline`.
    source : {"local", "hub", "auto"}, optional
        Artifact resolution policy forwarded to :func:`resolve_artifact_file`.

    Returns
    -------
    dict[str, Path]
        Map of product name to written file path.
    """
    material = result.material
    paths: dict[str, Path] = {}
    for product, frame in (
        ("beta", result.df_beta_out),
        ("bkg", result.df_bkg_out),
        ("oc", result.df_oc_out),
    ):
        rel = optical_artifact_relpath("exp", product)
        path = resolve_artifact_file(
            kind="models",
            group="optical",
            material=material,
            filename=rel,
            source=source,
        )
        write_exp_csv(path, frame)
        paths[product] = path

    bb_rel = optical_artifact_relpath("bb", "buildingblock")
    bb_path = resolve_artifact_file(
        kind="models",
        group="optical",
        material=material,
        filename=bb_rel,
        source=source,
    )
    write_optical_csv(bb_path, result.df_bb_out)
    paths["buildingblock"] = bb_path
    return paths
