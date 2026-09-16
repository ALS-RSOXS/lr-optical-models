"""CDSAXS grating demo: nested-trapezoid Cu/Cu2O core-shell via cdsaxs 0.0.2."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from cdsaxs.simulations.stacked_trapezoid import StackedTrapezoidSimulation

from optical_model.io import interpolate_optical_constants, make_n, n_to_sld

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from _common import (  # noqa: E402
    CU_L_RESONANCE_EV,
    DEFAULT_CORE_SHELL_DENSITIES,
    DEFAULT_GRATING_GEOMETRY,
    CoreShellDensities,
    GratingGeometry,
    assert_resonance_coverage,
    configure_plotting,
    ensure_output_dir,
    load_bb_optical_constants,
    scale_optical_constants,
)
from _viz import (  # noqa: E402
    draw_coated_trapezoid,
    optics_traces_from_frames,
    save_structure_and_heatmap,
)

GEOMETRY = DEFAULT_GRATING_GEOMETRY
DWX_NM = 0.0
DWZ_NM = 0.0
I0 = 1.0
BKG = 0.0
N_QZ = 201
N_ENERGY = 41
QZ_MIN = -0.5
QZ_MAX = 0.5


def _base_geom(
    geometry: GratingGeometry,
    *,
    bot_cd: float,
    height: float,
    y_start: float,
) -> dict[str, Any]:
    swa_rad = float(np.deg2rad(geometry.swa_deg))
    return {
        "heights": np.asarray([height], dtype=float),
        "langles": np.asarray([swa_rad], dtype=float),
        "rangles": np.asarray([swa_rad], dtype=float),
        "y_start": float(y_start),
        "bot_cd": float(bot_cd),
        "dwx": float(DWX_NM),
        "dwz": float(DWZ_NM),
        "i0": float(I0),
        "bkg_cste": float(BKG),
    }


def _patch_weight_coefficients(sim: StackedTrapezoidSimulation) -> None:
    """Replace weight handling so real ``weight`` works under pandas 2.x."""
    diff = sim.TrapezoidDiffraction
    xp = diff.xp

    def calculate_coefficients(qzs, df=None):
        qzs_b = qzs[xp.newaxis, xp.newaxis, ...]
        shift = diff.TrapezoidGeometry.calculate_shift(df=df)
        coeff = xp.exp(-1j * shift[:, :, xp.newaxis] * qzs_b)
        weight = df.get("weight", None)
        if weight is not None:
            weight_arr = xp.asarray(np.asarray(weight, dtype=float).reshape(-1))
            coeff = coeff * weight_arr[:, xp.newaxis] * (1.0 + 1j)
        return coeff

    diff.calculate_coefficients = calculate_coefficients


def geometric_form_factor(
    sim: StackedTrapezoidSimulation,
    params: dict[str, Any],
) -> np.ndarray:
    """Evaluate the complex geometric form factor for one trapezoid stack.

    Parameters
    ----------
    sim :
        Configured ``StackedTrapezoidSimulation`` (qy/qz grids already set).
    params :
        Trapezoid parameter dict without ``weight`` (geometry plus DW/i0/bkg).

    Returns
    -------
    ndarray
        Complex amplitude of shape ``(n_q,)`` including layer phase factors.
    """
    clean = {k: v for k, v in params.items() if k != "weight"}
    df = sim.TrapezoidGeometry.convert_to_dataframe(clean)
    ff = sim.TrapezoidDiffraction.calculate_form_factor(qys=sim.qys, qzs=sim.qzs, df=df)
    coeff = sim.TrapezoidDiffraction.calculate_coefficients(qzs=sim.qzs, df=df)
    return np.asarray(np.sum(ff * coeff, axis=1)[0], dtype=complex)


def intensity_from_amplitude(
    sim: StackedTrapezoidSimulation,
    amplitude: np.ndarray,
    params: dict[str, Any],
) -> np.ndarray:
    """Convert complex amplitude to Debye-Waller and background corrected I.

    Parameters
    ----------
    sim :
        Simulation whose q-grids match ``amplitude``.
    amplitude :
        Complex form factor, shape ``(n_q,)``.
    params :
        Geometry dict providing ``dwx``, ``dwz``, ``i0``, and ``bkg_cste``.

    Returns
    -------
    ndarray
        Corrected intensity, shape ``(n_q,)``, non-negative when inputs are finite.
    """
    clean = {k: v for k, v in params.items() if k != "weight"}
    df = sim.TrapezoidGeometry.convert_to_dataframe(clean)
    raw = np.abs(np.asarray(amplitude, dtype=complex)) ** 2
    corrected = sim.TrapezoidDiffraction.corrections_dwi0bk(
        intensities=raw[np.newaxis, :],
        qys=sim.qys,
        qzs=sim.qzs,
        df=df,
    )
    return np.asarray(corrected[0], dtype=float)


def nested_coreshell_intensity(
    sim: StackedTrapezoidSimulation,
    rho_core: complex,
    rho_shell: complex,
    outer_params: dict[str, Any],
    inner_params: dict[str, Any],
) -> np.ndarray:
    """Build conformal core-shell intensity by nested trapezoid form-factor sum.

    Uses ``F = rho_shell * F_outer + (rho_core - rho_shell) * F_inner`` then
    ``I = |F|^2`` with Debye-Waller corrections from ``outer_params``. This is
    required because cdsaxs 0.0.2 has no native core-shell and applies a single
    real ``weight`` to an entire stack.

    Parameters
    ----------
    sim :
        Simulation with fixed ``qys`` / ``qzs``.
    rho_core, rho_shell :
        Complex SLDs [nm^-2] for Cu core and Cu2O shell versus vacuum.
    outer_params, inner_params :
        Outer (shell envelope) and inset inner (core) trapezoid geometries.

    Returns
    -------
    ndarray
        Corrected diffraction intensity along the qz grid.
    """
    f_outer = geometric_form_factor(sim, outer_params)
    f_inner = geometric_form_factor(sim, inner_params)
    amplitude = rho_shell * f_outer + (rho_core - rho_shell) * f_inner
    return intensity_from_amplitude(sim, amplitude, outer_params)


def make_qz_grids(
    geometry: GratingGeometry = GEOMETRY,
    n_qz: int = N_QZ,
) -> tuple[np.ndarray, np.ndarray]:
    """Build the grating-order qz grid and corresponding fixed-pitch qy.

    Parameters
    ----------
    geometry :
        Manuscript grating pitch and line geometry.
    n_qz :
        Number of qz samples on ``[QZ_MIN, QZ_MAX]`` nm^-1.

    Returns
    -------
    qzs, qys :
        Wavevector arrays of shape ``(n_qz,)`` in nm^-1. Pitch enters only
        through ``qy = 2*pi / pitch``.
    """
    qzs = np.linspace(QZ_MIN, QZ_MAX, int(n_qz), dtype=float)
    qys = (2.0 * np.pi / geometry.pitch_nm) * np.ones_like(qzs)
    return qzs, qys


def oc_to_sld(df: pd.DataFrame, energy_ev: float) -> complex:
    """Interpolate delta/beta at ``energy_ev`` and convert to complex SLD.

    Parameters
    ----------
    df :
        Optical-constant table with columns energy, delta, beta.
    energy_ev :
        Photon energy in eV.

    Returns
    -------
    complex
        Scattering length density in nm^-2.
    """
    e = np.asarray([float(energy_ev)], dtype=float)
    delta, beta = interpolate_optical_constants(df, e)
    n = make_n(float(delta[0]), float(beta[0]))
    return complex(n_to_sld(n, float(energy_ev)))


def stage_optics(
    densities: CoreShellDensities = DEFAULT_CORE_SHELL_DENSITIES,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load Cu/Cu2O BB OCs, apply density scales, and assert Cu L coverage.

    Parameters
    ----------
    densities :
        Multiplicative core/shell density scales applied to delta and beta.

    Returns
    -------
    df_core, df_shell :
        Density-scaled building-block tables with columns energy, delta, beta.
    """
    df_core = scale_optical_constants(load_bb_optical_constants("cu"), densities.core)
    df_shell = scale_optical_constants(
        load_bb_optical_constants("cu2o"), densities.shell
    )
    assert_resonance_coverage(df_core, CU_L_RESONANCE_EV, label="Cu BB")
    assert_resonance_coverage(df_shell, CU_L_RESONANCE_EV, label="Cu2O BB")
    return df_core, df_shell


def stage_engine_smoke(geometry: GratingGeometry = GEOMETRY) -> None:
    """Assert a single-trapezoid diffraction curve is finite and positive.

    Parameters
    ----------
    geometry :
        Manuscript outer-line geometry used for the smoke trapezoid.
    """
    qzs, qys = make_qz_grids(geometry, n_qz=64)
    sim = StackedTrapezoidSimulation(qys=qys, qzs=qzs)
    _patch_weight_coefficients(sim)
    params = _base_geom(
        geometry,
        bot_cd=geometry.bot_cd_nm,
        height=geometry.height_nm,
        y_start=-0.5 * geometry.bot_cd_nm,
    )
    params["weight"] = 1.0
    intensity = np.asarray(sim.simulate_diffraction(params=params), dtype=float)
    assert intensity.shape == qzs.shape, f"bad shape {intensity.shape}"
    assert np.isfinite(intensity).all(), "smoke intensity not finite"
    assert np.any(intensity > 0.0), "smoke intensity never positive"


def stage_cast(geometry: GratingGeometry = GEOMETRY) -> dict[str, Any]:
    """Build nested trapezoid geometry and return outer/inner param dicts.

    Parameters
    ----------
    geometry :
        Manuscript grating pitch, CD, height, shell, and SWA.

    Returns
    -------
    cast :
        Dict with keys ``outer`` and ``inner`` holding cdsaxs param dicts.
    """
    outer = _base_geom(
        geometry,
        bot_cd=geometry.bot_cd_nm,
        height=geometry.height_nm,
        y_start=-0.5 * geometry.bot_cd_nm,
    )
    inner = _base_geom(
        geometry,
        bot_cd=geometry.bot_cd_inner_nm,
        height=geometry.height_inner_nm,
        y_start=-0.5 * geometry.bot_cd_inner_nm,
    )
    return {"outer": outer, "inner": inner}


def stage_simulate(
    df_core: pd.DataFrame,
    df_shell: pd.DataFrame,
    cast: dict[str, Any],
    geometry: GratingGeometry = GEOMETRY,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate I(qz, E) across the Cu L window with nested core-shell FF.

    Parameters
    ----------
    df_core, df_shell :
        Optical-constant tables for Cu and Cu2O.
    cast :
        Geometry dict from ``stage_cast``.
    geometry :
        Manuscript grating used for the qy / qz grids.

    Returns
    -------
    qzs, energies, intensity :
        qz [nm^-1], energies [eV], and I(qz, E) with shape (nq, nE).
    """
    qzs, qys = make_qz_grids(geometry, n_qz=N_QZ)
    e_lo, e_hi = CU_L_RESONANCE_EV
    energies = np.linspace(e_lo, e_hi, N_ENERGY, dtype=float)
    sim = StackedTrapezoidSimulation(qys=qys, qzs=qzs)
    intensity = np.empty((N_QZ, N_ENERGY), dtype=float)
    for i, energy in enumerate(energies):
        rho_core = oc_to_sld(df_core, float(energy))
        rho_shell = oc_to_sld(df_shell, float(energy))
        intensity[:, i] = nested_coreshell_intensity(
            sim,
            rho_core,
            rho_shell,
            cast["outer"],
            cast["inner"],
        )
    assert intensity.shape == (N_QZ, N_ENERGY)
    assert np.isfinite(intensity).all()
    assert np.all(intensity >= 0.0)
    return qzs, energies, intensity


def write_outputs(
    out: Path,
    qzs: np.ndarray,
    energies: np.ndarray,
    intensity: np.ndarray,
    df_core: pd.DataFrame,
    df_shell: pd.DataFrame,
    geometry: GratingGeometry = GEOMETRY,
) -> None:
    """Persist npy/npz arrays and a structure+optics+(qz,E) figure.

    Parameters
    ----------
    out :
        Output directory (created by the caller).
    qzs :
        Wavevector grid [nm^-1], shape (nq,).
    energies :
        Photon energies [eV], shape (nE,).
    intensity :
        Diffraction intensity I(qz, E), shape (nq, nE).
    df_core, df_shell :
        Ground-truth Cu / Cu2O optical-constant tables (energy, delta, beta).
    geometry :
        Manuscript grating parameters written into the archive and schematic.
    """
    path_q = out / "cdsaxs_grating_qz.npy"
    path_e = out / "cdsaxs_grating_E.npy"
    path_i = out / "cdsaxs_grating_I.npy"
    path_npz = out / "cdsaxs_grating.npz"
    path_png = out / "cdsaxs_grating_figure.png"

    np.save(path_q, qzs)
    np.save(path_e, energies)
    np.save(path_i, intensity)
    np.savez_compressed(
        path_npz,
        qz=qzs,
        energies=energies,
        I=intensity,
        pitch_nm=geometry.pitch_nm,
        bot_cd_outer_nm=geometry.bot_cd_nm,
        height_outer_nm=geometry.height_nm,
        bot_cd_inner_nm=geometry.bot_cd_inner_nm,
        height_inner_nm=geometry.height_inner_nm,
        shell_nm=geometry.shell_nm,
        swa_deg=geometry.swa_deg,
        core_energy=df_core["energy"].to_numpy(dtype=float),
        core_delta=df_core["delta"].to_numpy(dtype=float),
        core_beta=df_core["beta"].to_numpy(dtype=float),
        shell_energy=df_shell["energy"].to_numpy(dtype=float),
        shell_delta=df_shell["delta"].to_numpy(dtype=float),
        shell_beta=df_shell["beta"].to_numpy(dtype=float),
    )

    def _draw(ax):
        draw_coated_trapezoid(
            ax,
            pitch_nm=geometry.pitch_nm,
            bot_cd_outer=geometry.bot_cd_nm,
            height_outer=geometry.height_nm,
            bot_cd_inner=geometry.bot_cd_inner_nm,
            height_inner=geometry.height_inner_nm,
            swa_deg=geometry.swa_deg,
            shell_nm=geometry.shell_nm,
        )

    fig = save_structure_and_heatmap(
        path_png,
        draw_structure=_draw,
        q=qzs,
        energies=energies,
        maps=[(intensity, "I [arb.]", r"CDSAXS $I(q_z,E)$ Cu L")],
        xlabel=r"$q_z$ [nm$^{-1}$]",
        log_q=False,
        optics_traces=optics_traces_from_frames(
            [("Cu core", df_core), ("Cu$_2$O shell", df_shell)]
        ),
        energy_window=CU_L_RESONANCE_EV,
    )
    plt.close(fig)


def main(
    densities: CoreShellDensities = DEFAULT_CORE_SHELL_DENSITIES,
    geometry: GratingGeometry = GEOMETRY,
) -> None:
    """Run optics, smoke, cast, simulate stages; write arrays and figure.

    Parameters
    ----------
    densities :
        Core/shell density scales applied to the building-block optical constants.
    geometry :
        Manuscript grating pitch, CD, height, shell, and SWA.
    """
    out = ensure_output_dir()
    configure_plotting()
    df_core, df_shell = stage_optics(densities)
    stage_engine_smoke(geometry)
    cast = stage_cast(geometry)
    qzs, energies, intensity = stage_simulate(df_core, df_shell, cast, geometry)
    write_outputs(out, qzs, energies, intensity, df_core, df_shell, geometry)


if __name__ == "__main__":
    main()
