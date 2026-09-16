"""RSoXS core-shell demo: Cu core / Cu2O shell energy scan via saxs_sim."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import saxs_sim
from saxs_sim.optics import interpolate_optical_constants, make_n

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from _common import (  # noqa: E402
    CU_L_RESONANCE_EV,
    DEFAULT_CORE_SHELL_DENSITIES,
    DEFAULT_CORE_SHELL_GEOMETRY,
    CoreShellDensities,
    CoreShellGeometry,
    assert_resonance_coverage,
    configure_plotting,
    ensure_output_dir,
    load_bb_optical_constants,
    scale_optical_constants,
)
from _viz import (  # noqa: E402
    draw_coreshell_sphere,
    optics_traces_from_frames,
    save_structure_and_heatmap,
)

GEOMETRY = DEFAULT_CORE_SHELL_GEOMETRY
SMOKE_ENERGY_EV = 910.0
N_Q = 200
N_ENERGY = 70
Q_MIN_NM = 1.0e-3
Q_MAX_NM = 0.5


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


def stage_engine_smoke(df_core: pd.DataFrame, df_shell: pd.DataFrame) -> None:
    """Assert monodisperse ``scatter_core_shell`` at one off-resonance energy.

    Parameters
    ----------
    df_core, df_shell :
        Optical-constant tables for core and shell.
    """
    q_smoke = np.logspace(np.log10(Q_MIN_NM), np.log10(Q_MAX_NM), N_Q)
    delta_c, beta_c = interpolate_optical_constants(
        df_core, np.asarray([SMOKE_ENERGY_EV])
    )
    delta_s, beta_s = interpolate_optical_constants(
        df_shell, np.asarray([SMOKE_ENERGY_EV])
    )
    n_core = make_n(float(delta_c[0]), float(beta_c[0]))
    n_shell = make_n(float(delta_s[0]), float(beta_s[0]))
    intensity = saxs_sim.scatter_core_shell(
        q_smoke,
        GEOMETRY.r_core_nm,
        GEOMETRY.r_outer_nm,
        n_core,
        n_shell,
        SMOKE_ENERGY_EV,
        sigma_r_core=0.0,
        sigma_r_shell=0.0,
    )
    assert intensity.shape == (N_Q,), f"expected shape ({N_Q},), got {intensity.shape}"
    assert np.all(intensity >= 0.0), "intensity must be non-negative"
    assert np.isfinite(intensity).all(), "intensity must be finite"


def stage_cast(geometry: CoreShellGeometry = GEOMETRY) -> None:
    """Validate the fixed geometry conventions used by this demo.

    Parameters
    ----------
    geometry :
        Manuscript core-shell radii.
    """
    assert geometry.r_outer_nm > geometry.r_core_nm > 0.0


def stage_simulate(
    df_core: pd.DataFrame,
    df_shell: pd.DataFrame,
    geometry: CoreShellGeometry = GEOMETRY,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run the Cu L-edge energy scan and assert finite non-negative intensity.

    Parameters
    ----------
    df_core, df_shell :
        Optical-constant tables for core and shell.
    geometry :
        Manuscript core-shell radii.

    Returns
    -------
    q, energies, intensity :
        Wavevector [nm^-1], energies [eV], and I(q, E) with shape (nq, nE).
    """
    q = np.logspace(np.log10(Q_MIN_NM), np.log10(Q_MAX_NM), N_Q)
    e_lo, e_hi = CU_L_RESONANCE_EV
    energies = np.linspace(e_lo, e_hi, N_ENERGY)
    q_out, energy_out, intensity = saxs_sim.scatter_energy_scan(
        q,
        energies,
        df_core,
        df_shell,
        R_core=geometry.r_core_nm,
        R_outer=geometry.r_outer_nm,
        sigma_r_core=0.0,
        sigma_r_shell=0.0,
    )
    assert q_out.shape == (N_Q,)
    assert energy_out.shape == (N_ENERGY,)
    assert intensity.shape == (N_Q, N_ENERGY)
    assert np.all(intensity >= 0.0)
    assert np.isfinite(intensity).all()
    return q_out, energy_out, intensity


def write_outputs(
    out: Path,
    q: np.ndarray,
    energies: np.ndarray,
    intensity: np.ndarray,
    df_core: pd.DataFrame,
    df_shell: pd.DataFrame,
    geometry: CoreShellGeometry = GEOMETRY,
) -> None:
    """Persist npy/npz arrays and a structure+optics+(q,E) figure.

    Parameters
    ----------
    out :
        Output directory (created by the caller).
    q :
        Wavevector grid [nm^-1], shape (nq,).
    energies :
        Photon energies [eV], shape (nE,).
    intensity :
        Scattering intensity I(q, E), shape (nq, nE).
    df_core, df_shell :
        Ground-truth Cu / Cu2O optical-constant tables (energy, delta, beta).
    geometry :
        Manuscript core-shell radii written into the archive and schematic.
    """
    path_q = out / "rsoxs_coreshell_q.npy"
    path_e = out / "rsoxs_coreshell_E.npy"
    path_i = out / "rsoxs_coreshell_I.npy"
    path_npz = out / "rsoxs_coreshell.npz"
    path_png = out / "rsoxs_coreshell_figure.png"

    np.save(path_q, q)
    np.save(path_e, energies)
    np.save(path_i, intensity)
    np.savez_compressed(
        path_npz,
        q=q,
        energies=energies,
        I=intensity,
        R_core_nm=geometry.r_core_nm,
        R_outer_nm=geometry.r_outer_nm,
        core_energy=df_core["energy"].to_numpy(dtype=float),
        core_delta=df_core["delta"].to_numpy(dtype=float),
        core_beta=df_core["beta"].to_numpy(dtype=float),
        shell_energy=df_shell["energy"].to_numpy(dtype=float),
        shell_delta=df_shell["delta"].to_numpy(dtype=float),
        shell_beta=df_shell["beta"].to_numpy(dtype=float),
    )

    def _draw(ax):
        draw_coreshell_sphere(
            ax, r_core_nm=geometry.r_core_nm, r_outer_nm=geometry.r_outer_nm
        )

    fig = save_structure_and_heatmap(
        path_png,
        draw_structure=_draw,
        q=q,
        energies=energies,
        maps=[(intensity, "I [arb.]", r"RSoXS $I(q,E)$ Cu L")],
        xlabel=r"$q$ [nm$^{-1}$]",
        log_q=True,
        optics_traces=optics_traces_from_frames(
            [("Cu core", df_core), ("Cu$_2$O shell", df_shell)]
        ),
        energy_window=CU_L_RESONANCE_EV,
    )
    plt.close(fig)


def main(
    densities: CoreShellDensities = DEFAULT_CORE_SHELL_DENSITIES,
    geometry: CoreShellGeometry = GEOMETRY,
) -> None:
    """Run optics, smoke, cast, simulate stages; write arrays and figure.

    Parameters
    ----------
    densities :
        Core/shell density scales applied to the building-block optical constants.
    geometry :
        Manuscript core-shell radii.
    """
    out = ensure_output_dir()
    configure_plotting()
    df_core, df_shell = stage_optics(densities)
    stage_engine_smoke(df_core, df_shell)
    stage_cast(geometry)
    q, energies, intensity = stage_simulate(df_core, df_shell, geometry)
    write_outputs(out, q, energies, intensity, df_core, df_shell, geometry)


if __name__ == "__main__":
    main()
