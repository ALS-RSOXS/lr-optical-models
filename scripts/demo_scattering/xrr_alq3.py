"""Alq3 soft X-ray XRR demo via refloxide (vacuum | graded Alq3 | SiO2 | Si).

Polarization labeling
---------------------
``refloxide.model.Reflectivity`` channel names are transposed relative to
physical Fresnel s/p (native ``.s`` is systematically below native ``.p`` at
finite q, opposite the grazing-incidence ordering Rs >= Rp).

This script applies that known swap when writing synthetic truth::

    Rs = Reflectivity.p   # physical s
    Rp = Reflectivity.s   # physical p

so ``xrr_alq3_Rs.npy`` / ``xrr_alq3_Rp.npy`` and the plotted labels match
physical polarization. Hub / pyref helpers that already call
``swap_pol=True`` are correcting the same transposition.

Run::

    uv run python scripts/demo_scattering/xrr_alq3.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator
from refloxide.data import OpticalConstants
from refloxide.model import MaterialSLD, ReflectModel, Structure, UniTensorSLD

from optical_model.constants import ev_to_wavelength_nm

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from _common import (  # noqa: E402
    ALQ3_C_K_WINDOW_EV,
    DEFAULT_XRR_DENSITIES,
    DEFAULT_XRR_GEOMETRY,
    MANUSCRIPT_DPI,
    MANUSCRIPT_FIGWIDTH_IN,
    XRRDensities,
    XRRGeometry,
    alq3_oc_path,
    assert_resonance_coverage,
    configure_plotting,
    ensure_output_dir,
    load_alq3_isotropic_oc,
)
from _viz import draw_xrr_stack, save_structure_and_heatmap  # noqa: E402

GEOMETRY = DEFAULT_XRR_GEOMETRY
Q_MIN = 0.01
REQUESTED_Q_MAX = 0.3
N_Q = 400
N_ENERGY_TARGET = 50
SMOKE_ENERGY_EV = 285.0
SMOKE_Q_MAX = 0.25
Q_PHYSICAL_MARGIN = 0.999


def stack_optics_traces(
    ooc: OpticalConstants,
    energies: np.ndarray,
    densities: XRRDensities,
) -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    """Sample density-scaled Alq3 delta/beta for film and interface layers.

    Substrate Si and SiO2 optics are omitted from the manuscript optics panel;
    they remain in the ReflectModel stack.

    Parameters
    ----------
    ooc :
        Shared Alq3 optical constants.
    energies :
        Photon energies [eV] at which to evaluate tensors.
    densities :
        Mass densities (g/cm^3) for film and interface Alq3 regions.

    Returns
    -------
    list
        ``(label, energy, delta, beta)`` traces for Alq3 film and interface.
    """
    e = np.asarray(energies, dtype=float)
    film = UniTensorSLD(ooc, density=densities.surface, rotation=0.0, name="film")
    iface = UniTensorSLD(ooc, density=densities.interface, rotation=0.0, name="iface")

    def _trace(label: str, scatterer) -> tuple[str, np.ndarray, np.ndarray, np.ndarray]:
        delta = np.empty(e.size, dtype=float)
        beta = np.empty(e.size, dtype=float)
        for i, energy in enumerate(e):
            n = scatterer.tensor_at(float(energy))[0, 0]
            delta[i] = float(np.real(n))
            beta[i] = float(np.imag(n))
        return label, e, delta, beta

    return [
        _trace("Alq3 film", film),
        _trace("Alq3 interface", iface),
    ]


def max_nevot_croce_roughness(thick_angstrom: float) -> float:
    """Return the Nevot-Croce roughness ceiling for a finite slab thickness.

    Parameters
    ----------
    thick_angstrom :
        Layer thickness in angstrom. Must be positive.

    Returns
    -------
    float
        Maximum roughness satisfying ``rough <= sqrt(2*pi)*thick/2``.
    """
    if thick_angstrom <= 0.0:
        raise ValueError("Nevot-Croce ceiling requires thick > 0")
    return math.sqrt(2.0 * math.pi) * thick_angstrom / 2.0


def assert_nevot_croce(
    thick_angstrom: float, rough_angstrom: float, *, label: str
) -> None:
    """Assert Nevot-Croce for a finite-thickness slab.

    Parameters
    ----------
    thick_angstrom :
        Layer thickness in angstrom.
    rough_angstrom :
        Interface roughness in angstrom.
    label :
        Name used in assertion messages.
    """
    ceiling = max_nevot_croce_roughness(thick_angstrom)
    if rough_angstrom > ceiling:
        raise AssertionError(
            f"{label}: rough={rough_angstrom:.3f} A exceeds Nevot-Croce "
            f"ceiling {ceiling:.3f} A for thick={thick_angstrom:.3f} A"
        )


def q_limit_angstrom(energy_ev: float, *, margin: float = Q_PHYSICAL_MARGIN) -> float:
    """Return the maximum reachable ``q`` [A^-1] below 90 deg incidence.

    Parameters
    ----------
    energy_ev :
        Photon energy in eV.
    margin :
        Multiplicative factor applied to the geometric ``4*pi/lambda`` limit.

    Returns
    -------
    float
        Physical q ceiling in inverse angstrom.
    """
    wavelength_a = float(ev_to_wavelength_nm(energy_ev)) * 10.0
    return margin * 4.0 * math.pi / wavelength_a


def fixed_q_max(energies: np.ndarray, requested: float = REQUESTED_Q_MAX) -> float:
    """Choose a single q-max reachable at every energy in ``energies``.

    Parameters
    ----------
    energies :
        Photon energies in eV.
    requested :
        Desired upper bound (clipped by the most restrictive physical limit).

    Returns
    -------
    float
        ``min(requested, min_e q_limit(e))``.
    """
    reachable = min(q_limit_angstrom(float(e)) for e in energies)
    return float(min(requested, reachable))


def select_energies(oc: pd.DataFrame, n_target: int = N_ENERGY_TARGET) -> np.ndarray:
    """Pick ~``n_target`` tabulated energies inside the C K demo window.

    Parameters
    ----------
    oc :
        Alq3 optical-constant table with an ``energy`` column.
    n_target :
        Desired number of energy samples (clamped to available rows).

    Returns
    -------
    numpy.ndarray
        Sorted energy values in eV.
    """
    lo, hi = ALQ3_C_K_WINDOW_EV
    energies = oc.loc[(oc["energy"] >= lo) & (oc["energy"] <= hi), "energy"].to_numpy(
        dtype=float
    )
    if energies.size == 0:
        raise ValueError(f"No OC energies inside [{lo}, {hi}] eV")
    n = int(np.clip(n_target, 40, 60))
    n = min(n, energies.size)
    if n == energies.size:
        return energies
    idx = np.linspace(0, energies.size - 1, n, dtype=int)
    return energies[idx]


def build_smoke_structure(
    densities: XRRDensities = DEFAULT_XRR_DENSITIES,
    geometry: XRRGeometry = GEOMETRY,
) -> Structure:
    """Build vacuum | SiO2(100 A) | Si for the engine smoke gate.

    Parameters
    ----------
    densities :
        Oxide and substrate mass densities (g/cm^3).
    geometry :
        Substrate roughness taken from the manuscript stack geometry.

    Returns
    -------
    Structure
        Minimal isotropic stack.
    """
    vacuum = MaterialSLD("", 0, name="vacuum")(0, 0)
    oxide = MaterialSLD("SiO2", density=densities.oxide, name="SiO2")(100.0, 3.0)
    substrate = MaterialSLD("Si", density=densities.substrate, name="Si")(
        0, geometry.substrate_rough_angstrom
    )
    return vacuum | oxide | substrate


def build_alq3_structure(
    ooc: OpticalConstants,
    densities: XRRDensities,
    geometry: XRRGeometry = GEOMETRY,
) -> Structure:
    """Build vacuum | Alq3 surface/bulk/interface | SiO2 | Si.

    Parameters
    ----------
    ooc :
        Shared isotropic Alq3 optical constants for all three organic layers.
    densities :
        Mass densities (g/cm^3) for each stack component.
    geometry :
        Manuscript layer thicknesses and roughnesses in angstrom.

    Returns
    -------
    Structure
        Full demo cast stack with thicknesses in angstrom.
    """
    assert_nevot_croce(
        geometry.surface_angstrom, geometry.alq3_rough_angstrom, label="Alq3_surface"
    )
    assert_nevot_croce(
        geometry.bulk_angstrom, geometry.alq3_rough_angstrom, label="Alq3_bulk"
    )
    assert_nevot_croce(
        geometry.interface_angstrom,
        geometry.alq3_rough_angstrom,
        label="Alq3_interface",
    )
    assert_nevot_croce(
        geometry.oxide_angstrom, geometry.oxide_rough_angstrom, label="SiO2"
    )

    vacuum = MaterialSLD("", 0, name="vacuum")(0, 0)
    surface = UniTensorSLD(
        ooc,
        density=densities.surface,
        rotation=0.0,
        name="Alq3_surface",
    )(geometry.surface_angstrom, geometry.alq3_rough_angstrom)
    bulk = UniTensorSLD(
        ooc,
        density=densities.bulk,
        rotation=0.0,
        name="Alq3_bulk",
    )(geometry.bulk_angstrom, geometry.alq3_rough_angstrom)
    interface = UniTensorSLD(
        ooc,
        density=densities.interface,
        rotation=0.0,
        name="Alq3_interface",
    )(geometry.interface_angstrom, geometry.alq3_rough_angstrom)
    oxide = MaterialSLD("SiO2", density=densities.oxide, name="SiO2")(
        geometry.oxide_angstrom, geometry.oxide_rough_angstrom
    )
    substrate = MaterialSLD("Si", density=densities.substrate, name="Si")(
        0, geometry.substrate_rough_angstrom
    )
    return vacuum | surface | bulk | interface | oxide | substrate


def physical_sp(r) -> tuple[np.ndarray, np.ndarray]:
    """Map refloxide ``Reflectivity`` channels onto physical s/p.

    Parameters
    ----------
    r :
        ``ReflectModel`` result with transposed ``.s`` / ``.p`` attributes.

    Returns
    -------
    Rs, Rp :
        Physical s- and p-polarized reflectivity arrays.
    """
    return np.asarray(r.p, dtype=float), np.asarray(r.s, dtype=float)


def evaluate_reflectivity(
    model: ReflectModel, q: np.ndarray, energies: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate physical Rs / Rp on the full ``q`` grid at each energy.

    Applies the refloxide s/p channel swap (``Rs = r.p``, ``Rp = r.s``).
    The caller must choose ``q`` so every point is reachable at every energy
    (see ``fixed_q_max``); no NaN masking is applied.

    Parameters
    ----------
    model :
        Configured ``ReflectModel``.
    q :
        Momentum transfer grid in inverse angstrom, shape ``(n_q,)``.
    energies :
        Photon energies in eV, shape ``(n_e,)``.

    Returns
    -------
    Rs, Rp :
        Arrays of shape ``(n_e, n_q)`` with physical polarization labels.
    """
    n_e = energies.size
    n_q = q.size
    rs = np.empty((n_e, n_q), dtype=float)
    rp = np.empty((n_e, n_q), dtype=float)
    for i, energy in enumerate(energies):
        rs[i], rp[i] = physical_sp(model(q, float(energy)))
    return rs, rp


def pick_quicklook_energies(
    oc: pd.DataFrame, energies: np.ndarray
) -> tuple[float, float]:
    """Choose one on-resonance and one off-resonance energy from the scan.

    Parameters
    ----------
    oc :
        Alq3 table used to locate the beta maximum inside the C K window.
    energies :
        Energies actually simulated.

    Returns
    -------
    on_res, off_res :
        Photon energies in eV nearest the beta peak and the window edge.
    """
    lo, hi = ALQ3_C_K_WINDOW_EV
    window = oc.loc[(oc["energy"] >= lo) & (oc["energy"] <= hi)]
    e_peak = float(window.loc[window["beta"].idxmax(), "energy"])
    on_res = float(energies[np.argmin(np.abs(energies - e_peak))])
    off_res = float(energies[np.argmin(np.abs(energies - hi))])
    if abs(off_res - on_res) < 1.0:
        off_res = float(energies[np.argmin(np.abs(energies - lo))])
    return on_res, off_res


def stage_optics() -> tuple[pd.DataFrame, OpticalConstants]:
    """Load Alq3 OC via pandas and OpticalConstants; assert C K coverage.

    Returns
    -------
    oc_df, ooc :
        DataFrame summary table and refloxide ``OpticalConstants`` instance.
    """
    oc_df = load_alq3_isotropic_oc()
    assert_resonance_coverage(oc_df, ALQ3_C_K_WINDOW_EV, label="Alq3 OC")
    ooc = OpticalConstants.from_file(alq3_oc_path())
    return oc_df, ooc


def stage_engine_smoke(
    densities: XRRDensities = DEFAULT_XRR_DENSITIES,
    geometry: XRRGeometry = GEOMETRY,
) -> None:
    """Assert ReflectModel bounds and physical Rs >= Rp on SiO2/Si.

    Parameters
    ----------
    densities :
        Oxide and substrate densities for the smoke stack.
    geometry :
        Manuscript stack geometry (substrate roughness for smoke).
    """
    model = ReflectModel(build_smoke_structure(densities, geometry))
    q = np.linspace(Q_MIN, SMOKE_Q_MAX, 150)
    rs, rp = physical_sp(model(q, SMOKE_ENERGY_EV))
    assert np.all(rs >= 0.0), "Rs below 0"
    assert np.all(rs <= 1.0), "Rs above 1"
    assert np.all(rp >= 0.0), "Rp below 0"
    assert np.all(rp <= 1.0), "Rp above 1"
    assert np.any(np.abs(rs - rp) > 1e-12), "expected Rs != Rp at finite q"
    mid = (q > 0.05) & (q < 0.2)
    assert float(np.mean(rs[mid] - rp[mid])) > 0.0, (
        "physical mean(Rs-Rp) should be > 0 at finite q"
    )


def stage_cast(
    ooc: OpticalConstants,
    densities: XRRDensities = DEFAULT_XRR_DENSITIES,
    geometry: XRRGeometry = GEOMETRY,
) -> ReflectModel:
    """Build the full Alq3 graded cast.

    Parameters
    ----------
    ooc :
        Shared Alq3 optical constants.
    densities :
        Mass densities for each stack component.
    geometry :
        Manuscript thicknesses and roughnesses.

    Returns
    -------
    ReflectModel
        Model wrapping the cast structure.
    """
    return ReflectModel(build_alq3_structure(ooc, densities, geometry))


def stage_simulate(
    model: ReflectModel,
    oc_df: pd.DataFrame,
    densities: XRRDensities = DEFAULT_XRR_DENSITIES,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Simulate physical Rs/Rp over a fixed reachable q grid.

    Parameters
    ----------
    model :
        Full-stack ``ReflectModel``.
    oc_df :
        Alq3 OC table used to select energies.
    densities :
        Accepted for a uniform stage signature with ``main``; densities are
        already baked into ``model``.

    Returns
    -------
    q, energies, Rs, Rp :
        Grid and reflectivity arrays (``Rs``/``Rp`` shape ``(n_e, n_q)``).
    """
    _ = densities
    energies = select_energies(oc_df)
    q_max = fixed_q_max(energies)
    q = np.linspace(Q_MIN, q_max, N_Q)
    assert q.max() < REQUESTED_Q_MAX, (
        f"q.max()={q.max():.6f} should be below requested {REQUESTED_Q_MAX}"
    )
    rs, rp = evaluate_reflectivity(model, q, energies)
    assert np.isfinite(rs).all(), "Rs contains NaN/inf"
    assert np.isfinite(rp).all(), "Rp contains NaN/inf"
    assert np.all(rs >= 0.0), "Rs below 0"
    assert np.all(rs <= 1.0), "Rs above 1"
    assert np.all(rp >= 0.0), "Rp below 0"
    assert np.all(rp <= 1.0), "Rp above 1"
    mid = (q > 0.05) & (q < 0.2)
    assert float(np.mean(rs[:, mid] - rp[:, mid])) > 0.0, (
        "physical mean(Rs-Rp) should be > 0 at mid-q"
    )
    return q, energies, rs, rp


def stage_save(
    out: Path,
    products: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    oc_df: pd.DataFrame,
    ooc: OpticalConstants,
    densities: XRRDensities = DEFAULT_XRR_DENSITIES,
    geometry: XRRGeometry = GEOMETRY,
) -> None:
    """Write arrays plus structure, Alq3 optics, and C K reflectivity maps.

    Parameters
    ----------
    out :
        Output directory.
    products :
        ``(q, energies, Rs, Rp)`` from ``stage_simulate``. ``Rs``/``Rp`` are
        shaped ``(nE, nq)`` with physical polarization labels after the
        refloxide s/p channel swap.
    oc_df :
        OC table used to pick on/off resonance energies for line cuts.
    ooc :
        Alq3 ``OpticalConstants`` used to sample density-scaled film optics.
    densities :
        Mass densities used when sampling ground-truth optics traces.
    geometry :
        Manuscript thicknesses written into the schematic and archive.
    """
    q, energies, rs, rp = products
    paths = {
        "q": out / "xrr_alq3_q.npy",
        "E": out / "xrr_alq3_E.npy",
        "Rs": out / "xrr_alq3_Rs.npy",
        "Rp": out / "xrr_alq3_Rp.npy",
        "npz": out / "xrr_alq3.npz",
        "png": out / "xrr_alq3_figure.png",
        "cuts": out / "xrr_alq3_cuts.png",
    }
    np.save(paths["q"], q)
    np.save(paths["E"], energies)
    np.save(paths["Rs"], rs)
    np.save(paths["Rp"], rp)
    np.savez(
        paths["npz"],
        q=q,
        E=energies,
        Rs=rs,
        Rp=rp,
        surface_angstrom=geometry.surface_angstrom,
        bulk_angstrom=geometry.bulk_angstrom,
        interface_angstrom=geometry.interface_angstrom,
        oxide_angstrom=geometry.oxide_angstrom,
    )

    layers = [
        ("vacuum", 0.0, "#f5f5f5"),
        ("Alq3 surface", geometry.surface_angstrom, "C2"),
        ("Alq3 bulk", geometry.bulk_angstrom, "C0"),
        ("Alq3 interface", geometry.interface_angstrom, "C1"),
        ("SiO$_2$", geometry.oxide_angstrom, "0.75"),
        ("Si", 0.0, "0.45"),
    ]

    def _draw(ax):
        draw_xrr_stack(ax, layers=layers)

    optics = stack_optics_traces(ooc, energies, densities)
    fig = save_structure_and_heatmap(
        paths["png"],
        draw_structure=_draw,
        q=q,
        energies=energies,
        maps=[
            (rs, r"$R_s$", r"$R_s(q,E)$"),
            (rp, r"$R_p$", r"$R_p(q,E)$"),
        ],
        xlabel=r"$q$ ($\mathrm{\AA}^{-1}$)",
        log_q=False,
        data_is_eq=True,
        optics_traces=optics,
        energy_window=ALQ3_C_K_WINDOW_EV,
        share_map_norm=True,
    )
    plt.close(fig)

    on_res, off_res = pick_quicklook_energies(oc_df, energies)
    i_on = int(np.argmin(np.abs(energies - on_res)))
    i_off = int(np.argmin(np.abs(energies - off_res)))
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(MANUSCRIPT_FIGWIDTH_IN, 2.6),
        constrained_layout=True,
        sharey=True,
    )
    for ax, idx, label in (
        (axes[0], i_on, "on-resonance"),
        (axes[1], i_off, "off-resonance"),
    ):
        ax.semilogy(q, rs[idx], label=r"$R_s$", lw=1.0)
        ax.semilogy(q, rp[idx], label=r"$R_p$", lw=1.0)
        ax.set_xlabel(r"$q$ ($\mathrm{\AA}^{-1}$)")
        ax.set_title(f"{label} {energies[idx]:.1f} eV")
        ax.legend(fontsize=7, frameon=False)
        ax.xaxis.set_major_locator(MaxNLocator(4))
    axes[0].set_ylabel("Reflectivity")
    fig.savefig(paths["cuts"], dpi=MANUSCRIPT_DPI, bbox_inches="tight")
    plt.close(fig)


def main(
    densities: XRRDensities = DEFAULT_XRR_DENSITIES,
    geometry: XRRGeometry = GEOMETRY,
) -> None:
    """Run the Alq3 XRR demo end-to-end and write outputs under ``outputs/``.

    Parameters
    ----------
    densities :
        Mass densities (g/cm^3) for each stack component.
    geometry :
        Manuscript thicknesses and roughnesses in angstrom.
    """
    out = ensure_output_dir()
    configure_plotting()
    oc_df, ooc = stage_optics()
    stage_engine_smoke(densities, geometry)
    model = stage_cast(ooc, densities=densities, geometry=geometry)
    products = stage_simulate(model, oc_df, densities=densities)
    stage_save(out, products, oc_df, ooc, densities=densities, geometry=geometry)


if __name__ == "__main__":
    main()
