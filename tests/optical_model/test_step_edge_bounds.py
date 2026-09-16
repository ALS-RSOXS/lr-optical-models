"""Cu L-edge continuum slope / decay / width hard bounds."""

from __future__ import annotations

import numpy as np
import pytest

from optical_model import (
    ConstructionPolicy,
    Peak,
    PeakSet,
    RefineConstraints,
    StepEdge,
    apply_shared_peak_locations,
    bare_atom_beta,
    co_refine_step_bridge,
    joint_polish,
)
from optical_model.construct import _fit_step_from_policy
from optical_model.materials import CU
from optical_model.refine import NormalizedNexafs, SpectrumFit, load_normalized_nexafs


def test_cu_l_edge_constraints_forbid_rising_continuum() -> None:
    cons = RefineConstraints.for_edge("Cu", "L")
    assert cons.max_continuum_slope == 0.0
    assert cons.max_step_decay == 0.0
    assert cons.max_step_width_ev == 2.0


def test_c_k_edge_constraints_forbid_rising_continuum() -> None:
    cons = RefineConstraints.for_edge("C", "K")
    assert cons.max_continuum_slope == 0.0
    assert cons.max_step_decay == 0.0
    assert cons.max_step_width_ev == 2.0
    assert cons.min_step_width_ev == 0.1
    assert cons.step_energy_ev == 300.0
    assert cons.step_width_ev == 1.0
    assert cons.max_step_energy_shift_ev == 10.0
    assert cons.label_by_edge is False


def test_policy_step_fit_respects_nonpositive_slope_and_decay() -> None:
    policy = ConstructionPolicy.for_edge(**CU)
    data = load_normalized_nexafs(policy.material, policy.chemical)
    edge = _fit_step_from_policy(data, policy)
    assert float(edge.continuum.slope.value) <= 1e-15
    width_cap = policy.constraints.max_step_width_ev + 1e-12
    for name in ("L3", "L2"):
        decay = edge.steps[name].decay
        assert decay is not None
        assert float(decay.value) <= 1e-15
        assert float(edge.steps[name].width.value) <= width_cap


def test_inter_edge_step_slope_nonpositive_for_cu() -> None:
    policy = ConstructionPolicy.for_edge(**CU)
    data = load_normalized_nexafs(policy.material, policy.chemical)
    edge = _fit_step_from_policy(data, policy)
    e_l3 = float(edge.steps["L3"].energy.value)
    e_l2 = float(edge.steps["L2"].energy.value)
    mid_lo = e_l3 + 3.0 * float(edge.steps["L3"].width.value)
    mid_hi = e_l2 - 3.0 * float(edge.steps["L2"].width.value)
    assert mid_hi > mid_lo + 1.0
    energy = np.linspace(mid_lo, mid_hi, 64)
    beta = edge.beta(energy)
    design = np.column_stack([energy, np.ones_like(energy)])
    slope, _ = np.linalg.lstsq(design, beta, rcond=None)[0]
    assert float(slope) <= 1e-12


def test_joint_polish_accepts_k_edge() -> None:
    energy = np.linspace(250.0, 370.0, 241)
    edge = StepEdge.for_element("C", edge="K")
    edge.continuum.slope.value = -2.0e-6
    edge.steps["K"].height.value = 8.0e-4
    edge.steps["K"].decay.value = -3.0e-6
    peaks = PeakSet(
        [
            Peak.from_values(285.5, 0.45, 1.2e-3, label="pi"),
            Peak.from_values(288.0, 0.70, 6.0e-4, label="sigma"),
        ]
    )
    beta = edge.beta(energy) + peaks.beta(energy)
    polished_edge, polished_peaks, rmse = joint_polish(energy, beta, edge, peaks)
    assert "K" in polished_edge.steps
    assert len(polished_peaks) == 2
    assert np.isfinite(rmse)


def test_normalized_nexafs_from_grids_aliases_background() -> None:
    energy = np.linspace(250.0, 320.0, 71)
    beta = np.linspace(1.0e-4, 8.0e-4, 71)
    data = NormalizedNexafs.from_grids(
        material="alq3",
        chemical="C27H18AlN3O3",
        energy=energy,
        beta=beta,
    )
    assert data.energy.shape == data.beta.shape == data.bare_atom.shape
    np.testing.assert_array_equal(data.energy_bkg, data.energy)
    np.testing.assert_array_equal(data.beta_bkg, data.beta)
    assert data.affine.scale == 1.0
    assert data.affine.shift == 0.0


def test_apply_shared_peak_locations_heights_only() -> None:
    energy = np.linspace(280.0, 330.0, 501)
    edge = StepEdge.for_element("C", edge="K")
    edge.continuum.slope.value = -2.0e-6
    edge.steps["K"].energy.value = 300.0
    edge.steps["K"].height.value = 8.0e-4
    edge.steps["K"].width.value = 1.0
    source = PeakSet(
        [
            Peak.from_values(285.5, 0.40, 1.5e-3, label="pi"),
            Peak.from_values(287.8, 0.55, 8.0e-4, label="sigma"),
            Peak.from_values(322.0, 3.50, 2.0e-4, label="post"),
        ]
    )
    beta_t = edge.beta(energy) + PeakSet(
        [
            Peak.from_values(285.5, 0.40, 1.0e-3, label="pi"),
            Peak.from_values(287.8, 0.55, 5.0e-4, label="sigma"),
            Peak.from_values(322.0, 3.50, 4.0e-4, label="post"),
        ]
    ).beta(energy)
    polished_edge, polished, _ = apply_shared_peak_locations(
        energy,
        beta_t,
        edge,
        source,
        constraints=RefineConstraints.for_edge("C", "K"),
        heights_only=True,
        freeze_step=True,
    )
    src_e = np.array([float(p.energy.value) for p in source])
    src_w = np.array([float(p.width.value) for p in source])
    out_e = np.array([float(p.energy.value) for p in polished])
    out_w = np.array([float(p.width.value) for p in polished])
    src_h = np.array([float(p.amplitude.value) for p in source])
    out_h = np.array([float(p.amplitude.value) for p in polished])
    np.testing.assert_allclose(out_e, src_e, atol=1e-9)
    np.testing.assert_allclose(out_w, src_w, atol=1e-9)
    assert polished_edge is edge or np.allclose(
        polished_edge.beta(energy), edge.beta(energy)
    )
    assert not np.allclose(out_h, src_h, rtol=0.05)


def test_c_k_width_law_caps_broad_pre_edge_sponge() -> None:
    cons = RefineConstraints.for_edge("C", "K")
    assert cons.width_law is not None
    locs = np.array([283.8, 287.0, 302.0, 314.0])
    hard = cons.width_law.hard_caps(locs, reference_edge_ev=300.0)
    assert hard[0] <= 1.15
    assert hard[1] <= 1.8
    assert hard[2] >= 3.0
    assert hard[3] >= 5.0
    assert hard[3] <= 8.0 + 1e-12


def test_co_refine_step_bridge_two_spectra() -> None:
    energy = np.linspace(250.0, 370.0, 241)
    ba = bare_atom_beta("C27H18AlN3O3", energy, density=1.0)
    start = StepEdge.from_bare_atom(energy, ba)
    truth = start.replace_bridge(np.array([301.0]), np.array([1.1]))
    peaks = PeakSet(
        [
            Peak.from_values(285.5, 0.45, 1.2e-3, label="pi"),
            Peak.from_values(288.2, 0.55, 6.0e-4, label="sigma"),
        ]
    )
    beta_a = truth.beta(energy) + peaks.beta(energy)
    beta_b = truth.beta(energy) + PeakSet(
        [
            Peak.from_values(285.5, 0.45, 9.0e-4, label="pi"),
            Peak.from_values(288.2, 0.55, 8.0e-4, label="sigma"),
        ]
    ).beta(energy)
    seed = start.replace_bridge(np.array([298.0]), np.array([0.8]))
    cons = RefineConstraints.for_edge("C", "K")
    polished, rmse = co_refine_step_bridge(
        energy,
        (SpectrumFit(beta_a), SpectrumFit(beta_b)),
        seed,
        peaks,
        cons,
    )
    assert np.isfinite(rmse)
    assert float(polished.steps["K"].energy.value) >= 295.0
    assert float(polished.steps["K"].energy.value) == pytest.approx(301.0, abs=3.0)
    assert float(polished.steps["K"].width.value) == pytest.approx(1.1, abs=0.6)


def test_apply_shared_peak_locations_holds_energies() -> None:
    energy = np.linspace(280.0, 320.0, 401)
    edge = StepEdge.for_element("C", edge="K")
    edge.continuum.slope.value = -2.0e-6
    edge.steps["K"].energy.value = 284.2
    edge.steps["K"].height.value = 8.0e-4
    edge.steps["K"].decay.value = -3.0e-6
    source = PeakSet(
        [
            Peak.from_values(285.5, 0.40, 1.5e-3, label="pi"),
            Peak.from_values(287.8, 0.55, 8.0e-4, label="sigma"),
        ]
    )
    beta_b = edge.beta(energy) + PeakSet(
        [
            Peak.from_values(285.5, 0.70, 9.0e-4, label="pi"),
            Peak.from_values(287.8, 0.90, 4.0e-4, label="sigma"),
        ]
    ).beta(energy)
    polished_edge, polished, _ = apply_shared_peak_locations(
        energy,
        beta_b,
        edge,
        source,
        constraints=RefineConstraints.for_edge("C", "K"),
        width_guess_ev=0.6,
    )
    src_e = np.array([float(p.energy.value) for p in source])
    out_e = np.array([float(p.energy.value) for p in polished])
    src_h = np.array([float(p.amplitude.value) for p in source])
    out_h = np.array([float(p.amplitude.value) for p in polished])
    np.testing.assert_allclose(out_e, src_e, atol=1e-9)
    assert not np.allclose(out_h, src_h, rtol=0.05)
    assert "K" in polished_edge.steps
    assert len(polished) == 2
