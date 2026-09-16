"""Tests for edge-generic construction policies and material presets."""

from __future__ import annotations

import numpy as np
import pytest

from optical_model import ConstructionPolicy, ContinuumAnchorRegions, RefineConstraints
from optical_model.materials import ALQ3, CU, CU2O


def test_cu_preset_matches_construction_notebook_defaults() -> None:
    policy = ConstructionPolicy.for_edge(**CU)
    assert policy.material == "cu"
    assert policy.chemical == "Cu"
    assert policy.label == "Cu metal"
    assert policy.fit_window is None
    assert policy.exclude_windows == ((920.0, 931.0),)
    assert policy.min_peak_energy_ev == 933.0
    assert policy.resonance_window == (933.0, 968.0)
    assert policy.scratch_width_guess_ev == 0.85
    assert len(policy.scratch_peak_locations_ev) == 11
    assert policy.scratch_peak_locations_ev[0] == pytest.approx(933.81)
    assert isinstance(policy.constraints, RefineConstraints)
    assert isinstance(policy.anchors, ContinuumAnchorRegions)
    assert policy.anchors.far_pre == (900.0, 920.0)
    assert policy.anchors.far_post == (970.0, 1015.0)
    assert policy.edge_family == "L"


def test_cu2o_preset_matches_construction_notebook_defaults() -> None:
    policy = ConstructionPolicy.for_edge(**CU2O)
    assert policy.material == "cu2o"
    assert policy.chemical == "Cu2O"
    assert policy.label == "Cu2O"
    assert policy.exclude_windows == ()
    assert policy.min_peak_energy_ev == 932.5
    assert policy.resonance_window == (932.5, 968.0)
    assert len(policy.scratch_peak_locations_ev) == 11


def test_alq3_preset_carbon_k_edge_defaults() -> None:
    policy = ConstructionPolicy.for_edge(**ALQ3)
    assert policy.material == "alq3"
    assert policy.chemical == "C27H18AlN3O3"
    assert policy.label == "Alq3"
    assert policy.edge_family == "K"
    assert policy.exclude_windows == ()
    assert policy.min_peak_energy_ev == 283.0
    assert policy.resonance_window == (283.0, 325.0)
    assert policy.scratch_peak_locations_ev == ()
    assert policy.plot_resonance_xlim == (280.0, 335.0)
    assert policy.plot_full_xlim == (250.0, 380.0)
    assert isinstance(policy.constraints, RefineConstraints)
    assert policy.constraints.max_continuum_slope == 0.0
    assert policy.constraints.max_step_decay == 0.0
    assert policy.constraints.max_step_width_ev == 2.0
    assert policy.constraints.width_law is not None
    assert policy.constraints.min_peak_gap_ev == pytest.approx(0.55)
    assert policy.anchors.far_pre == (250.0, 280.0)
    assert policy.anchors.far_post == (330.0, 370.0)
    assert policy.anchors.connection == (280.0, 380.0)
    assert policy.continuum_exclude_windows == ((284.0, 288.0),)


def test_for_edge_positional_element_core() -> None:
    sections = {k: v for k, v in ALQ3.items() if k not in {"element", "core"}}
    policy = ConstructionPolicy.for_edge("C", "K", **sections)
    assert policy.material == "alq3"
    assert policy.edge_family == "K"


def test_for_edge_requires_anchors() -> None:
    with pytest.raises(ValueError, match="anchors"):
        ConstructionPolicy.for_edge(
            "C",
            "K",
            identity={"material": "x", "chemical": "C", "label": "x"},
        )


def test_refine_constraints_for_edge_recipes() -> None:
    ck = RefineConstraints.for_edge("C", "K")
    assert ck.step_energy_ev == pytest.approx(300.0)
    cul = RefineConstraints.for_edge("Cu", "L")
    assert cul.label_by_edge is True
    with pytest.raises(ValueError, match="unsupported"):
        RefineConstraints.for_edge("Zn", "L")


def test_k_edge_continuum_fit_mask_restricted_to_anchor_windows() -> None:
    policy = ConstructionPolicy.for_edge(**ALQ3)
    energy = np.linspace(250.0, 380.0, 261)
    continuum = policy.continuum_fit_mask(energy)
    fit = policy.energy_fit_mask(energy)
    assert fit.all()
    assert continuum[(energy >= 255.0) & (energy <= 275.0)].all()
    assert not continuum[(energy >= 284.0) & (energy <= 320.0)].any()
    assert continuum[(energy >= 335.0) & (energy <= 365.0)].all()


def test_l_edge_continuum_fit_mask_matches_energy_fit_mask() -> None:
    policy = ConstructionPolicy.for_edge(**CU)
    energy = np.linspace(900.0, 1020.0, 241)
    np.testing.assert_array_equal(
        policy.continuum_fit_mask(energy), policy.energy_fit_mask(energy)
    )


def test_energy_fit_mask_applies_exclude_windows() -> None:
    policy = ConstructionPolicy.for_edge(**CU)
    energy = np.linspace(900.0, 940.0, 401)
    mask = policy.energy_fit_mask(energy)
    assert mask[(energy >= 900.0) & (energy <= 919.0)].all()
    assert not mask[(energy >= 920.0) & (energy <= 931.0)].any()
    assert mask[(energy >= 932.0) & (energy <= 940.0)].all()


def test_replace_anchors_override() -> None:
    anchors = ContinuumAnchorRegions(
        far_pre=(900.0, 915.0),
        far_post=(980.0, 1015.0),
        weight_bare_atom=3.0,
    )
    policy = ConstructionPolicy.for_edge(**CU).with_anchors(anchors)
    assert policy.anchors.far_pre == (900.0, 915.0)
    assert policy.anchors.weight_bare_atom == 3.0
    assert policy.material == "cu"
