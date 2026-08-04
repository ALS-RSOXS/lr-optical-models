"""Tests for typed building-block construction policies."""

from __future__ import annotations

import numpy as np
import pytest

from optical_model import ConstructionPolicy, ContinuumAnchorRegions, RefineConstraints


def test_for_cu_matches_construction_notebook_defaults() -> None:
    policy = ConstructionPolicy.for_cu()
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


def test_for_cu2o_matches_construction_notebook_defaults() -> None:
    policy = ConstructionPolicy.for_cu2o()
    assert policy.material == "cu2o"
    assert policy.chemical == "Cu2O"
    assert policy.label == "Cu2O"
    assert policy.exclude_windows == ()
    assert policy.min_peak_energy_ev == 932.5
    assert policy.resonance_window == (932.5, 968.0)
    assert len(policy.scratch_peak_locations_ev) == 11


def test_for_material_lookup() -> None:
    assert ConstructionPolicy.for_material("cu").material == "cu"
    assert ConstructionPolicy.for_material("Cu2O").material == "cu2o"
    with pytest.raises(KeyError, match="unknown material"):
        ConstructionPolicy.for_material("znpc")


def test_energy_fit_mask_applies_exclude_windows() -> None:
    policy = ConstructionPolicy.for_cu()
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
    policy = ConstructionPolicy.for_cu().with_anchors(anchors)
    assert policy.anchors.far_pre == (900.0, 915.0)
    assert policy.anchors.weight_bare_atom == 3.0
    assert policy.material == "cu"
