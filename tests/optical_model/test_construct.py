"""Tests for construct_building_block."""

from __future__ import annotations

import numpy as np
import pytest

from optical_model import (
    ConstructionPolicy,
    construct_building_block,
    load_normalized_nexafs,
)
from optical_model.materials import CU


def test_construct_scratch_cu_respects_min_peak_energy() -> None:
    policy = ConstructionPolicy.for_edge(**CU)
    model = construct_building_block(policy, strategy="scratch")
    locs = np.array([float(p.energy.value) for p in model.peaks])
    assert locs.min() >= policy.min_peak_energy_ev - 1e-9
    assert len(model.peaks) == len(
        [e for e in policy.scratch_peak_locations_ev if e >= policy.min_peak_energy_ev]
    )


def test_construct_qant_seeds_cu_grows() -> None:
    policy = ConstructionPolicy.for_edge(**CU)
    data = load_normalized_nexafs(policy.material, policy.chemical)
    model = construct_building_block(policy, strategy="qant_seeds", data=data)
    assert len(model.peaks) >= 11
    locs = np.array([float(p.energy.value) for p in model.peaks])
    assert locs.min() >= policy.min_peak_energy_ev - 1e-9


def test_construct_unknown_strategy_raises() -> None:
    with pytest.raises(ValueError, match="Unknown construction strategy"):
        construct_building_block(ConstructionPolicy.for_edge(**CU), strategy="nope")  # type: ignore[arg-type]
