"""Tests for Phase-1 integration helpers (decay vary, load, filter, refine policy)."""

from __future__ import annotations

import numpy as np

from optical_model import (
    ConstructionPolicy,
    Peak,
    PeakSet,
    StepEdge,
    filter_peaks_by_energy,
    load_normalized_nexafs,
    refine_to_nexafs,
)
from optical_model.materials import CU


def test_apply_vector_preserves_frozen_decay_vary() -> None:
    edge = StepEdge.for_element("Cu", edge="L")
    assert edge.steps["L3"].decay is not None
    edge.steps["L3"].decay.vary = False
    edge.steps["L2"].decay.vary = False
    vec = edge._to_vector()
    rebuilt = edge._apply_vector(vec)
    assert rebuilt.steps["L3"].decay is not None
    assert rebuilt.steps["L2"].decay is not None
    assert rebuilt.steps["L3"].decay.vary is False
    assert rebuilt.steps["L2"].decay.vary is False


def test_filter_peaks_by_energy() -> None:
    peaks = PeakSet(
        [
            Peak.from_values(920.0, 0.5, 1e-5, label="a"),
            Peak.from_values(934.0, 0.5, 1e-5, label="b"),
        ]
    )
    kept = filter_peaks_by_energy(peaks, 933.0)
    assert len(kept) == 1
    assert float(kept[0].energy.value) == 934.0
    assert len(filter_peaks_by_energy(peaks, None)) == 2


def test_load_normalized_nexafs_shapes() -> None:
    data = load_normalized_nexafs("cu", "Cu")
    assert data.material == "cu"
    assert data.energy.shape == data.beta.shape == data.bare_atom.shape
    assert data.energy_bkg.shape == data.beta_bkg.shape
    assert data.energy_oc.shape == data.beta_oc.shape == data.delta_oc.shape


def test_refine_to_nexafs_accepts_construction_policy() -> None:
    policy = ConstructionPolicy.for_edge(**CU)
    result = refine_to_nexafs("cu", policy=policy)
    assert result.constraints is policy.constraints
    locs = np.array([float(p.energy.value) for p in result.optics.peaks])
    assert locs.min() >= policy.min_peak_energy_ev - 1e-9
    # Decay should be free by default and typically nonzero after BA anchors.
    l3d = result.optics.step_edge.steps["L3"].decay
    assert l3d is not None
    assert l3d.vary is True
