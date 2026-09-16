"""Tests for constrained Cu2O-style refine."""

from __future__ import annotations

import numpy as np

from optical_model import (
    EnergyDependentWidthLaw,
    RefineConstraints,
    refine_to_nexafs,
)


def test_energy_dependent_width_law_ramps() -> None:
    law = EnergyDependentWidthLaw(
        first_peak_max_ev=0.9,
        pre_edge_max_ev=3.0,
        post_base_ev=2.0,
        post_slope=0.1,
        abs_max_ev=4.0,
    )
    locs = np.array([933.0, 936.5, 940.19, 950.2])
    soft = law.soft_caps(locs, reference_edge_ev=940.2)
    np.testing.assert_allclose(soft[0], 0.9)
    assert soft[1] > soft[0]
    assert soft[2] > soft[1]
    np.testing.assert_allclose(soft[2], 3.0, atol=0.05)
    np.testing.assert_allclose(soft[3], 3.0)


def test_cu2o_energy_dependent_caps_first_peak_and_max() -> None:
    free = refine_to_nexafs("cu2o", "Cu2O")
    constrained = refine_to_nexafs(
        "cu2o", "Cu2O", constraints=RefineConstraints.for_edge("Cu", "L")
    )
    free_widths = np.array([float(p.width.value) for p in free.optics.peaks])
    cons_peaks = constrained.optics.peaks.to_frame().sort_values("location")
    cons_widths = cons_peaks["width"].to_numpy(dtype=float)

    assert float(np.max(free_widths)) > float(np.max(cons_widths))
    assert float(cons_widths[0]) <= 1.0
    assert float(np.max(cons_widths)) <= 4.0
    assert constrained.constraints is not None
    assert constrained.constraints.width_law is not None
    labels = list(cons_peaks["label"])
    assert any(str(label).startswith("L3_") for label in labels)
    assert any(str(label).startswith("L2_") for label in labels)


def test_unconstrained_refine_still_runs_for_cu() -> None:
    result = refine_to_nexafs("cu", "Cu")
    assert result.rmse["beta"] > 0.0
    assert len(result.optics.peaks) > 0
