"""Cu L-edge continuum slope / decay / width hard bounds."""

from __future__ import annotations

import numpy as np

from optical_model import ConstructionPolicy, RefineConstraints
from optical_model.construct import _fit_step_from_policy
from optical_model.refine import load_normalized_nexafs


def test_cu_l_edge_constraints_forbid_rising_continuum() -> None:
    cons = RefineConstraints.for_cu_l_edge()
    assert cons.max_continuum_slope == 0.0
    assert cons.max_step_decay == 0.0
    assert cons.max_step_width_ev == 2.0


def test_policy_step_fit_respects_nonpositive_slope_and_decay() -> None:
    policy = ConstructionPolicy.for_cu()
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
    policy = ConstructionPolicy.for_cu()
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
