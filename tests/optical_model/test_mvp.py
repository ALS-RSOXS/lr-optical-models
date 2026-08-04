"""MVP optical_model unit tests."""

from __future__ import annotations

import numpy as np

from optical_model import OpticalModel, Peak, PeakSet, StepEdge, sigma_from_width


def test_sigma_from_width_igor_convention() -> None:
    np.testing.assert_allclose(sigma_from_width(np.sqrt(2.0)), 1.0)


def test_peak_set_ordering_and_beta_shape() -> None:
    peaks = PeakSet(
        [
            Peak.from_values(931.0, 0.6, 0.01, label="a"),
            Peak.from_values(932.0, 0.7, 0.02, label="b"),
        ]
    )
    peaks.enforce_ordering(min_gap_ev=0.5)
    energy = np.linspace(920.0, 940.0, 200)
    beta = peaks.beta(energy)
    assert beta.shape == energy.shape
    assert float(np.max(beta)) > 0.0
    assert peaks["a"].label == "a"


def test_step_edge_l_template_evaluates() -> None:
    edge = StepEdge.for_element("Cu", edge="L")
    energy = np.linspace(900.0, 980.0, 500)
    beta = edge.beta(energy)
    assert beta.shape == energy.shape
    assert float(beta[-1]) > float(beta[0])


def test_optical_model_freeze_flags() -> None:
    edge = StepEdge.for_element("Cu", edge="L")
    peaks = PeakSet([Peak.from_values(931.0, 0.6, 0.01, label="a")])
    optics = OpticalModel(chemical="Cu", step_edge=edge, peaks=peaks)
    frozen = optics.freeze(vary=["density_scale"])
    assert frozen.mode == "frozen"
    assert frozen.density_scale is not None
    assert frozen.density_scale.vary is True
    assert frozen.energy_offset is not None
    assert frozen.energy_offset.vary is False
    assert peaks["a"].amplitude.vary is True
