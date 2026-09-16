"""Tests for continuum bare-atom anchor regions."""

from __future__ import annotations

import numpy as np
import pytest

from optical_model import (
    ConstructionPolicy,
    ContinuumAnchorRegions,
    Peak,
    PeakSet,
    RefineConstraints,
    StepEdge,
    bare_atom_beta,
    joint_polish,
    normalize_to_bare_atom,
)
from optical_model.materials import ALQ3
from utils.helpers.io import read_oc


def test_continuum_anchor_defaults_cover_far_pre_post() -> None:
    anchors = ContinuumAnchorRegions(far_pre=(900.0, 920.0), far_post=(970.0, 1015.0))
    energy = np.linspace(900.0, 1020.0, 241)
    ba_mask = anchors.bare_atom_mask(energy)
    assert ba_mask[(energy >= 905) & (energy <= 915)].all()
    assert ba_mask[(energy >= 980) & (energy <= 1000)].all()
    assert not ba_mask[(energy >= 940) & (energy <= 960)].any()


def test_c_k_edge_anchor_defaults_cover_far_pre_post() -> None:
    anchors = ContinuumAnchorRegions(
        far_pre=(250.0, 280.0),
        far_post=(330.0, 370.0),
        weight_bare_atom=5.0,
        connection=(280.0, 380.0),
    )
    energy = np.linspace(250.0, 380.0, 261)
    ba_mask = anchors.bare_atom_mask(energy)
    assert ba_mask[(energy >= 255) & (energy <= 275)].all()
    assert ba_mask[(energy >= 335) & (energy <= 360)].all()
    assert ba_mask[(energy >= 298) & (energy <= 305)].all()
    assert anchors.connection == (280.0, 380.0)


def _window_slope(
    energy: np.ndarray, y: np.ndarray, window: tuple[float, float]
) -> float:
    lo, hi = window
    mask = (energy >= lo) & (energy <= hi)
    x = energy[mask]
    design = np.column_stack([x, np.ones_like(x)])
    slope, _ = np.linalg.lstsq(design, y[mask], rcond=None)[0]
    return float(slope)


def test_fit_to_background_tracks_bare_atom_in_far_windows() -> None:
    df_beta = read_oc("cu", "exp", "beta")
    df_bkg = read_oc("cu", "exp", "bkg")
    affine = normalize_to_bare_atom(
        "Cu", df_beta["energy"].to_numpy(), df_beta["beta"].to_numpy()
    )
    energy = df_bkg["energy"].to_numpy()
    beta_bkg = affine.apply(df_bkg["beta"].to_numpy())
    ba = bare_atom_beta("Cu", energy, density=1.0)
    anchors = ContinuumAnchorRegions(
        far_pre=(900.0, 920.0),
        far_post=(970.0, 1015.0),
        weight_bare_atom=5.0,
        weight_data=1.0,
    )
    template = StepEdge.for_element("Cu", edge="L")
    scale0 = float(np.median(beta_bkg)) / float(template.continuum.bkg.value)
    template = StepEdge.from_ionization_json(
        template.to_ionization_dict(), scale=scale0
    )
    free = template.fit_to_background(energy, beta_bkg, vary_edge_energies=False)
    anchored = template.fit_to_background(
        energy,
        beta_bkg,
        vary_edge_energies=False,
        bare_atom=ba,
        anchors=anchors,
    )
    mask = anchors.bare_atom_mask(energy)
    rmse_free = float(np.sqrt(np.mean((free.beta(energy) - ba)[mask] ** 2)))
    rmse_anch = float(np.sqrt(np.mean((anchored.beta(energy) - ba)[mask] ** 2)))
    assert rmse_anch < rmse_free


def test_fit_to_background_matches_pre_and_post_bare_atom_slopes() -> None:
    df_beta = read_oc("cu", "exp", "beta")
    df_bkg = read_oc("cu", "exp", "bkg")
    affine = normalize_to_bare_atom(
        "Cu", df_beta["energy"].to_numpy(), df_beta["beta"].to_numpy()
    )
    energy = df_bkg["energy"].to_numpy()
    beta_bkg = affine.apply(df_bkg["beta"].to_numpy())
    ba = bare_atom_beta("Cu", energy, density=1.0)
    anchors = ContinuumAnchorRegions(far_pre=(900.0, 920.0), far_post=(970.0, 1015.0))
    template = StepEdge.for_element("Cu", edge="L")
    scale0 = float(np.median(beta_bkg)) / float(template.continuum.bkg.value)
    template = StepEdge.from_ionization_json(
        template.to_ionization_dict(), scale=scale0
    )
    fitted = template.fit_to_background(
        energy,
        beta_bkg,
        vary_edge_energies=False,
        bare_atom=ba,
        anchors=anchors,
    )
    step = fitted.beta(energy)
    pre = anchors.far_pre
    post = anchors.far_post
    ba_pre = _window_slope(energy, ba, pre)
    ba_post = _window_slope(energy, ba, post)
    step_pre = _window_slope(energy, step, pre)
    step_post = _window_slope(energy, step, post)
    assert abs(step_pre - ba_pre) < 0.5 * abs(ba_pre)
    assert abs(step_post - ba_post) < 0.5 * abs(ba_post)
    assert abs(step_post - step_pre) > 0.5 * abs(ba_post - ba_pre)


def test_fit_to_background_k_edge_tracks_bare_atom_in_far_windows() -> None:
    energy = np.linspace(250.0, 370.0, 601)
    truth = StepEdge.for_element("C", edge="K")
    truth = truth.rescaled(2.0)
    truth.continuum.slope.value = -1.8e-6
    truth.steps["K"].decay.value = -2.4e-6
    truth.steps["K"].height.value = 9.0e-4
    ba = truth.beta(energy)
    beta = ba + 2.5e-3 * np.exp(-0.5 * ((energy - 285.5) / 0.35) ** 2)
    policy = ConstructionPolicy.for_edge(**ALQ3)
    template = StepEdge.for_element("C", edge="K")
    template = template.rescaled(
        float(np.median(ba)) / float(template.continuum.bkg.value)
    )
    free = template.fit_to_background(energy, beta, vary_edge_energies=False)
    anchored = template.fit_to_background(
        energy,
        beta,
        vary_edge_energies=False,
        bare_atom=ba,
        anchors=policy.anchors,
        fit_mask=policy.continuum_fit_mask(energy),
        max_step_width_ev=policy.constraints.max_step_width_ev,
        max_continuum_slope=policy.constraints.max_continuum_slope,
        max_step_decay=policy.constraints.max_step_decay,
    )
    mask = policy.anchors.bare_atom_mask(energy)
    rmse_free = float(np.sqrt(np.mean((free.beta(energy) - ba)[mask] ** 2)))
    rmse_anch = float(np.sqrt(np.mean((anchored.beta(energy) - ba)[mask] ** 2)))
    assert rmse_anch < rmse_free
    assert rmse_anch < 0.05 * float(np.ptp(ba[mask]))
    assert float(anchored.continuum.slope.value) <= 1e-15
    decay = anchored.steps["K"].decay
    assert decay is not None
    assert float(decay.value) <= 1e-15
    assert float(anchored.steps["K"].width.value) <= 2.0 + 1e-12
    pre = policy.anchors.far_pre
    post = policy.anchors.far_post
    ba_pre = _window_slope(energy, ba, pre)
    ba_post = _window_slope(energy, ba, post)
    step_pre = _window_slope(energy, anchored.beta(energy), pre)
    step_post = _window_slope(energy, anchored.beta(energy), post)
    assert abs(step_pre - ba_pre) < 0.5 * abs(ba_pre)
    assert abs(step_post - ba_post) < 0.5 * abs(ba_post)


def test_k_edge_fit_tracks_ba_slopes_despite_resonances() -> None:
    energy = np.linspace(250.0, 370.0, 601)
    truth = StepEdge.for_element("C", edge="K")
    truth = truth.rescaled(2.0)
    truth.continuum.slope.value = -2.5e-6
    truth.steps["K"].decay.value = -4.0e-6
    truth.steps["K"].height.value = 9.0e-4
    ba = truth.beta(energy)
    beta = ba + 3.0e-3 * np.exp(-0.5 * ((energy - 292.0) / 3.0) ** 2)
    post = energy >= 330.0
    beta[post] = ba[post] - 3.0e-6 * (energy[post] - 350.0)
    policy = ConstructionPolicy.for_edge(**ALQ3)
    template = StepEdge.for_element("C", edge="K")
    template = template.rescaled(
        float(np.median(ba)) / float(template.continuum.bkg.value)
    )
    fitted = template.fit_to_background(
        energy,
        beta,
        vary_edge_energies=False,
        bare_atom=ba,
        anchors=policy.anchors,
        fit_mask=policy.continuum_fit_mask(energy),
        max_step_width_ev=policy.constraints.max_step_width_ev,
        max_continuum_slope=policy.constraints.max_continuum_slope,
        max_step_decay=policy.constraints.max_step_decay,
    )
    step = fitted.beta(energy)
    pre = policy.anchors.far_pre
    post_win = policy.anchors.far_post
    ba_pre = _window_slope(energy, ba, pre)
    ba_post = _window_slope(energy, ba, post_win)
    step_pre = _window_slope(energy, step, pre)
    step_post = _window_slope(energy, step, post_win)
    assert abs(step_pre - ba_pre) < 0.15 * abs(ba_pre)
    assert abs(step_post - ba_post) < 0.15 * abs(ba_post)


def test_k_edge_fit_tracks_bare_atom_near_300_ev() -> None:
    energy = np.linspace(250.0, 370.0, 601)
    ba = bare_atom_beta("C27H18AlN3O3", energy, density=1.0)
    beta = ba + 2.5e-3 * np.exp(-0.5 * ((energy - 285.5) / 0.35) ** 2)
    policy = ConstructionPolicy.for_edge(**ALQ3)
    template = StepEdge.for_element("C", edge="K")
    template = template.rescaled(
        float(np.median(ba)) / float(template.continuum.bkg.value)
    )
    fitted = template.fit_to_background(
        energy,
        beta,
        vary_edge_energies=False,
        bare_atom=ba,
        anchors=policy.anchors,
        fit_mask=policy.continuum_fit_mask(energy),
        max_step_width_ev=policy.constraints.max_step_width_ev,
        max_continuum_slope=policy.constraints.max_continuum_slope,
        max_step_decay=policy.constraints.max_step_decay,
    )
    step = fitted.beta(energy)
    assert float(fitted.steps["K"].energy.value) == pytest.approx(300.0, abs=0.5)
    pre = (energy >= 250.0) & (energy <= 280.0)
    post = (energy >= 330.0) & (energy <= 370.0)
    for mask in (pre, post):
        rel = np.abs(step[mask] - ba[mask]) / np.maximum(np.abs(ba[mask]), 1e-12)
        assert float(np.max(rel)) < 0.01
    assert fitted.pieces is not None
    assert len(fitted.pieces) == 2
    data_mask = policy.continuum_fit_mask(energy)
    assert not data_mask[(energy >= 285.0) & (energy <= 310.0)].any()


def test_piecewise_erf_edge_matches_bare_atom_away_from_jump() -> None:
    energy = np.linspace(250.0, 370.0, 601)
    ba = bare_atom_beta("C27H18AlN3O3", energy, density=1.0)
    edge = StepEdge.from_bare_atom(energy, ba)
    model = edge.beta(energy)
    pre = (energy >= 250.0) & (energy <= 280.0)
    post = (energy >= 330.0) & (energy <= 370.0)
    for mask in (pre, post):
        rel = np.abs(model[mask] - ba[mask]) / np.maximum(np.abs(ba[mask]), 1e-12)
        assert float(np.max(rel)) < 0.01
    assert float(edge.steps["K"].energy.value) == pytest.approx(300.0, abs=0.5)
    assert edge.pieces is not None
    assert len(edge.pieces) == 2


def test_joint_polish_holds_piecewise_polynomials() -> None:
    energy = np.linspace(250.0, 370.0, 241)
    ba = bare_atom_beta("C27H18AlN3O3", energy, density=1.0)
    edge = StepEdge.from_bare_atom(energy, ba)
    peaks = PeakSet(
        [
            Peak.from_values(285.5, 0.45, 1.2e-3, label="pi"),
        ]
    )
    beta = edge.beta(energy) + peaks.beta(energy)
    polished_edge, polished_peaks, rmse = joint_polish(energy, beta, edge, peaks)
    assert polished_edge.pieces is edge.pieces
    assert len(polished_peaks) == 1
    assert np.isfinite(rmse)


def test_joint_polish_fits_k_edge_bridge_near_300_ev() -> None:
    energy = np.linspace(250.0, 370.0, 241)
    ba = bare_atom_beta("C27H18AlN3O3", energy, density=1.0)
    start = StepEdge.from_bare_atom(energy, ba)
    e_ba = float(start.pieces[0].pivot) if start.pieces is not None else 0.0
    assert e_ba < 286.0
    truth = start.replace_bridge(np.array([300.0]), np.array([1.2]))
    peaks = PeakSet(
        [
            Peak.from_values(285.5, 0.45, 1.2e-3, label="pi"),
        ]
    )
    beta = truth.beta(energy) + peaks.beta(energy)
    cons = RefineConstraints.for_edge("C", "K")
    polished_edge, _, _ = joint_polish(energy, beta, start, peaks, cons)
    assert polished_edge.pieces is start.pieces
    assert float(polished_edge.steps["K"].energy.value) == pytest.approx(300.0, abs=2.0)
    assert float(polished_edge.steps["K"].width.value) == pytest.approx(1.2, abs=0.5)
    assert float(polished_edge.steps["K"].energy.value) >= e_ba
    assert float(polished_edge.steps["K"].width.value) <= cons.max_step_width_ev + 1e-12
