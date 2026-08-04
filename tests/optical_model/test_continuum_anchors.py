"""Tests for continuum bare-atom anchor regions."""

from __future__ import annotations

import numpy as np

from optical_model import (
    ContinuumAnchorRegions,
    StepEdge,
    bare_atom_beta,
    normalize_to_bare_atom,
)
from utils.helpers.io import read_oc


def test_continuum_anchor_defaults_cover_far_pre_post() -> None:
    anchors = ContinuumAnchorRegions.defaults_cu_l_edge()
    energy = np.linspace(900.0, 1020.0, 241)
    ba_mask = anchors.bare_atom_mask(energy)
    assert ba_mask[(energy >= 905) & (energy <= 915)].all()
    assert ba_mask[(energy >= 980) & (energy <= 1000)].all()
    assert not ba_mask[(energy >= 940) & (energy <= 960)].any()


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
    anchors = ContinuumAnchorRegions.defaults_cu_l_edge()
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
