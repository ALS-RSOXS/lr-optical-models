"""Tests for DFT cluster seeds and ionization-potential step bridges."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from optical_model import (
    PeakSet,
    RefineConstraints,
    apply_shared_peak_locations,
    bare_atom_beta,
    load_ionization_step_params,
    peaks_from_dft_clusters,
    refine_peaks_staged,
    step_edge_from_ionization,
)
from optical_model.peak_set import SQRT2 as PEAK_SQRT2
from optical_model.peak_set import Peak


@pytest.fixture
def ionization_csv(tmp_path: Path) -> Path:
    path = tmp_path / "ionization_energies.csv"
    pd.DataFrame(
        {
            "site": ["C1", "C2", "C3"],
            "ionization_potential_ev": [290.0, 291.0, 292.0],
        }
    ).to_csv(path, index=False)
    return path


@pytest.fixture
def dft_csv(tmp_path: Path) -> Path:
    path = tmp_path / "dft_clusters.csv"
    pd.DataFrame(
        {
            "cluster_id": [1, 0, 2],
            "energy_ev": [285.0, 284.0, 290.0],
            "amplitude": [0.02, 0.01, 0.03],
            "sigma_ev": [0.25, 0.20, 0.50],
            "theta_deg": [70.0, 71.0, 45.0],
        }
    ).to_csv(path, index=False)
    return path


def test_load_ionization_step_params_mean_and_population_std(
    ionization_csv: Path,
) -> None:
    center, width = load_ionization_step_params(ionization_csv)
    assert center == pytest.approx(291.0)
    assert width == pytest.approx(np.std([290.0, 291.0, 292.0], ddof=0))


def test_load_ionization_step_params_rejects_single_site(tmp_path: Path) -> None:
    path = tmp_path / "one.csv"
    pd.DataFrame({"ionization_potential_ev": [290.0]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="at least two"):
        load_ionization_step_params(path)


def test_peaks_from_dft_clusters_converts_sigma_and_sorts(dft_csv: Path) -> None:
    peaks = peaks_from_dft_clusters(dft_csv)
    assert len(peaks) == 3
    energies = [float(p.energy.value) for p in peaks]
    assert energies == pytest.approx([284.0, 285.0, 290.0])
    assert [p.label for p in peaks] == ["dft0", "dft1", "dft2"]
    widths = [float(p.width.value) for p in peaks]
    expected = [0.20 * PEAK_SQRT2, 0.25 * PEAK_SQRT2, 0.50 * PEAK_SQRT2]
    assert widths == pytest.approx(expected)
    assert float(peaks[0].theta.value) == pytest.approx(71.0)


def test_step_edge_from_ionization_sets_bridge() -> None:
    energy = np.linspace(250.0, 370.0, 241)
    ba = bare_atom_beta("C27H18AlN3O3", energy, density=1.0)
    center, width = 290.8117633333334, 0.6950830662270361
    edge = step_edge_from_ionization(energy, ba, center, width)
    assert edge.pieces is not None
    assert float(edge.steps["K"].energy.value) == pytest.approx(center)
    assert float(edge.steps["K"].width.value) == pytest.approx(width)
    pivot = float(edge.pieces[0].pivot)
    assert pivot < center


def test_heights_only_keeps_dft_energies_and_widths(
    dft_csv: Path, ionization_csv: Path
) -> None:
    energy = np.linspace(280.0, 320.0, 401)
    ba = bare_atom_beta("C", energy, density=1.0)
    center, width = load_ionization_step_params(ionization_csv)
    edge = step_edge_from_ionization(energy, ba, center, width)
    seeds = peaks_from_dft_clusters(dft_csv)
    beta = edge.beta(energy) + PeakSet(
        [
            Peak.from_values(
                float(p.energy.value),
                float(p.width.value),
                float(p.amplitude.value) * 1.5,
                label=p.label,
                theta=float(p.theta.value),
            )
            for p in seeds
        ]
    ).beta(energy)
    polished_edge, polished, _ = apply_shared_peak_locations(
        energy,
        beta,
        edge,
        seeds,
        constraints=RefineConstraints.for_edge("C", "K"),
        heights_only=True,
        freeze_step=True,
    )
    src_e = np.array([float(p.energy.value) for p in seeds])
    src_w = np.array([float(p.width.value) for p in seeds])
    out_e = np.array([float(p.energy.value) for p in polished])
    out_w = np.array([float(p.width.value) for p in polished])
    np.testing.assert_allclose(out_e, src_e, atol=1e-9)
    np.testing.assert_allclose(out_w, src_w, atol=1e-9)
    assert float(polished_edge.steps["K"].energy.value) == pytest.approx(center)
    assert float(polished_edge.steps["K"].width.value) == pytest.approx(width)


def test_refine_peaks_staged_preserves_order_and_freezes_step(
    dft_csv: Path, ionization_csv: Path
) -> None:
    energy = np.linspace(280.0, 320.0, 401)
    ba = bare_atom_beta("C", energy, density=1.0)
    center, width = load_ionization_step_params(ionization_csv)
    edge = step_edge_from_ionization(energy, ba, center, width)
    seeds = peaks_from_dft_clusters(dft_csv)
    truth = PeakSet(
        [
            Peak.from_values(
                float(p.energy.value) + 0.05,
                float(p.width.value) * 1.15,
                float(p.amplitude.value) * 1.8,
                label=p.label,
                theta=float(p.theta.value),
            )
            for p in seeds
        ]
    )
    beta = edge.beta(energy) + truth.beta(energy)
    result = refine_peaks_staged(
        energy,
        beta,
        edge,
        seeds,
        constraints=RefineConstraints.for_edge("C", "K"),
        energy_window_ev=0.2,
        energy_window_post_ev=2.0,
        energy_window_final_ev=0.3,
        energy_window_final_post_ev=3.0,
    )
    assert list(result.rmse) == ["heights", "widths", "energies", "full"]
    assert set(result.peaks_by_stage) == set(result.rmse)
    assert result.rmse["full"] <= result.rmse["heights"] + 1e-12
    assert float(result.step_edge.steps["K"].energy.value) == pytest.approx(center)
    assert float(result.step_edge.steps["K"].width.value) == pytest.approx(width)
    labels = [p.label for p in result.peaks]
    assert labels == [p.label for p in seeds]
    energies = np.array([float(p.energy.value) for p in result.peaks])
    assert np.all(np.diff(energies) >= 0.0)
    seed_e = np.array([float(p.energy.value) for p in seeds])
    seed_w = np.array([float(p.width.value) for p in seeds])
    out_e = energies
    out_w = np.array([float(p.width.value) for p in result.peaks])
    height_stage = result.peaks_by_stage["heights"]
    np.testing.assert_allclose(
        [float(p.energy.value) for p in height_stage],
        seed_e,
        atol=1e-9,
    )
    np.testing.assert_allclose(
        [float(p.width.value) for p in height_stage],
        seed_w,
        atol=1e-9,
    )
    width_stage = result.peaks_by_stage["widths"]
    np.testing.assert_allclose(
        [float(p.energy.value) for p in width_stage],
        seed_e,
        atol=1e-9,
    )
    assert not np.allclose(out_w, seed_w, rtol=0.01)
    post = seed_e >= float(center)
    pre = ~post
    if np.any(pre):
        assert np.max(np.abs(out_e[pre] - seed_e[pre])) <= 0.3 + 1e-6
    if np.any(post):
        assert np.max(np.abs(out_e[post] - seed_e[post])) <= 3.0 + 1e-6
    hard = RefineConstraints.for_edge("C", "K").width_law.hard_caps(seed_e, center)
    assert np.all(out_w <= hard + 1e-9)
