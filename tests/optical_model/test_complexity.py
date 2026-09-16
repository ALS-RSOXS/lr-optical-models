"""Tests for AIC/BIC peak-complexity selection."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from optical_model import (
    ConstructionPolicy,
    Peak,
    PeakSet,
    RefineConstraints,
    StepEdge,
    count_free_parameters,
    drop_most_overlapping_peak,
    gaussian_ic,
    peak_pairwise_overlap,
    select_peak_complexity,
)
from optical_model.complexity import masked_rss
from optical_model.materials import CU
from optical_model.normalize import AffineNorm
from optical_model.refine import NormalizedNexafs


def test_gaussian_ic_ranks_lower_rss_better_at_fixed_k() -> None:
    low = gaussian_ic(1.0, n_obs=100, n_params=5)
    high = gaussian_ic(4.0, n_obs=100, n_params=5)
    assert low.aic < high.aic
    assert low.bic < high.bic


def test_gaussian_ic_penalizes_extra_parameters() -> None:
    base = gaussian_ic(1.0, n_obs=100, n_params=5)
    richer = gaussian_ic(1.0, n_obs=100, n_params=8)
    assert richer.aic > base.aic
    assert richer.bic > base.bic
    assert richer.bic - base.bic > richer.aic - base.aic


def test_count_free_parameters_locations_open() -> None:
    edge = StepEdge.for_element("Cu", edge="L")
    peaks = PeakSet([Peak.from_values(934.0, 0.8, 1e-5, label="a")])
    fixed = RefineConstraints.unconstrained()
    opened = RefineConstraints(location_window_ev=0.3)
    assert (
        count_free_parameters(edge, peaks, opened)
        == count_free_parameters(edge, peaks, fixed) + 1
    )


def test_peak_pairwise_overlap_drops_redundant_pair_first() -> None:
    energy = np.linspace(930.0, 940.0, 401)
    peaks = PeakSet(
        [
            Peak.from_values(933.0, 0.8, 2.0e-5, label="a"),
            Peak.from_values(933.15, 0.8, 2.0e-5, label="b"),
            Peak.from_values(938.0, 0.8, 2.0e-5, label="c"),
        ]
    )
    scores = peak_pairwise_overlap(energy, peaks)
    assert scores.shape == (3,)
    assert float(np.argmin(scores)) == 2
    kept, dropped_o = drop_most_overlapping_peak(energy, peaks)
    assert len(kept) == 2
    assert dropped_o == float(np.max(scores))
    kept_labels = {p.label for p in kept}
    assert "c" in kept_labels
    assert kept_labels & {"a", "b"}


def test_drop_most_overlapping_tie_breaks_lower_energy() -> None:
    energy = np.linspace(930.0, 940.0, 201)
    peaks = PeakSet(
        [
            Peak.from_values(934.0, 1.0, 1.0e-5, label="lo"),
            Peak.from_values(936.0, 1.0, 1.0e-5, label="hi"),
        ]
    )
    kept, _ = drop_most_overlapping_peak(energy, peaks)
    assert len(kept) == 1
    assert kept[0].label == "hi"


def test_select_peak_complexity_overlap_ladder_runs_to_one() -> None:
    rng = np.random.default_rng(1)
    energy = np.linspace(930.0, 968.0, 400)
    edge = StepEdge.for_element("Cu", edge="L")
    scale = 1e-2 / float(edge.continuum.bkg.value)
    edge = StepEdge.from_ionization_json(edge.to_ionization_dict(), scale=scale)
    true = PeakSet(
        [
            Peak.from_values(933.5, 0.7, 4.0e-5, label="t0"),
            Peak.from_values(933.7, 0.7, 3.5e-5, label="t_overlap"),
            Peak.from_values(935.0, 0.9, 2.5e-5, label="t1"),
            Peak.from_values(954.5, 1.0, 2.0e-5, label="t2"),
        ]
    )
    beta = edge.beta(energy) + true.beta(energy)
    beta = beta + rng.normal(0.0, 5.0e-7, size=energy.shape)
    data = NormalizedNexafs(
        material="cu",
        chemical="Cu",
        affine=AffineNorm(scale=1.0, shift=0.0),
        energy=energy,
        beta=beta,
        energy_bkg=energy,
        beta_bkg=edge.beta(energy),
        energy_oc=energy,
        beta_oc=beta,
        delta_oc=np.zeros_like(beta),
        bare_atom=edge.beta(energy),
    )
    policy = ConstructionPolicy.for_edge(**CU).with_constraints(
        RefineConstraints.for_edge("Cu", "L")
    )
    policy = replace(
        policy,
        exclude_windows=(),
        min_peak_energy_ev=932.0,
        resonance_window=(932.0, 968.0),
        scratch_peak_locations_ev=(933.5, 933.7, 935.0, 954.5),
    )
    result = select_peak_complexity(
        policy,
        data=data,
        criterion="bic",
        max_peaks=8,
        patience=3,
        seed="scratch",
        width_guess_ev=0.8,
    )
    assert len(result.overlap_ladder) >= 2
    ns = [c.n_peaks for c in result.overlap_ladder]
    assert ns[0] == max(ns)
    assert ns[-1] == 1
    assert ns == sorted(ns, reverse=True)
    assert "overlap" in result.path.columns
    assert result.selected.n_peaks == result.best_bic.n_peaks


def test_select_peak_complexity_synthetic_recovers_few_peaks() -> None:
    rng = np.random.default_rng(0)
    energy = np.linspace(930.0, 968.0, 400)
    edge = StepEdge.for_element("Cu", edge="L")
    scale = 1e-2 / float(edge.continuum.bkg.value)
    edge = StepEdge.from_ionization_json(edge.to_ionization_dict(), scale=scale)
    true = PeakSet(
        [
            Peak.from_values(933.5, 0.7, 4.0e-5, label="t0"),
            Peak.from_values(935.0, 0.9, 2.5e-5, label="t1"),
            Peak.from_values(954.5, 1.0, 2.0e-5, label="t2"),
        ]
    )
    beta = edge.beta(energy) + true.beta(energy)
    beta = beta + rng.normal(0.0, 5.0e-7, size=energy.shape)
    data = NormalizedNexafs(
        material="cu",
        chemical="Cu",
        affine=AffineNorm(scale=1.0, shift=0.0),
        energy=energy,
        beta=beta,
        energy_bkg=energy,
        beta_bkg=edge.beta(energy),
        energy_oc=energy,
        beta_oc=beta,
        delta_oc=np.zeros_like(beta),
        bare_atom=edge.beta(energy),
    )
    policy = ConstructionPolicy.for_edge(**CU).with_constraints(
        RefineConstraints.for_edge("Cu", "L")
    )
    policy = replace(
        policy,
        exclude_windows=(),
        min_peak_energy_ev=932.0,
        resonance_window=(932.0, 968.0),
        scratch_peak_locations_ev=(933.5, 935.0, 954.5),
        anchors=policy.anchors,
    )
    result = select_peak_complexity(
        policy,
        data=data,
        criterion="bic",
        max_peaks=8,
        patience=3,
        seed="scratch",
        width_guess_ev=0.8,
    )
    assert result.best_aic.n_peaks >= 1
    assert result.best_bic.n_peaks >= 1
    assert result.selected.n_peaks == result.best_bic.n_peaks
    assert result.criterion == "bic"
    assert result.best_bic.n_peaks <= 6
    aic_pick = select_peak_complexity(
        policy,
        data=data,
        criterion="aic",
        max_peaks=8,
        patience=3,
        seed="scratch",
    )
    assert aic_pick.selected.n_peaks == aic_pick.best_aic.n_peaks
    rss = result.path.sort_values("n_peaks")["rss"].to_numpy()
    assert np.all(np.diff(rss) <= 1e-18 + 1e-6 * np.max(rss))


def test_masked_rss_zero_for_perfect_model() -> None:
    energy = np.linspace(930.0, 940.0, 50)
    edge = StepEdge.for_element("Cu", edge="L")
    peaks = PeakSet([Peak.from_values(933.0, 0.8, 1e-5)])
    beta = edge.beta(energy) + peaks.beta(energy)
    mask = np.ones(energy.shape, dtype=bool)
    rss, n_obs = masked_rss(energy, beta, edge, peaks, mask)
    assert n_obs == energy.size
    assert rss < 1e-30
