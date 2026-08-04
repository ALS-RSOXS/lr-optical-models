"""Tests for iterative residual peak-growth strategies."""

from __future__ import annotations

import numpy as np

from optical_model import (
    Peak,
    PeakSet,
    RefineConstraints,
    StepEdge,
    grow_peaks_from_residual,
    window_rmse,
)


def _synthetic_l_edge_spectrum() -> tuple[np.ndarray, np.ndarray, StepEdge]:
    energy = np.linspace(930.0, 970.0, 401)
    edge = StepEdge.from_ionization_json(
        {
            "bkg": 2.0e-4,
            "slope": 0.0,
            "edges": {
                "l3": {
                    "edge_energy": 940.0,
                    "height": 4.0e-5,
                    "width": 1.0,
                    "decay": 0.0,
                },
                "l2": {
                    "edge_energy": 955.0,
                    "height": 5.0e-5,
                    "width": 1.0,
                    "decay": 0.0,
                },
            },
        }
    )
    truth = PeakSet(
        [
            Peak.from_values(933.5, 0.7, 1.2e-4, label="t0"),
            Peak.from_values(936.0, 0.9, 8.0e-5, label="t1"),
            Peak.from_values(948.0, 1.2, 6.0e-5, label="t2"),
            Peak.from_values(953.5, 0.8, 9.0e-5, label="t3"),
        ]
    )
    beta = edge.beta(energy) + truth.beta(energy)
    return energy, beta, edge


def test_greedy_one_recovers_multiple_lobes() -> None:
    energy, beta, edge = _synthetic_l_edge_spectrum()
    result = grow_peaks_from_residual(
        energy,
        beta,
        edge,
        strategy="greedy_one",
        constraints=RefineConstraints.unconstrained(),
        energy_window=(930.0, 970.0),
        max_peaks=8,
        max_iters=8,
        polish_each_iter=False,
        min_distance_ev=1.0,
        min_sep_from_existing_ev=1.0,
    )
    assert len(result.peaks) >= 3
    assert result.rmse < 0.5 * window_rmse(
        energy, beta, edge, PeakSet(), (930.0, 970.0)
    )


def test_thin_seed_grow_adds_peaks() -> None:
    energy, beta, edge = _synthetic_l_edge_spectrum()
    result = grow_peaks_from_residual(
        energy,
        beta,
        edge,
        strategy="thin_seed_grow",
        constraints=RefineConstraints.unconstrained(),
        n_thin_seed=2,
        max_peaks=8,
        max_iters=6,
        polish_each_iter=False,
        min_distance_ev=1.0,
        min_sep_from_existing_ev=1.0,
    )
    assert len(result.history) >= 1
    assert len(result.peaks) >= 2
    assert result.history[-1]["n_peaks"] >= result.history[0]["n_peaks"]


def test_post_polish_loop_accepts_seed() -> None:
    energy, beta, edge = _synthetic_l_edge_spectrum()
    seed = PeakSet(
        [
            Peak.from_values(933.5, 0.8, 1.0e-4, label="s0"),
            Peak.from_values(948.0, 1.0, 5.0e-5, label="s1"),
        ]
    )
    result = grow_peaks_from_residual(
        energy,
        beta,
        edge,
        strategy="post_polish_loop",
        seed_peaks=seed,
        constraints=RefineConstraints.unconstrained(),
        max_peaks=8,
        max_iters=4,
        min_distance_ev=1.0,
        min_sep_from_existing_ev=1.0,
    )
    assert len(result.peaks) >= 2
    assert np.isfinite(result.rmse)
