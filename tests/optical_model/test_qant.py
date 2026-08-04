"""Tests for QANT export loading and density scale."""

from __future__ import annotations

import numpy as np

from optical_model import (
    QantExport,
    load_qant_export,
    normalize_to_bare_atom,
    optical_model_from_qant,
    window_rmse,
)
from utils.helpers.io import read_oc


def test_load_qant_export_includes_density_scale() -> None:
    export = load_qant_export("cu")
    assert isinstance(export, QantExport)
    assert export.density_scale > 0.0
    assert len(export.peak_table) > 0
    assert "edges" in export.edge_payload


def test_optical_model_from_qant_uses_original_peaks_and_scale() -> None:
    export = load_qant_export("cu")
    model = optical_model_from_qant("cu", "Cu")
    assert len(model.peaks) == len(export.peak_table)
    assert model.density_scale is not None
    np.testing.assert_allclose(
        float(model.density_scale.value), export.density_scale, rtol=1e-10
    )
    first_h = float(model.peaks.sort_by_energy()[0].amplitude.value)
    table_h = float(export.peak_table.sort_values("location").iloc[0]["height"])
    np.testing.assert_allclose(first_h, table_h, rtol=1e-10)


def test_optical_model_from_qant_can_refit_density_on_normalized_beta() -> None:
    df_beta = read_oc("cu", "exp", "beta")
    affine = normalize_to_bare_atom(
        "Cu", df_beta["energy"].to_numpy(), df_beta["beta"].to_numpy()
    )
    energy = df_beta["energy"].to_numpy()
    beta = affine.apply(df_beta["beta"].to_numpy())
    archived = optical_model_from_qant("cu", "Cu")
    aligned = optical_model_from_qant(
        "cu",
        "Cu",
        energy=energy,
        beta=beta,
        refit_density_scale=True,
        energy_window=(930.0, 970.0),
    )
    assert aligned.density_scale is not None
    assert float(aligned.density_scale.value) > 0.0
    rmse_arch = window_rmse(
        energy, beta, archived.step_edge, archived.peaks, (930.0, 970.0)
    )
    # archived density_scale multiplies total beta; compare via model.beta
    rmse_arch = float(np.sqrt(np.mean((archived.beta(energy) - beta) ** 2)))
    rmse_fit = float(np.sqrt(np.mean((aligned.beta(energy) - beta) ** 2)))
    assert rmse_fit <= rmse_arch + 1e-12
