"""Tests for bookended multi-peak XRR film profiles."""

from __future__ import annotations

import numpy as np
import pytest

from optical_model import Peak, PeakSet
from optical_model.bookended_multi import (
    BookendedMultiPeakProfile,
    ooc_from_beta_delta,
    select_xrr_overlap_peaks,
    xrr_peak_coverage,
)


def test_ooc_from_beta_delta_isotropic() -> None:
    e = np.linspace(280.0, 290.0, 21)
    beta = np.exp(-0.5 * ((e - 285.0) / 0.4) ** 2)
    delta = 0.1 * (e - 285.0)
    anchor = ooc_from_beta_delta(e, beta, delta)
    n_xx, n_ixx, n_zz, n_izz = anchor.values_at(285.0)
    assert n_xx == pytest.approx(n_zz)
    assert n_ixx == pytest.approx(n_izz)
    assert n_ixx == pytest.approx(1.0, rel=1e-3)


def test_select_xrr_overlap_peaks_separates_clusters() -> None:
    peaks = PeakSet(
        [
            Peak.from_values(283.5, 0.3, 1.0, label="a"),
            Peak.from_values(283.7, 0.3, 0.9, label="b"),
            Peak.from_values(284.6, 0.4, 0.8, label="c"),
            Peak.from_values(286.4, 0.5, 0.7, label="d"),
            Peak.from_values(290.0, 1.0, 0.1, label="e"),
        ]
    )
    xrr = np.array([283.5, 284.5, 286.4])
    scores = xrr_peak_coverage(peaks, xrr)
    assert scores.shape == (5,)
    selected = select_xrr_overlap_peaks(peaks, xrr, n_select=3, min_sep_ev=0.9)
    labels = [p.label for p in selected]
    assert labels == ["a", "c", "d"] or set(labels) == {"a", "c", "d"}


def test_select_free_height_peaks_first_six_slice() -> None:
    from optical_model.bookended_multi import (
        height_fit_checkpoint_tag,
        select_free_height_peaks,
    )

    peaks = PeakSet(
        [Peak.from_values(280.0 + i, 0.3, 0.01, label=f"dft{i}") for i in range(10)]
    )
    selected = select_free_height_peaks(peaks, mode="slice", energy_slice=(0, 6))
    assert [p.label for p in selected] == [f"dft{i}" for i in range(6)]
    assert height_fit_checkpoint_tag("slice", selected, energy_slice=(0, 6)) == "first6"
    mid = select_free_height_peaks(peaks, mode="slice", energy_slice=(2, 8))
    assert [p.label for p in mid] == [f"dft{i}" for i in range(2, 8)]
    assert height_fit_checkpoint_tag("slice", mid, energy_slice=(2, 8)) == "slice_i2_8"
    by_label = select_free_height_peaks(
        peaks, mode="slice", labels=("dft2", "dft3", "dft4")
    )
    assert [p.label for p in by_label] == ["dft2", "dft3", "dft4"]


def test_full_optics_ooc_is_continuum_kk_plus_dawson() -> None:
    """Full OOC must KK continuum only; peaks use Dawson delta."""
    from optical_model import (
        OpticalModel,
        Peak,
        PeakSet,
        continuum_ooc,
        full_optics_ooc,
    )
    from optical_model.edge import Continuum, IonizationStep, StepEdge
    from optical_model.kk import delta_on_grid
    from optical_model.parameter import Parameter

    e = np.linspace(280.0, 290.0, 101)
    edge = StepEdge(
        continuum=Continuum(
            bkg=Parameter(1e-4, name="bkg", vary=False),
            slope=Parameter(0.0, name="slope", vary=False),
        ),
        steps={
            "K": IonizationStep(
                name="K",
                energy=Parameter(290.0, name="E", vary=False),
                height=Parameter(5e-4, name="H", vary=False),
                width=Parameter(0.5, name="w", vary=False),
            )
        },
    )
    peak = Peak.from_values(285.0, 0.4, 0.002, label="p0")
    optics = OpticalModel(
        chemical="C27H18AlN3O3",
        step_edge=edge,
        peaks=PeakSet([peak]),
    )
    full = full_optics_ooc(optics, e)
    cont_anchor = continuum_ooc(optics, e)
    idx = int(np.argmin(np.abs(e - 285.0)))
    d_f, b_f, _, _ = full.values_at(285.0)
    d_c, _, _, _ = cont_anchor.values_at(285.0)
    d_peak = float(optics.delta_analytic(np.array([285.0]))[0])
    assert b_f == pytest.approx(float(optics.beta(np.array([285.0]))[0]), rel=1e-6)
    assert d_f == pytest.approx(d_c + d_peak, rel=1e-5, abs=1e-9)
    d_wrong = float(delta_on_grid(e, optics.beta(e), optics.chemical, density=1.0)[idx])
    assert abs(d_f - d_wrong) > 1e-7


def test_bookend_height_seeds_track_density() -> None:
    from optical_model.bookended_multi import bookend_height_seeds

    hv, hb, hs = bookend_height_seeds(
        [0.002, 0.001],
        density_vac=0.5,
        density_bulk=1.2,
        density_si=0.8,
    )
    assert hv == pytest.approx([0.001, 0.0005])
    assert hb == pytest.approx([0.0024, 0.0012])
    assert hs == pytest.approx([0.0016, 0.0008])


def test_height_fit_snapshot_roundtrip(tmp_path) -> None:
    from optical_model import MultiPeakHeightFitSnapshot

    snap = MultiPeakHeightFitSnapshot(
        peak_labels=["a", "b"],
        free_labels=["a"],
        amplitudes=[0.1, 0.2],
        height_vac=[0.05, 0.1],
        height_bulk=[0.12, 0.24],
        height_si=[0.08, 0.16],
        height_vac_seed=[0.05, 0.1],
        height_bulk_seed=[0.12, 0.24],
        height_si_seed=[0.08, 0.16],
        density_vac=0.5,
        density_bulk=1.2,
        density_si=0.8,
        chi2_initial=10.0,
        chi2_fit=5.0,
        chi2_fused=9.5,
        n_select=1,
        de={"method": "differential_evolution"},
        structure_path="structure.pkl",
        created_utc="2026-01-01T00:00:00+00:00",
    )
    pkl = tmp_path / "fit.pkl"
    js = tmp_path / "fit.json"
    snap.save(pkl, json_path=js)
    loaded = MultiPeakHeightFitSnapshot.load(pkl)
    assert loaded.free_labels == ["a"]
    assert loaded.chi2_fit == 5.0
    assert js.exists()


def test_apply_experiment_corrections_relinks_after_freeze() -> None:
    """Re-applying corrections must clear links without setp(vary) failures."""
    from refloxide.instrument import ExperimentCorrections

    from optical_model import MultiPeakHeightFitSnapshot

    energies = [250.0, 283.5, 284.5]
    corr = ExperimentCorrections(energies=energies)

    class _Model:
        def __init__(self, corrections: ExperimentCorrections) -> None:
            self.corrections = corrections
            self.energy_offset = corrections.energy_offset

        def ensure_energies(self, values: list[float]) -> None:
            self.corrections.ensure_energies(values)

        @property
        def scale_s(self):
            return self.corrections.field_view("scale_s")

        @property
        def scale_p(self):
            return self.corrections.field_view("scale_p")

        @property
        def theta_offset_s(self):
            return self.corrections.field_view("theta_offset_s")

        @property
        def theta_offset_p(self):
            return self.corrections.field_view("theta_offset_p")

    snap = MultiPeakHeightFitSnapshot(
        peak_labels=["a"],
        free_labels=["a"],
        amplitudes=[0.1],
        height_vac=[0.05],
        height_bulk=[0.12],
        height_si=[0.08],
        height_vac_seed=[0.05],
        height_bulk_seed=[0.12],
        height_si_seed=[0.08],
        density_vac=0.5,
        density_bulk=1.2,
        density_si=0.8,
        chi2_initial=10.0,
        chi2_fit=5.0,
        chi2_fused=9.5,
        n_select=1,
        de={},
        structure_path="structure.pkl",
        created_utc="2026-01-01T00:00:00+00:00",
        energy_offset=0.05,
        scale_s=0.7,
        scale_p=0.8,
        theta_s=-0.1,
        theta_p=0.02,
    )
    model = _Model(corr)
    snap.apply_experiment_corrections(model, energies)
    assert model.scale_s.at(283.5).constraint is not None
    snap.apply_experiment_corrections(model, energies)
    assert float(model.energy_offset.value) == pytest.approx(0.05)
    assert float(model.scale_s.at(250.0).value) == pytest.approx(0.7)
    assert model.scale_s.at(284.5).constraint is not None
    assert float(model.scale_s.at(284.5).value) == pytest.approx(0.7)


def test_multi_peak_recovers_full_construct_at_uniform_density() -> None:
    """rho * n_full == rho * n_cont + sum (rho A) * n_unit for all peaks."""
    from optical_model import (
        OpticalModel,
        Peak,
        PeakSet,
        bookend_height_seeds,
        continuum_ooc,
        full_optics_ooc,
        peak_unit_ooc,
    )
    from optical_model.bookended_multi import BookendedMultiPeakProfile
    from optical_model.edge import Continuum, IonizationStep, StepEdge
    from optical_model.parameter import Parameter

    e = np.linspace(280.0, 290.0, 81)
    edge = StepEdge(
        continuum=Continuum(
            bkg=Parameter(1e-4, name="bkg", vary=False),
            slope=Parameter(0.0, name="slope", vary=False),
        ),
        steps={
            "K": IonizationStep(
                name="K",
                energy=Parameter(290.0, name="E", vary=False),
                height=Parameter(5e-4, name="H", vary=False),
                width=Parameter(0.5, name="w", vary=False),
            )
        },
    )
    peaks = PeakSet(
        [
            Peak.from_values(284.5, 0.35, 0.0015, label="a"),
            Peak.from_values(286.0, 0.45, 0.0010, label="b"),
        ]
    )
    optics = OpticalModel(
        chemical="C27H18AlN3O3",
        step_edge=edge,
        peaks=peaks,
    )
    rho = 1.4
    amps = [float(p.amplitude.value) for p in peaks]
    hv, hb, hs = bookend_height_seeds(
        amps, density_vac=rho, density_bulk=rho, density_si=rho
    )
    profile = BookendedMultiPeakProfile(
        continuum_ooc=continuum_ooc(optics, e),
        peak_oocs=[peak_unit_ooc(p, e) for p in peaks],
        total_thick=100.0,
        surface_roughness=5.0,
        density_bulk=rho,
        density_si=rho,
        density_vac=rho,
        height_bulk=hb,
        height_si=hs,
        height_vac=hv,
        peak_labels=[p.label for p in peaks],
        tau_si=8.0,
        tau_vac=8.0,
        num_slabs=12,
        energy=285.0,
    )
    full = full_optics_ooc(optics, e)
    d_f, b_f, _, _ = full.values_at(285.0)
    tensor = profile.tensor(285.0)
    n_mid = tensor[len(tensor) // 2, 0, 0]
    assert float(n_mid.real) == pytest.approx(rho * float(d_f), rel=1e-5, abs=1e-10)
    assert float(n_mid.imag) == pytest.approx(rho * float(b_f), rel=1e-5, abs=1e-10)


def test_height_perturbation_changes_tensor() -> None:
    e = np.linspace(280.0, 290.0, 41)
    cont = ooc_from_beta_delta(e, np.full_like(e, 0.01), np.full_like(e, 0.001))
    peak = ooc_from_beta_delta(
        e,
        np.exp(-0.5 * ((e - 285.0) / 0.3) ** 2),
        np.zeros_like(e),
    )
    profile = BookendedMultiPeakProfile(
        continuum_ooc=cont,
        peak_oocs=[peak],
        total_thick=100.0,
        surface_roughness=5.0,
        density_bulk=1.0,
        density_si=1.0,
        density_vac=1.0,
        height_bulk=[1.0],
        height_si=[1.0],
        height_vac=[2.0],
        tau_si=10.0,
        tau_vac=10.0,
        num_slabs=20,
        energy=285.0,
    )
    t0 = profile.tensor(285.0)
    profile.height_vac[0].value = 0.0
    t1 = profile.tensor(285.0)
    assert t0.shape == (20, 3, 3)
    assert np.max(np.abs(t0[:, 0, 0].imag)) > np.max(np.abs(t1[:, 0, 0].imag))
