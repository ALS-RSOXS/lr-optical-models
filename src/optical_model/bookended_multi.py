"""Bookended film with continuum density plus per-peak height profiles.

Extends the single-OOC ``BookendedOrientationProfile`` idea so resonant peak
heights can vary independently at the vacuum, bulk, and Si-facing bookends
while sharing geometry (``tau_*``, ``total_thick``, roughness). Wrap with
:class:`MultiPeakFilmComponent` for ``ReflectModel`` composition.
"""

from __future__ import annotations

import json
import pickle
from collections.abc import Sequence
from dataclasses import MISSING, asdict, dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from refloxide.model import MultiRowComponent
from refloxide.pxr.energy.bookended import (
    adaptive_microslab_thicknesses,
    density_profile_bookended,
)
from refloxide.pxr.energy.ooc import OocAnchor
from refnx.analysis import Parameters, possibly_create_parameter

from .optics import OpticalModel
from .peak_set import Peak, PeakSet

_MIN_OOC_GRID = 2


def ooc_from_beta_delta(
    energy: np.ndarray,
    beta: np.ndarray,
    delta: np.ndarray,
    *,
    interp: str = "linear",
) -> OocAnchor:
    """Build an isotropic ``OocAnchor`` from beta/delta tables.

    Parameters
    ----------
    energy : numpy.ndarray
        Photon energies (eV), strictly increasing.
    beta : numpy.ndarray
        Imaginary refractive index ``n_i`` on ``energy`` (unit-density scale).
    delta : numpy.ndarray
        Real refractive decrement ``delta`` on ``energy`` (unit-density scale).
    interp : {"linear", "pchip"}, optional
        Anchor interpolation mode.

    Returns
    -------
    OocAnchor
        Isotropic tensor table (``n_zz = n_xx``, ``n_izz = n_ixx``).
    """
    e = np.asarray(energy, dtype=float)
    b = np.asarray(beta, dtype=float)
    d = np.asarray(delta, dtype=float)
    if e.ndim != 1 or e.size < _MIN_OOC_GRID:
        raise ValueError("energy must be a 1-D grid with at least 2 points")
    if b.shape != e.shape or d.shape != e.shape:
        raise ValueError("beta and delta must match energy shape")
    frame = pd.DataFrame(
        {
            "energy": e,
            "n_xx": d,
            "n_ixx": b,
            "n_zz": d,
            "n_izz": b,
        }
    )
    return OocAnchor.from_dataframe(frame, interp=interp)


def full_optics_ooc(optics: OpticalModel, energy: np.ndarray) -> OocAnchor:
    """Unit-density full building-block OOC (continuum + all peaks).

    Continuum / step-edge beta is Kramers-Kronig transformed once. Resonant
    peak delta uses the analytic Dawson partners (no KK on the oscillators),
    matching the rest of this package.

    Parameters
    ----------
    optics : OpticalModel
        Refined building-block model.
    energy : numpy.ndarray
        Photon-energy grid (eV).

    Returns
    -------
    OocAnchor
        Isotropic ``delta`` / ``beta`` table at density 1.
    """
    from .kk import delta_on_grid

    e = np.asarray(energy, dtype=float)
    beta_cont = np.asarray(optics.background_beta(e), dtype=float)
    delta_cont = delta_on_grid(e, beta_cont, optics.chemical, density=1.0)
    beta = np.asarray(optics.beta(e), dtype=float)
    delta = delta_cont + np.asarray(optics.delta_analytic(e), dtype=float)
    return ooc_from_beta_delta(e, beta, delta)


def continuum_ooc(optics: OpticalModel, energy: np.ndarray) -> OocAnchor:
    """Unit-density continuum OOC from a building-block model.

    Runs kkcalc2 **once** for the continuum beta on ``energy``. Callers must
    treat the returned anchor as immutable during XRR fitting so KK is never
    repeated inside the residual loop.

    Parameters
    ----------
    optics : OpticalModel
        Building-block model; only ``background_beta`` enters the table.
    energy : numpy.ndarray
        Photon-energy grid (eV).

    Returns
    -------
    OocAnchor
        Continuum beta plus KK delta of that continuum alone.
    """
    from .kk import delta_on_grid

    e = np.asarray(energy, dtype=float)
    beta = np.asarray(optics.background_beta(e), dtype=float)
    delta = delta_on_grid(e, beta, optics.chemical, density=1.0)
    return ooc_from_beta_delta(e, beta, delta)


def peak_unit_ooc(
    peak: Peak,
    energy: np.ndarray,
    *,
    energy_offset: float = 0.0,
    density_scale: float = 1.0,
) -> OocAnchor:
    """OocAnchor for one oscillator with amplitude scaled out (unit height).

    Uses analytic beta / Dawson delta only — **no KK**. Pair with bookended
    heights ``h = rho_bookend * A_DFT`` so
    ``rho * n_cont + sum h_k n_k`` recovers ``rho * n_full`` when every
    oscillator is present at its DFT amplitude. Apply the same
    ``energy_offset`` / ``density_scale`` as the parent ``OpticalModel``.

    Parameters
    ----------
    peak : Peak
        Oscillator; resonance energy and width are frozen into the table.
    energy : numpy.ndarray
        Photon-energy grid (eV), before ``energy_offset``.
    energy_offset : float, optional
        Added to ``energy`` before evaluating the oscillator (eV).
    density_scale : float, optional
        Global amplitude scale matching ``OpticalModel.density_scale``.

    Returns
    -------
    OocAnchor
        Analytic beta/Dawson-delta shape at amplitude 1 (after scale).
    """
    amp = float(peak.amplitude.value)
    if amp == 0.0:
        raise ValueError(f"peak {peak.label!r} has zero amplitude")
    e = np.asarray(energy, dtype=float) + float(energy_offset)
    scale = float(density_scale) / amp
    beta = scale * np.asarray(peak.beta(e), dtype=float)
    delta = scale * np.asarray(peak.delta(e), dtype=float)
    return ooc_from_beta_delta(np.asarray(energy, dtype=float), beta, delta)


def peak_amplitude_ooc(
    peak: Peak,
    energy: np.ndarray,
    *,
    energy_offset: float = 0.0,
    density_scale: float = 1.0,
) -> OocAnchor:
    """OOC for one oscillator including its refined amplitude (no KK).

    Parameters
    ----------
    peak : Peak
        Oscillator; energy, width, and amplitude are frozen into the table.
    energy : numpy.ndarray
        Photon-energy grid (eV), before ``energy_offset``.
    energy_offset : float, optional
        Added to ``energy`` before evaluating the oscillator (eV).
    density_scale : float, optional
        Global amplitude scale matching ``OpticalModel.density_scale``.

    Returns
    -------
    OocAnchor
        Analytic beta/Dawson-delta at the refined amplitude (after scale).
    """
    e = np.asarray(energy, dtype=float) + float(energy_offset)
    scale = float(density_scale)
    beta = scale * np.asarray(peak.beta(e), dtype=float)
    delta = scale * np.asarray(peak.delta(e), dtype=float)
    return ooc_from_beta_delta(np.asarray(energy, dtype=float), beta, delta)


def bookend_height_seeds(
    amplitudes: Sequence[float],
    *,
    density_vac: float,
    density_bulk: float,
    density_si: float,
) -> tuple[list[float], list[float], list[float]]:
    """Seed bookend heights so peaks track continuum density at DFT amplitudes.

    For each oscillator amplitude ``A_k``, returns
    ``(rho_vac * A_k, rho_bulk * A_k, rho_si * A_k)``. With unit-height peak
    OOCs this recovers ``rho(z) * n_full(E)`` when every peak is present.

    Parameters
    ----------
    amplitudes : sequence of float
        DFT-refined peak amplitudes ``A_k``.
    density_vac, density_bulk, density_si : float
        Continuum density bookends (g/cm^3).

    Returns
    -------
    tuple of list of float
        ``(height_vac, height_bulk, height_si)`` each length ``len(amplitudes)``.
    """
    amps = [float(a) for a in amplitudes]
    return (
        [float(density_vac) * a for a in amps],
        [float(density_bulk) * a for a in amps],
        [float(density_si) * a for a in amps],
    )


def xrr_peak_coverage(
    peaks: PeakSet,
    xrr_energies: np.ndarray,
) -> np.ndarray:
    """Score each peak by unit-amplitude beta+delta strength at XRR energies.

    Divides out the refined amplitude so selection ranks spectral placement
    (overlap with the XRR grid), not absolute oscillator strength.

    Parameters
    ----------
    peaks : PeakSet
        Candidate oscillators.
    xrr_energies : numpy.ndarray
        Measured XRR photon energies (eV).

    Returns
    -------
    numpy.ndarray
        Length ``len(peaks)``. Entry ``i`` is
        ``sum_E (beta_i(E)^2 + delta_i(E)^2) / amp_i^2`` over ``xrr_energies``.
    """
    e = np.asarray(xrr_energies, dtype=float)
    scores = []
    for peak in peaks:
        amp = float(peak.amplitude.value)
        if amp == 0.0:
            scores.append(0.0)
            continue
        beta = np.asarray(peak.beta(e), dtype=float) / amp
        delta = np.asarray(peak.delta(e), dtype=float) / amp
        scores.append(float(np.sum(beta**2 + delta**2)))
    return np.asarray(scores, dtype=float)


def select_xrr_overlap_peaks(
    peaks: PeakSet,
    xrr_energies: np.ndarray,
    *,
    n_select: int = 3,
    min_sep_ev: float = 0.35,
    max_de_ev: float = 1.25,
    min_amplitude: float = 1e-6,
) -> PeakSet:
    """Pick ``n_select`` peaks with strongest XRR beta/delta coverage.

    Greedy by unit-amplitude coverage with a minimum resonance separation so
    the selection does not collapse onto one spectral cluster. Candidates must
    lie within ``max_de_ev`` of at least one probe energy and keep a meaningful
    refined amplitude.

    Parameters
    ----------
    peaks : PeakSet
        Full refined oscillator set.
    xrr_energies : numpy.ndarray
        Measured XRR energies (eV); typically the resonant subset.
    n_select : int, optional
        Number of peaks to keep.
    min_sep_ev : float, optional
        Minimum |E_i - E_j| between selected resonances.
    max_de_ev : float, optional
        Maximum |E_peak - E_xrr| for a peak to be eligible.
    min_amplitude : float, optional
        Drop near-zero oscillators left over from staged refine.

    Returns
    -------
    PeakSet
        Selected peaks sorted by ascending energy.
    """
    if n_select < 1:
        raise ValueError("n_select must be >= 1")
    e_xrr = np.asarray(xrr_energies, dtype=float)
    scores = xrr_peak_coverage(peaks, e_xrr)
    ranked = sorted(
        enumerate(peaks),
        key=lambda item: (-float(scores[item[0]]), float(item[1].energy.value)),
    )
    chosen: list[Peak] = []
    for _, peak in ranked:
        if float(peak.amplitude.value) < min_amplitude:
            continue
        e_p = float(peak.energy.value)
        if float(np.min(np.abs(e_xrr - e_p))) > max_de_ev:
            continue
        if any(abs(e_p - float(p.energy.value)) < min_sep_ev for p in chosen):
            continue
        chosen.append(peak)
        if len(chosen) >= n_select:
            break
    if len(chosen) < n_select:
        raise ValueError(
            f"could only select {len(chosen)} peaks with "
            f"min_sep_ev={min_sep_ev}, max_de_ev={max_de_ev}, "
            f"min_amplitude={min_amplitude}"
        )
    return PeakSet(sorted(chosen, key=lambda p: float(p.energy.value)))


def select_free_height_peaks(
    peaks: PeakSet,
    *,
    mode: str = "overlap",
    xrr_energies: np.ndarray | None = None,
    labels: Sequence[str] | None = None,
    energy_slice: tuple[int, int] | None = None,
    n_select: int = 3,
    min_sep_ev: float = 0.35,
    max_de_ev: float = 1.25,
    min_amplitude: float = 1e-6,
) -> PeakSet:
    """Choose which oscillators have free bookend heights in an XRR fit.

    All peaks remain in the optical construct; this only marks the free
    subset. Modes:

    - ``"overlap"`` — :func:`select_xrr_overlap_peaks` on ``xrr_energies``
    - ``"slice"`` — explicit ``labels`` in that order, or an inclusive-exclusive
      index ``energy_slice`` on peaks sorted by ascending energy (e.g.
      ``(0, 6)`` for the first six resonances)

    Parameters
    ----------
    peaks : PeakSet
        Full refined oscillator set.
    mode : {"overlap", "slice"}
        Selection strategy.
    xrr_energies : numpy.ndarray, optional
        Required for ``mode="overlap"``.
    labels : sequence of str, optional
        Peak labels for ``mode="slice"`` (takes precedence over
        ``energy_slice``).
    energy_slice : tuple of int, optional
        ``(i0, i1)`` into energy-ordered peaks when ``labels`` is omitted.
    n_select, min_sep_ev, max_de_ev, min_amplitude
        Forwarded to :func:`select_xrr_overlap_peaks` in overlap mode.

    Returns
    -------
    PeakSet
        Free peaks (overlap: energy-sorted; slice-by-label: label order;
        slice-by-index: energy order).

    Raises
    ------
    ValueError
        Unknown mode, missing arguments, or labels/indices that do not resolve.
    """
    if mode == "overlap":
        if xrr_energies is None:
            raise ValueError("mode='overlap' requires xrr_energies")
        return select_xrr_overlap_peaks(
            peaks,
            xrr_energies,
            n_select=n_select,
            min_sep_ev=min_sep_ev,
            max_de_ev=max_de_ev,
            min_amplitude=min_amplitude,
        )
    if mode != "slice":
        raise ValueError(f"unknown mode {mode!r}; expected 'overlap' or 'slice'")
    if labels is not None:
        by_label = {p.label: p for p in peaks}
        missing = [lab for lab in labels if lab not in by_label]
        if missing:
            raise ValueError(f"unknown peak labels: {missing}")
        return PeakSet([by_label[lab] for lab in labels])
    if energy_slice is None:
        raise ValueError("mode='slice' requires labels or energy_slice")
    i0, i1 = int(energy_slice[0]), int(energy_slice[1])
    if i1 <= i0:
        raise ValueError(f"energy_slice must satisfy i1 > i0, got {energy_slice!r}")
    ordered = sorted(peaks, key=lambda p: float(p.energy.value))
    chosen = ordered[i0:i1]
    if len(chosen) != i1 - i0:
        raise ValueError(
            f"energy_slice {energy_slice!r} needs {i1 - i0} peaks; "
            f"only {len(ordered)} available"
        )
    return PeakSet(chosen)


def height_fit_checkpoint_tag(
    mode: str,
    selected: PeakSet | Sequence[str],
    *,
    energy_slice: tuple[int, int] | None = None,
) -> str:
    """Build the checkpoint stem suffix for a height-fit selection.

    Examples: ``first6``, ``overlap_n6``, ``slice_dft2-dft3-dft4``.

    Parameters
    ----------
    mode : {"overlap", "slice"}
        Selection mode used for the fit.
    selected : PeakSet or sequence of str
        Free peak labels (or peaks) in display order.
    energy_slice : tuple of int, optional
        When ``mode="slice"``, prefers a compact stem: ``first{n}`` if the
        slice starts at 0, otherwise ``slice_i{i0}_{i1}``.

    Returns
    -------
    str
        Filename stem suffix after ``best_height_fit_``.
    """
    if isinstance(selected, PeakSet):
        labels = [p.label for p in selected]
    else:
        labels = [str(lab) for lab in selected]
    if mode == "overlap":
        return f"overlap_n{len(labels)}"
    if mode != "slice":
        raise ValueError(f"unknown mode {mode!r}")
    if energy_slice is not None:
        i0, i1 = int(energy_slice[0]), int(energy_slice[1])
        if i0 == 0:
            return f"first{i1 - i0}"
        return f"slice_i{i0}_{i1}"
    return "slice_" + "-".join(labels)


@dataclass
class GradientStructureSnapshot:
    """Serializable best-fit bookended film + oxide / Si stack.

    Parameters
    ----------
    total_thick, surface_roughness, density_bulk, density_vac, density_si :
        Film bookend geometry and densities (g/cm^3, Angstrom).
    tau_vac, tau_si :
        Bookend decay lengths (Angstrom).
    oxide_thick, oxide_rough, oxide_density :
        SiO2 slab.
    si_rough, si_density :
        Si substrate.
    scale_s, scale_p, bkg, theta_s, theta_p :
        Instrument fields at the single-energy seed fit.
    energy_ev :
        Seed photon energy (eV).
    chi2 :
        Objective chi-square at export, if known.
    source :
        Free-form provenance string.
    """

    total_thick: float
    surface_roughness: float
    density_bulk: float
    density_vac: float
    density_si: float
    tau_vac: float
    tau_si: float
    oxide_thick: float
    oxide_rough: float
    oxide_density: float
    si_rough: float
    si_density: float
    scale_s: float
    scale_p: float
    bkg: float
    theta_s: float
    theta_p: float
    energy_ev: float = 250.0
    chi2: float | None = None
    source: str = "alq3_misfit_boundaries"

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dict suitable for JSON alongside the pickle."""
        return asdict(self)


def _freeze_parameter(param: Any, value: float) -> None:
    """Clear ``constraint``, assign ``value``, and set ``vary=False``.

    Avoids ``Parameter.setp``: refnx ignores ``setp(constraint=None)`` and
    raises ``RuntimeError`` on ``setp(..., vary=...)`` while constrained.
    """
    param.constraint = None
    param.value = float(value)
    param.vary = False


@dataclass
class MultiPeakHeightFitSnapshot:
    """Serializable multi-energy bookended peak-height fit result.

    Stores DFT amplitude seeds, free-peak labels, and fitted height bookends
    so a notebook can reload the DE result without re-running the optimizer.

    Parameters
    ----------
    peak_labels : list of str
        All oscillators present in the film model (order matches height lists).
    free_labels : list of str
        Subset of ``peak_labels`` whose heights were varied.
    amplitudes : list of float
        DFT-refined amplitudes ``A_k`` aligned with ``peak_labels``.
    height_vac, height_bulk, height_si : list of float
        Fitted (or seeded) bookend heights for every peak.
    height_vac_seed, height_bulk_seed, height_si_seed : list of float
        Initial seeds ``rho_bookend * A_k``.
    density_vac, density_bulk, density_si : float
        Continuum density bookends used for the seeds (g/cm^3).
    chi2_initial, chi2_fit, chi2_fused : float
        Objective values at DFT seeds, after DE, and fused full-BB reference.
    n_select : int
        Number of free peaks.
    de : dict
        Differential-evolution settings used for the run.
    structure_path : str
        Path to the frozen ``GradientStructureSnapshot`` pickle.
    created_utc : str
        ISO-8601 timestamp of the export.
    source : str
        Provenance tag.
    energy_offset : float, optional
        Shared ReflectModel OC energy offset (eV) from the fit.
    scale_s, scale_p : float, optional
        Global s/p scale factors (linked across energies).
    theta_s, theta_p : float, optional
        Global s/p theta offsets in degrees (linked across energies).
    """

    peak_labels: list[str]
    free_labels: list[str]
    amplitudes: list[float]
    height_vac: list[float]
    height_bulk: list[float]
    height_si: list[float]
    height_vac_seed: list[float]
    height_bulk_seed: list[float]
    height_si_seed: list[float]
    density_vac: float
    density_bulk: float
    density_si: float
    chi2_initial: float
    chi2_fit: float
    chi2_fused: float
    n_select: int
    de: dict[str, Any]
    structure_path: str
    created_utc: str
    source: str = "run_alq3_multenergy_bb_heights"
    energy_offset: float = 0.0
    scale_s: float | None = None
    scale_p: float | None = None
    theta_s: float | None = None
    theta_p: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dict suitable for JSON alongside the pickle."""
        return asdict(self)

    def apply_to_profile(self, profile: BookendedMultiPeakProfile) -> None:
        """Write fitted height bookends onto ``profile``; raise on label mismatch.

        Parameters
        ----------
        profile : BookendedMultiPeakProfile
            Profile whose ``peak_labels`` must match ``self.peak_labels``.

        Raises
        ------
        ValueError
            When peak labels or channel counts disagree.
        """
        if list(profile.peak_labels) != list(self.peak_labels):
            raise ValueError(
                "profile peak_labels do not match snapshot: "
                f"{profile.peak_labels!r} vs {self.peak_labels!r}"
            )
        for target, values in (
            (profile.height_vac, self.height_vac),
            (profile.height_bulk, self.height_bulk),
            (profile.height_si, self.height_si),
        ):
            if len(target) != len(values):
                raise ValueError("height channel count mismatch")
            for param, value in zip(target, values, strict=True):
                param.value = float(value)

    def apply_experiment_corrections(
        self,
        model: Any,
        energies: Sequence[float],
    ) -> None:
        """Write fitted global instrument corrections onto ``model``.

        Seeds every energy channel, then links s/p scale and theta to the
        lowest-energy anchor so the five fitted scalars stay global.

        Clears cross-energy constraints by assigning
        ``param.constraint = None`` before freezing values. refnx
        ``Parameter.setp(constraint=None)`` is a no-op, and
        ``setp(..., vary=...)`` raises if a constraint remains, so this
        path never uses ``setp`` for freeze.

        Parameters
        ----------
        model :
            A ``refloxide.model.ReflectModel`` (duck-typed).
        energies : sequence of float
            Photon energies (eV) that must have instrument channels.

        Raises
        ------
        ValueError
            When a required fitted correction field is missing (``None``).
        """
        required = {
            "scale_s": self.scale_s,
            "scale_p": self.scale_p,
            "theta_s": self.theta_s,
            "theta_p": self.theta_p,
        }
        missing = [name for name, value in required.items() if value is None]
        if missing:
            raise ValueError(
                "snapshot has no fitted experiment corrections for: "
                + ", ".join(missing)
            )
        energy_list = [float(e) for e in energies]
        model.ensure_energies(energy_list)
        for view in (
            model.scale_s,
            model.scale_p,
            model.theta_offset_s,
            model.theta_offset_p,
        ):
            for param in view.parameters():
                param.constraint = None
        _freeze_parameter(model.energy_offset, float(self.energy_offset))
        for energy in energy_list:
            _freeze_parameter(model.scale_s.at(energy), float(self.scale_s))
            _freeze_parameter(model.scale_p.at(energy), float(self.scale_p))
            _freeze_parameter(model.theta_offset_s.at(energy), float(self.theta_s))
            _freeze_parameter(model.theta_offset_p.at(energy), float(self.theta_p))
        anchor = energy_list[0]
        model.scale_s.link(anchor=anchor)
        model.scale_p.link(anchor=anchor)
        model.theta_offset_s.link(anchor=anchor)
        model.theta_offset_p.link(anchor=anchor)

    @classmethod
    def load(cls, path: Path | str) -> MultiPeakHeightFitSnapshot:
        """Load a snapshot pickle written by :meth:`save`.

        Older pickles missing experiment-correction fields are upgraded in
        place with defaults (``energy_offset=0``, scales/thetas ``None``).
        """
        with Path(path).open("rb") as fh:
            obj = pickle.load(fh)
        if not isinstance(obj, cls):
            raise TypeError(f"expected {cls.__name__}, got {type(obj)!r}")
        for field in fields(cls):
            if hasattr(obj, field.name):
                continue
            if field.default is not MISSING:
                setattr(obj, field.name, field.default)
            elif field.default_factory is not MISSING:  # type: ignore[comparison-overlap]
                setattr(obj, field.name, field.default_factory())
        return obj

    def save(self, path: Path | str, *, json_path: Path | str | None = None) -> None:
        """Write pickle to ``path`` and an optional JSON sidecar.

        Parameters
        ----------
        path : path-like
            Destination pickle path.
        json_path : path-like, optional
            If given, write ``to_dict()`` JSON next to the pickle.
        """
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("wb") as fh:
            pickle.dump(self, fh, protocol=pickle.HIGHEST_PROTOCOL)
        if json_path is not None:
            jp = Path(json_path)
            jp.parent.mkdir(parents=True, exist_ok=True)
            jp.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")


class BookendedMultiPeakProfile:
    """Adaptive microslabs: continuum density + bookended peak heights.

    Optical index at depth ``z`` and energy ``E``:

    ``n(E,z) = rho(z) n_cont(E) + sum_k h_k(z) n_k(E)``

    with the same exponential bookend form for ``rho`` and each ``h_k``.
    Duck-types the surface expected by ``refloxide.model.BookendedComponent``.

    Parameters
    ----------
    continuum_ooc : OocAnchor
        Unit-density continuum table.
    peak_oocs : sequence of OocAnchor
        Unit-height peak tables (same energy coverage as continuum).
    total_thick, surface_roughness :
        Film thickness and vacuum-side roughness (Angstrom).
    density_bulk, density_si, density_vac :
        Continuum density bookends (g/cm^3).
    height_bulk, height_si, height_vac :
        Per-peak height bookends; each sequence length equals ``len(peak_oocs)``.
        Seed with :func:`bookend_height_seeds` so fixed peaks recover the full
        DFT construct under continuum density bookends.
    peak_labels : sequence of str, optional
        Names for height parameters (defaults to ``h1``, ``h2``, ...).
    tau_si, tau_vac :
        Shared bookend decay lengths (Angstrom).
    num_slabs, mesh_constant :
        Adaptive mesh settings.
    name : str, optional
        Component name.
    energy : float, optional
        Nominal energy for deferred evaluation.
    """

    def __init__(
        self,
        *,
        continuum_ooc: OocAnchor,
        peak_oocs: Sequence[OocAnchor],
        total_thick: float,
        surface_roughness: float,
        density_bulk: float,
        density_si: float,
        density_vac: float,
        height_bulk: Sequence[float],
        height_si: Sequence[float],
        height_vac: Sequence[float],
        tau_si: float,
        tau_vac: float,
        peak_labels: Sequence[str] | None = None,
        num_slabs: int = 48,
        mesh_constant: float = 0.1,
        name: str = "alq3_multi",
        energy: float | None = None,
    ) -> None:
        n_peaks = len(peak_oocs)
        if n_peaks < 1:
            raise ValueError("peak_oocs must contain at least one peak")
        if not (len(height_bulk) == len(height_si) == len(height_vac) == n_peaks):
            raise ValueError("height_* sequences must match len(peak_oocs)")
        if peak_labels is None:
            labels = [f"h{k + 1}" for k in range(n_peaks)]
        else:
            labels = [str(lab) for lab in peak_labels]
            if len(labels) != n_peaks:
                raise ValueError("peak_labels must match len(peak_oocs)")
        self.name = name
        self.peak_labels = labels
        self.num_slabs = int(num_slabs)
        self.mesh_constant = float(mesh_constant)
        self._continuum = continuum_ooc
        self._peaks = list(peak_oocs)
        self._nominal_energy_ev = None if energy is None else float(energy)
        self._mesh_cache_key: tuple[float, int, float] | None = None
        self._mesh_cache_thick: NDArray[np.float64] | None = None

        self.total_thick = possibly_create_parameter(total_thick, name="total_thick")
        self.surface_roughness = possibly_create_parameter(
            surface_roughness, name="surface_roughness"
        )
        self.density_bulk = possibly_create_parameter(density_bulk, name="density_bulk")
        self.density_si = possibly_create_parameter(density_si, name="density_si")
        self.density_vac = possibly_create_parameter(density_vac, name="density_vac")
        self.tau_si = possibly_create_parameter(tau_si, name="tau_si")
        self.tau_vac = possibly_create_parameter(tau_vac, name="tau_vac")

        self.height_bulk = [
            possibly_create_parameter(float(v), name=f"{lab}_bulk")
            for lab, v in zip(labels, height_bulk, strict=True)
        ]
        self.height_si = [
            possibly_create_parameter(float(v), name=f"{lab}_si")
            for lab, v in zip(labels, height_si, strict=True)
        ]
        self.height_vac = [
            possibly_create_parameter(float(v), name=f"{lab}_vac")
            for lab, v in zip(labels, height_vac, strict=True)
        ]

        self._parameters = Parameters(name=name)
        self._parameters.extend(
            [
                self.total_thick,
                self.surface_roughness,
                self.density_bulk,
                self.density_si,
                self.density_vac,
                self.tau_si,
                self.tau_vac,
                *self.height_bulk,
                *self.height_si,
                *self.height_vac,
            ]
        )

    @property
    def n_peaks(self) -> int:
        """Number of resonant peak channels."""
        return len(self._peaks)

    @property
    def parameters(self) -> Parameters:
        """refnx Parameters owned by this profile."""
        return self._parameters

    @property
    def slab_thick(self) -> NDArray[np.float64]:
        """Adaptive microslab thicknesses (Angstrom)."""
        total_thick = float(self.total_thick.value or 0.0)
        key = (total_thick, self.num_slabs, self.mesh_constant)
        cached = self._mesh_cache_thick
        if self._mesh_cache_key != key or cached is None:
            cached = adaptive_microslab_thicknesses(
                total_thick, self.num_slabs, self.mesh_constant
            )
            self._mesh_cache_key = key
            self._mesh_cache_thick = cached
        return cached

    @property
    def mid_points(self) -> NDArray[np.float64]:
        """Depth of each microslab center from vacuum (Angstrom)."""
        thicknesses = self.slab_thick
        cumulative = np.cumsum(thicknesses)
        return cumulative - thicknesses / 2.0

    def local_density(
        self, depth: NDArray[np.float64] | float
    ) -> NDArray[np.float64] | float:
        """Continuum mass-density bookend at ``depth``."""
        return density_profile_bookended(
            float(self.total_thick.value or 0.0),
            depth,
            float(self.tau_si.value or 0.0),
            float(self.tau_vac.value or 0.0),
            float(self.density_bulk.value or 1.0),
            float(self.density_si.value or 1.0),
            float(self.density_vac.value or 1.0),
        )

    def local_height(
        self, peak_index: int, depth: NDArray[np.float64] | float
    ) -> NDArray[np.float64] | float:
        """Bookended height multiplier for peak ``peak_index`` at ``depth``."""
        if peak_index < 0 or peak_index >= self.n_peaks:
            raise IndexError(peak_index)
        return density_profile_bookended(
            float(self.total_thick.value or 0.0),
            depth,
            float(self.tau_si.value or 0.0),
            float(self.tau_vac.value or 0.0),
            float(self.height_bulk[peak_index].value or 0.0),
            float(self.height_si[peak_index].value or 0.0),
            float(self.height_vac[peak_index].value or 0.0),
        )

    def tensor(self, energy: float | None = None) -> NDArray[np.complex128]:
        """Microslab isotropic tensors ``(num_slabs, 3, 3)`` at ``energy`` (eV)."""
        if energy is None:
            if self._nominal_energy_ev is None:
                raise RuntimeError("energy is required when no nominal energy is set")
            energy_ev = float(self._nominal_energy_ev)
        else:
            energy_ev = float(energy)

        n_xx, n_ixx, _n_zz, _n_izz = self._continuum.values_at(energy_ev)
        depth = self.mid_points
        rho = np.asarray(self.local_density(depth), dtype=np.float64)
        n_mol = rho * complex(n_xx, n_ixx)

        for k, anchor in enumerate(self._peaks):
            p_xx, p_ixx, _p_zz, _p_izz = anchor.values_at(energy_ev)
            h = np.asarray(self.local_height(k, depth), dtype=np.float64)
            n_mol = n_mol + h * complex(p_xx, p_ixx)

        tensor = np.zeros((depth.size, 3, 3), dtype=np.complex128)
        tensor[:, 0, 0] = n_mol
        tensor[:, 1, 1] = n_mol
        tensor[:, 2, 2] = n_mol
        return tensor


class MultiPeakFilmComponent(MultiRowComponent):
    """``Structure`` adapter for :class:`BookendedMultiPeakProfile`.

    Deliberately **not** a ``BookendedComponent`` so refloxide skips the fused
    single-OOC Rust bookended kernel and uses the general assembled path.
    """

    def __init__(self, profile: BookendedMultiPeakProfile) -> None:
        super().__init__(name=profile.name)
        self.profile = profile

    def rows_and_tensors_at(
        self, energy_ev: float
    ) -> tuple[NDArray[np.float64], NDArray[np.complex128]]:
        """Pack microslab rows and isotropic tensors at ``energy_ev``."""
        thicknesses = self.profile.slab_thick
        tensors = np.asarray(self.profile.tensor(energy_ev), dtype=np.complex128)
        roughness = float(self.profile.surface_roughness.value or 0.0)
        n_avg = (tensors[:, 0, 0] + tensors[:, 1, 1] + tensors[:, 2, 2]) / 3.0
        rows = np.empty((tensors.shape[0], 4), dtype=np.float64)
        rows[:, 0] = thicknesses
        rows[:, 1] = n_avg.real
        rows[:, 2] = n_avg.imag
        rows[:, 3] = 0.0
        rows[0, 3] = roughness
        return rows, tensors

    def slab_rows_at(self, energy_ev: float) -> NDArray[np.float64]:
        """Return ``(thick, delta, beta, rough)`` rows at ``energy_ev``."""
        return self.rows_and_tensors_at(energy_ev)[0]

    def tensor_rows_at(self, energy_ev: float) -> NDArray[np.complex128]:
        """Return ``(n_slabs, 3, 3)`` tensors at ``energy_ev``."""
        return self.rows_and_tensors_at(energy_ev)[1]

    @property
    def parameters(self) -> Parameters:
        """Forward to the wrapped profile parameters."""
        return self.profile.parameters

    def geometric_thickness(self) -> float:
        """Return the film total thickness in Angstrom."""
        return float(self.profile.total_thick.value or 0.0)
