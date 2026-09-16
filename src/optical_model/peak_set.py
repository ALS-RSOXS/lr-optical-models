"""Labeled Gaussian oscillators with Igor 1/e-half widths."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np
import pandas as pd
from scipy.special import dawsn

from .parameter import Parameter

SQRT2 = np.sqrt(2.0)
MIN_PLAUSIBLE_WIDTH_EV = 0.1


def sigma_from_width(width: float | np.ndarray) -> float | np.ndarray:
    """Convert Igor 1/e-half width to Gaussian sigma (``width / sqrt(2)``)."""
    return np.asarray(width, dtype=float) / SQRT2


@dataclass
class Peak:
    """One resonant Gaussian oscillator in beta with Dawson delta partner.

    Parameters
    ----------
    energy : Parameter
        Resonance location in eV.
    width : Parameter
        Igor 1/e-half width in eV.
    amplitude : Parameter
        Peak height in beta units.
    theta : Parameter, optional
        Polarization anisotropy angle; unused for isotropic MVP evaluates.
    label : str, optional
        Human label for indexing and reports.
    """

    energy: Parameter
    width: Parameter
    amplitude: Parameter
    theta: Parameter = field(
        default_factory=lambda: Parameter(0.0, name="theta", vary=False)
    )
    label: str = ""

    @classmethod
    def from_values(
        cls,
        energy: float,
        width: float,
        amplitude: float,
        *,
        label: str = "",
        theta: float = 0.0,
    ) -> Peak:
        """Build a peak from bare floats with default Parameter metadata."""
        tag = label or f"E={energy:g}"
        return cls(
            energy=Parameter(
                float(energy),
                name=f"peaks.{tag}.E",
                units="eV",
                bounds=(energy - 5.0, energy + 5.0),
            ),
            width=Parameter(
                float(width), name=f"peaks.{tag}.w", units="eV", bounds=(0.05, 20.0)
            ),
            amplitude=Parameter(
                float(amplitude), name=f"peaks.{tag}.A", bounds=(0.0, 1e3)
            ),
            theta=Parameter(float(theta), name=f"peaks.{tag}.theta", vary=False),
            label=label,
        )

    def beta(self, energy: np.ndarray) -> np.ndarray:
        """Evaluate this oscillator's beta contribution on ``energy``."""
        e = np.asarray(energy, dtype=float)
        sigma = float(sigma_from_width(self.width.value))
        sigma = max(sigma, np.finfo(float).tiny)
        d = e - float(self.energy.value)
        return float(self.amplitude.value) * np.exp(-0.5 * (d / sigma) ** 2)

    def delta(self, energy: np.ndarray) -> np.ndarray:
        """Evaluate this oscillator's analytic Dawson delta on ``energy``."""
        e = np.asarray(energy, dtype=float)
        sigma = float(sigma_from_width(self.width.value))
        sigma = max(sigma, np.finfo(float).tiny)
        d = e - float(self.energy.value)
        return (
            float(self.amplitude.value)
            * (2.0 / np.sqrt(np.pi))
            * dawsn(d / (SQRT2 * sigma))
        )


class PeakSet:
    """Ordered collection of :class:`Peak` oscillators with label lookup."""

    def __init__(self, peaks: list[Peak] | None = None) -> None:
        self._peaks: list[Peak] = list(peaks or [])
        self._enforce_unique_labels()

    def _enforce_unique_labels(self) -> None:
        labels = [p.label for p in self._peaks if p.label]
        if len(labels) != len(set(labels)):
            raise ValueError("Peak labels must be unique when provided")

    def __len__(self) -> int:
        return len(self._peaks)

    def __iter__(self) -> Iterator[Peak]:
        return iter(self._peaks)

    def __getitem__(self, key: int | str) -> Peak:
        if isinstance(key, (int, np.integer)):
            return self._peaks[int(key)]
        for peak in self._peaks:
            if peak.label == key:
                return peak
        raise KeyError(key)

    def append(self, peak: Peak) -> None:
        """Append ``peak`` and re-check label uniqueness."""
        self._peaks.append(peak)
        self._enforce_unique_labels()

    def sort_by_energy(self) -> PeakSet:
        """Return a new PeakSet sorted by ascending resonance energy."""
        return PeakSet(sorted(self._peaks, key=lambda p: float(p.energy.value)))

    def enforce_ordering(self, *, min_gap_ev: float = 0.0) -> None:
        """Raise if energies are not strictly increasing by at least ``min_gap_ev``."""
        energies = [float(p.energy.value) for p in self._peaks]
        for left, right in pairwise(energies):
            if right - left < min_gap_ev:
                raise ValueError(
                    f"Peak ordering violated: {right:g} - {left:g} < {min_gap_ev:g} eV"
                )

    def beta(self, energy: np.ndarray) -> np.ndarray:
        """Sum all peak beta contributions on ``energy``."""
        e = np.asarray(energy, dtype=float)
        out = np.zeros_like(e, dtype=float)
        for peak in self._peaks:
            out = out + peak.beta(e)
        return out

    def delta(self, energy: np.ndarray) -> np.ndarray:
        """Sum all analytic peak delta contributions on ``energy``."""
        e = np.asarray(energy, dtype=float)
        out = np.zeros_like(e, dtype=float)
        for peak in self._peaks:
            out = out + peak.delta(e)
        return out

    def to_frame(self) -> pd.DataFrame:
        """Return a table with columns location, width, height, and optional label."""
        rows = [
            {
                "location": float(p.energy.value),
                "width": float(p.width.value),
                "height": float(p.amplitude.value),
                "label": p.label,
                "theta": float(p.theta.value),
            }
            for p in self._peaks
        ]
        return pd.DataFrame(rows)

    @classmethod
    def from_frame(cls, frame: pd.DataFrame) -> PeakSet:
        """Build a PeakSet from a building-block style peak table."""
        peaks: list[Peak] = []
        for i, row in frame.iterrows():
            label = (
                str(row["label"])
                if "label" in frame.columns and pd.notna(row["label"])
                else f"p{i}"
            )
            peaks.append(
                Peak.from_values(
                    float(row["location"]),
                    float(row["width"]),
                    float(row["height"]),
                    label=label,
                    theta=float(row["theta"]) if "theta" in frame.columns else 0.0,
                )
            )
        return cls(peaks)

    def hold_all_fixed(self, *, except_labels: list[str] | None = None) -> None:
        """Set ``vary=False`` on all peak parameters except listed labels."""
        keep = set(except_labels or [])
        for peak in self._peaks:
            vary = peak.label in keep
            peak.energy.vary = vary
            peak.width.vary = vary
            peak.amplitude.vary = vary


def filter_peaks_by_energy(peaks: PeakSet, min_energy_ev: float | None) -> PeakSet:
    """Return peaks with resonance energy at or above ``min_energy_ev``.

    Parameters
    ----------
    peaks : PeakSet
        Input oscillators.
    min_energy_ev : float or None
        Energy floor in eV. When ``None``, return ``peaks`` unchanged.

    Returns
    -------
    PeakSet
        Filtered copy preserving order.
    """
    if min_energy_ev is None:
        return PeakSet(list(peaks))
    floor = float(min_energy_ev)
    return PeakSet([p for p in peaks if float(p.energy.value) >= floor])
