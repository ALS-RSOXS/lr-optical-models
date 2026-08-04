"""Named fit parameters with bounds and vary/fix flags."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Parameter:
    """Scalar parameter exposed to humans and fit engines.

    Parameters
    ----------
    value : float
        Current numeric value.
    name : str, optional
        Dot-path style name used in tables and vary/fix selectors.
    bounds : tuple of float, optional
        Inclusive ``(lower, upper)`` bounds. ``None`` means unbounded.
    vary : bool, optional
        When ``False``, fit engines must hold this parameter fixed.
    units : str, optional
        Display units (for example ``\"eV\"``).
    """

    value: float
    name: str = ""
    bounds: tuple[float, float] | None = None
    vary: bool = True
    units: str = ""

    def clip(self, candidate: float) -> float:
        """Return ``candidate`` projected into ``bounds`` when bounds exist."""
        if self.bounds is None:
            return float(candidate)
        lo, hi = self.bounds
        return float(min(max(candidate, lo), hi))

    def __float__(self) -> float:
        return float(self.value)

    def __repr__(self) -> str:
        flag = "vary" if self.vary else "fixed"
        bound = f", bounds={self.bounds}" if self.bounds is not None else ""
        units = f" {self.units}" if self.units else ""
        name = self.name or "Parameter"
        return f"{name}={self.value:g}{units} ({flag}{bound})"
