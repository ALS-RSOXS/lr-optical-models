"""Ionization step edge: continuum plus numbered K/L erf steps."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.special import erf

from .parameter import Parameter


@dataclass(frozen=True)
class ContinuumAnchorRegions:
    """Far pre-/post-edge windows where the step continuum tracks bare atom.

    Bare-atom matching is the easy, dense constraint in ``far_pre`` /
    ``far_post``. Experimental beta remains the primary fit target on the
    usual ``fit_mask``; optional ``data_windows`` add a weak extra data
    emphasis on sparse trusted off-resonance points.

    ``far_pre`` and ``far_post`` are required. Use
    :meth:`defaults_cu_l_edge` for Cu L-edge presets rather than relying on
    implicit Cu windows.
    """

    far_pre: tuple[float, float]
    far_post: tuple[float, float]
    weight_bare_atom: float = 2.0
    weight_data: float = 1.0
    data_windows: tuple[tuple[float, float], ...] = ()

    @classmethod
    def defaults_cu_l_edge(cls) -> ContinuumAnchorRegions:
        """Return Cu L-edge far pre/post continuum anchor windows."""
        return cls(far_pre=(900.0, 920.0), far_post=(970.0, 1015.0))

    def bare_atom_mask(self, energy: np.ndarray) -> np.ndarray:
        """Return True on far-pre and far-post bare-atom anchor points."""
        e = np.asarray(energy, dtype=float)
        lo_p, hi_p = self.far_pre
        lo_t, hi_t = self.far_post
        return ((e >= lo_p) & (e <= hi_p)) | ((e >= lo_t) & (e <= hi_t))

    def data_mask(self, energy: np.ndarray) -> np.ndarray:
        """Return True on windows used for the weak experimental continuum term."""
        e = np.asarray(energy, dtype=float)
        windows = (
            self.data_windows if self.data_windows else (self.far_pre, self.far_post)
        )
        mask = np.zeros(e.shape, dtype=bool)
        for lo, hi in windows:
            mask |= (e >= lo) & (e <= hi)
        return mask


@dataclass
class Continuum:
    """Linear continuum ``bkg + slope * E`` in beta units."""

    bkg: Parameter
    slope: Parameter

    def beta(self, energy: np.ndarray) -> np.ndarray:
        """Evaluate the linear continuum on ``energy``."""
        e = np.asarray(energy, dtype=float)
        return float(self.bkg.value) + float(self.slope.value) * e


@dataclass
class IonizationStep:
    """One erf-broadened ionization jump with spectroscopic name."""

    name: str
    energy: Parameter
    height: Parameter
    width: Parameter
    decay: Parameter | None = None

    def beta(self, energy: np.ndarray) -> np.ndarray:
        """Evaluate this step (plus optional linear post-edge decay) on ``energy``."""
        e = np.asarray(energy, dtype=float)
        w = max(float(self.width.value), np.finfo(float).tiny)
        step = (
            0.5
            * float(self.height.value)
            * (1.0 + erf((e - float(self.energy.value)) / w))
        )
        if self.decay is None or float(self.decay.value) == 0.0:
            return step
        return step + float(self.decay.value) * np.clip(
            e - float(self.energy.value), 0.0, None
        )


@dataclass
class StepEdge:
    """Continuum plus an ordered set of named ionization steps (K or L edges)."""

    continuum: Continuum
    steps: dict[str, IonizationStep]
    rmse: float = float("nan")

    def __post_init__(self) -> None:
        if not self.steps:
            raise ValueError("StepEdge requires at least one ionization step")

    @classmethod
    def for_element(cls, element: str, edge: str = "L") -> StepEdge:
        """Return a Cu-L or generic K/L starting template for ``element``.

        Parameters
        ----------
        element : str
            Chemical formula or element symbol (informational for MVP templates).
        edge : {"L", "K"}
            Edge family. ``L`` builds L3 and L2; ``K`` builds a single K step.
        """
        _ = element
        if edge.upper() == "K":
            return cls(
                continuum=Continuum(
                    bkg=Parameter(1e-3, name="step.bkg", vary=True),
                    slope=Parameter(0.0, name="step.slope", vary=True),
                ),
                steps={
                    "K": IonizationStep(
                        name="K",
                        energy=Parameter(
                            285.0, name="step.K.E", units="eV", bounds=(280.0, 295.0)
                        ),
                        height=Parameter(1e-3, name="step.K.height", bounds=(0.0, 1e3)),
                        width=Parameter(
                            1.0, name="step.K.width", units="eV", bounds=(0.1, 20.0)
                        ),
                    )
                },
            )
        if edge.upper() != "L":
            raise ValueError(f"Unsupported edge family: {edge!r}")
        return cls(
            continuum=Continuum(
                bkg=Parameter(1.1173e-3, name="step.bkg", vary=True),
                slope=Parameter(-1.0704e-6, name="step.slope", vary=True),
            ),
            steps={
                "L3": IonizationStep(
                    name="L3",
                    energy=Parameter(
                        940.3, name="step.L3.E", units="eV", bounds=(935.0, 945.0)
                    ),
                    height=Parameter(
                        2.3732e-4, name="step.L3.height", bounds=(0.0, 1e3)
                    ),
                    width=Parameter(
                        1.6442, name="step.L3.width", units="eV", bounds=(0.1, 20.0)
                    ),
                    decay=Parameter(0.0, name="step.L3.decay", vary=True),
                ),
                "L2": IonizationStep(
                    name="L2",
                    energy=Parameter(
                        957.72, name="step.L2.E", units="eV", bounds=(952.0, 963.0)
                    ),
                    height=Parameter(
                        3.9355e-4, name="step.L2.height", bounds=(0.0, 1e3)
                    ),
                    width=Parameter(
                        1.7943, name="step.L2.width", units="eV", bounds=(0.1, 20.0)
                    ),
                    decay=Parameter(0.0, name="step.L2.decay", vary=True),
                ),
            },
        )

    @classmethod
    def from_ionization_json(
        cls, payload: dict[str, Any], *, scale: float = 1.0
    ) -> StepEdge:
        """Build an L-edge StepEdge from ``ionization_edge.json`` schema.

        Parameters
        ----------
        payload : dict
            Parsed JSON with ``bkg``, ``slope``, and ``edges.l3`` / ``edges.l2``.
        scale : float, optional
            Multiplier applied to continuum and step heights (and slope) when
            reseeding onto a new absolute beta scale.
        """
        edges = payload["edges"]
        l3 = edges["l3"]
        l2 = edges["l2"]
        return cls(
            continuum=Continuum(
                bkg=Parameter(
                    scale * float(payload["bkg"]), name="step.bkg", vary=True
                ),
                slope=Parameter(
                    scale * float(payload["slope"]), name="step.slope", vary=True
                ),
            ),
            steps={
                "L3": IonizationStep(
                    name="L3",
                    energy=Parameter(
                        float(l3["edge_energy"]), name="step.L3.E", units="eV"
                    ),
                    height=Parameter(
                        scale * float(l3["height"]),
                        name="step.L3.height",
                        bounds=(0.0, 1e3),
                    ),
                    width=Parameter(
                        float(l3["width"]),
                        name="step.L3.width",
                        units="eV",
                        bounds=(0.1, 20.0),
                    ),
                    decay=Parameter(
                        float(l3.get("decay", 0.0)), name="step.L3.decay", vary=True
                    ),
                ),
                "L2": IonizationStep(
                    name="L2",
                    energy=Parameter(
                        float(l2["edge_energy"]), name="step.L2.E", units="eV"
                    ),
                    height=Parameter(
                        scale * float(l2["height"]),
                        name="step.L2.height",
                        bounds=(0.0, 1e3),
                    ),
                    width=Parameter(
                        float(l2["width"]),
                        name="step.L2.width",
                        units="eV",
                        bounds=(0.1, 20.0),
                    ),
                    decay=Parameter(
                        float(l2.get("decay", 0.0)), name="step.L2.decay", vary=True
                    ),
                ),
            },
        )

    def beta(self, energy: np.ndarray) -> np.ndarray:
        """Evaluate continuum plus all ionization steps on ``energy``."""
        e = np.asarray(energy, dtype=float)
        out = self.continuum.beta(e)
        for step in self.steps.values():
            out = out + step.beta(e)
        return out

    def _decay_value(self, name: str) -> float:
        decay = self.steps[name].decay
        return 0.0 if decay is None else float(decay.value)

    def _to_vector(self) -> np.ndarray:
        l3 = self.steps["L3"]
        l2 = self.steps["L2"]
        return np.array(
            [
                float(self.continuum.bkg.value),
                float(self.continuum.slope.value),
                float(l3.energy.value),
                float(l3.height.value),
                float(l3.width.value),
                float(l2.energy.value),
                float(l2.height.value),
                float(l2.width.value),
                self._decay_value("L3"),
                self._decay_value("L2"),
            ]
        )

    def _apply_vector(
        self, values: np.ndarray, *, rmse: float = float("nan")
    ) -> StepEdge:
        l3 = self.steps["L3"]
        l2 = self.steps["L2"]
        return StepEdge(
            continuum=Continuum(
                bkg=Parameter(
                    float(values[0]), name="step.bkg", vary=self.continuum.bkg.vary
                ),
                slope=Parameter(
                    float(values[1]), name="step.slope", vary=self.continuum.slope.vary
                ),
            ),
            steps={
                "L3": IonizationStep(
                    name="L3",
                    energy=Parameter(
                        float(values[2]),
                        name="step.L3.E",
                        units="eV",
                        vary=l3.energy.vary,
                    ),
                    height=Parameter(
                        float(values[3]), name="step.L3.height", vary=l3.height.vary
                    ),
                    width=Parameter(
                        float(values[4]),
                        name="step.L3.width",
                        units="eV",
                        vary=l3.width.vary,
                    ),
                    decay=Parameter(
                        float(values[8]),
                        name="step.L3.decay",
                        vary=True if l3.decay is None else bool(l3.decay.vary),
                    ),
                ),
                "L2": IonizationStep(
                    name="L2",
                    energy=Parameter(
                        float(values[5]),
                        name="step.L2.E",
                        units="eV",
                        vary=l2.energy.vary,
                    ),
                    height=Parameter(
                        float(values[6]), name="step.L2.height", vary=l2.height.vary
                    ),
                    width=Parameter(
                        float(values[7]),
                        name="step.L2.width",
                        units="eV",
                        vary=l2.width.vary,
                    ),
                    decay=Parameter(
                        float(values[9]),
                        name="step.L2.decay",
                        vary=True if l2.decay is None else bool(l2.decay.vary),
                    ),
                ),
            },
            rmse=rmse,
        )

    def fit_to_background(
        self,
        energy: np.ndarray,
        beta: np.ndarray,
        *,
        edge_energy_window_ev: float = 5.0,
        vary_edge_energies: bool = True,
        bare_atom: np.ndarray | None = None,
        anchors: ContinuumAnchorRegions | None = None,
        fit_mask: np.ndarray | None = None,
        max_step_width_ev: float = 20.0,
        max_continuum_slope: float | None = None,
        max_step_decay: float | None = None,
    ) -> StepEdge:
        """Fit continuum and L3/L2 steps to background beta; return a new StepEdge.

        Edge energies move within ``+/- edge_energy_window_ev`` of the start
        when ``vary_edge_energies`` is ``True``; otherwise L3/L2 energies stay
        fixed at the template values (useful for spectroscopic from-scratch
        builds). Requires an L-edge model with ``L3`` and ``L2`` keys.

        Linear continuum slope alone cannot match different far-pre and
        far-post bare-atom slopes; L3/L2 post-edge ``decay`` terms are therefore
        free so the effective post-edge slope can track bare atom independently
        of the pre-edge continuum.

        When ``bare_atom`` and ``anchors`` are provided, the objective also
        pulls the step continuum toward bare-atom beta in the far pre-/post-
        edge windows (strong term) and toward experimental data in the weaker
        data windows.

        Parameters
        ----------
        fit_mask : numpy.ndarray or None, optional
            If set, experimental residuals are restricted to these points
            (inspect-only artifact bands should be False).
        max_step_width_ev : float, optional
            Hard upper bound on L3/L2 erf widths.
        max_continuum_slope : float or None, optional
            Hard upper bound on continuum slope when set (``0`` forbids rising
            pre-edge continuum).
        max_step_decay : float or None, optional
            Hard upper bound on each step decay when set (``0`` keeps
            inter-edge connection slopes non-positive).
        """
        if set(self.steps) != {"L3", "L2"}:
            raise ValueError("fit_to_background currently supports L3+L2 models only")
        e = np.asarray(energy, dtype=float)
        y = np.asarray(beta, dtype=float)
        if bare_atom is not None:
            ba = np.asarray(bare_atom, dtype=float)
            if ba.shape != e.shape:
                raise ValueError("bare_atom must match energy shape")
        else:
            ba = None
        if fit_mask is None:
            data_mask = np.ones(e.shape, dtype=bool)
        else:
            data_mask = np.asarray(fit_mask, dtype=bool)
            if data_mask.shape != e.shape:
                raise ValueError("fit_mask must match energy shape")
        x0 = self._to_vector()
        span_bkg = (
            5.0 * float(np.std(y[data_mask]))
            if np.any(data_mask)
            else 5.0 * float(np.std(y))
        )
        span_slope = (
            50.0 * float(np.ptp(y[data_mask]))
            if np.any(data_mask)
            else 50.0 * float(np.ptp(y))
        )
        e_slack = edge_energy_window_ev if vary_edge_energies else 1.0e-9
        decay_span = max(5.0e-6, 50.0 * abs(float(x0[1])) + 1.0e-12)
        l3_decay_vary = self.steps["L3"].decay is None or bool(
            self.steps["L3"].decay.vary
        )
        l2_decay_vary = self.steps["L2"].decay is None or bool(
            self.steps["L2"].decay.vary
        )
        decay_hi_cap = (
            decay_span
            if max_step_decay is None
            else min(decay_span, float(max_step_decay))
        )
        l3_decay_lo = x0[8] if not l3_decay_vary else -decay_span
        l3_decay_hi = x0[8] if not l3_decay_vary else decay_hi_cap
        l2_decay_lo = x0[9] if not l2_decay_vary else -decay_span
        l2_decay_hi = x0[9] if not l2_decay_vary else decay_hi_cap
        slope_hi = x0[1] + span_slope
        if max_continuum_slope is not None:
            slope_hi = min(slope_hi, float(max_continuum_slope))
        slope_lo = x0[1] - span_slope
        if slope_hi <= slope_lo:
            slope_lo = float(slope_hi) - 1e-12
        if l3_decay_vary and l3_decay_hi <= l3_decay_lo:
            l3_decay_lo = float(l3_decay_hi) - 1e-12
        if l2_decay_vary and l2_decay_hi <= l2_decay_lo:
            l2_decay_lo = float(l2_decay_hi) - 1e-12
        width_hi = float(max_step_width_ev)
        lower = np.array(
            [
                x0[0] - span_bkg,
                slope_lo,
                x0[2] - e_slack,
                0.0,
                0.1,
                x0[5] - e_slack,
                0.0,
                0.1,
                l3_decay_lo,
                l2_decay_lo,
            ]
        )
        upper = np.array(
            [
                x0[0] + span_bkg,
                slope_hi,
                x0[2] + e_slack,
                10.0 * abs(x0[3]) + 1e-12,
                width_hi,
                x0[5] + e_slack,
                10.0 * abs(x0[6]) + 1e-12,
                width_hi,
                l3_decay_hi,
                l2_decay_hi,
            ]
        )
        x0 = np.minimum(np.maximum(x0, lower), upper)

        def residual(vec: np.ndarray) -> np.ndarray:
            model = self._apply_vector(vec).beta(e)
            pieces: list[np.ndarray] = []
            w_data = float(anchors.weight_data) if anchors is not None else 1.0
            if np.any(data_mask):
                pieces.append(w_data * (model[data_mask] - y[data_mask]))
            if ba is not None and anchors is not None:
                use_ba = anchors.bare_atom_mask(e)
                if np.any(use_ba):
                    pieces.append(
                        float(anchors.weight_bare_atom) * (model[use_ba] - ba[use_ba])
                    )
                if anchors.data_windows:
                    use_extra = anchors.data_mask(e) & data_mask
                    if np.any(use_extra):
                        pieces.append(w_data * (model[use_extra] - y[use_extra]))
            if not pieces:
                return model - y
            return np.concatenate(pieces)

        opt = least_squares(residual, x0, bounds=(lower, upper), max_nfev=20_000)
        rmse = float(np.sqrt(np.mean(opt.fun**2)))
        return self._apply_vector(opt.x, rmse=rmse)

    def to_ionization_dict(self) -> dict[str, Any]:
        """Serialize to the ``ionization_edge.json`` schema used under ``bb/``."""
        if set(self.steps) != {"L3", "L2"}:
            raise ValueError("to_ionization_dict requires L3 and L2 steps")
        l3 = self.steps["L3"]
        l2 = self.steps["L2"]
        return {
            "bkg": float(self.continuum.bkg.value),
            "slope": float(self.continuum.slope.value),
            "edges": {
                "l3": {
                    "edge_energy": float(l3.energy.value),
                    "height": float(l3.height.value),
                    "width": float(l3.width.value),
                    "decay": float(l3.decay.value) if l3.decay is not None else 0.0,
                },
                "l2": {
                    "edge_energy": float(l2.energy.value),
                    "height": float(l2.height.value),
                    "width": float(l2.width.value),
                    "decay": float(l2.decay.value) if l2.decay is not None else 0.0,
                },
            },
        }
