"""Ionization step edge: continuum plus numbered K/L erf steps.

K-edge continua can lock to bare-atom beta as piecewise polynomials
blended by an error function across the ionization jump
(:meth:`StepEdge.from_bare_atom`). Additive linear continuum plus erf
steps remains the L-edge path when ``pieces`` is unset.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.polynomial.polynomial import polyder, polyfit, polyval
from scipy.optimize import least_squares
from scipy.special import erf

from .parameter import Parameter


@dataclass(frozen=True)
class ContinuumAnchorRegions:
    """Far pre-/post-edge windows where the step continuum tracks bare atom.

    Bare-atom matching is the easy, dense constraint in ``far_pre`` /
    ``far_post``. Optional ``connection`` extends that bare-atom residual
    through the ionization jump and near-post-edge so a delayed erf cannot
    undershoot bare atom around 300 eV on carbon K-edge. Experimental beta
    remains the primary data target on the usual ``fit_mask``; optional
    ``data_windows`` add a weak extra data emphasis on sparse trusted
    off-resonance points.

    ``far_pre`` and ``far_post`` are required. Supply windows explicitly or
    via dumpable material presets under ``optical_model.materials``.
    """

    far_pre: tuple[float, float]
    far_post: tuple[float, float]
    weight_bare_atom: float = 2.0
    weight_data: float = 1.0
    data_windows: tuple[tuple[float, float], ...] = ()
    connection: tuple[float, float] | None = None

    def with_far_post(self, far_post: tuple[float, float]) -> ContinuumAnchorRegions:
        """Return a copy with replaced far-post window, keeping ``connection``.

        Parameters
        ----------
        far_post : tuple of float
            Inclusive ``(lo, hi)`` eV window for the post-edge data residual.
        """
        return replace(self, far_post=far_post)

    def bare_atom_mask(self, energy: np.ndarray) -> np.ndarray:
        """Return True on far-pre, far-post, and optional connection points."""
        e = np.asarray(energy, dtype=float)
        lo_p, hi_p = self.far_pre
        lo_t, hi_t = self.far_post
        mask = ((e >= lo_p) & (e <= hi_p)) | ((e >= lo_t) & (e <= hi_t))
        if self.connection is not None:
            lo_c, hi_c = self.connection
            mask |= (e >= lo_c) & (e <= hi_c)
        return mask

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


def _erf_weight(energy: np.ndarray, edge: float, width: float) -> np.ndarray:
    e = np.asarray(energy, dtype=float)
    w = max(float(width), np.finfo(float).tiny)
    return 0.5 * (1.0 + erf((e - float(edge)) / w))


@dataclass(frozen=True)
class PolynomialPiece:
    """Polynomial continuum on one side of an ionization jump.

    Evaluates ``sum c_k (E - pivot)^k`` with low-to-high coefficients
    matching :func:`numpy.polynomial.polynomial.polyval`.

    Parameters
    ----------
    coeffs : tuple of float
        Polynomial coefficients, constant term first.
    pivot : float, optional
        Energy origin in eV subtracted before evaluating powers.
    """

    coeffs: tuple[float, ...]
    pivot: float = 0.0

    @classmethod
    def fit(
        cls,
        energy: np.ndarray,
        beta: np.ndarray,
        degree: int,
        *,
        pivot: float,
    ) -> PolynomialPiece:
        """Fit a polynomial to ``beta`` versus ``energy - pivot``.

        Parameters
        ----------
        energy : numpy.ndarray
            Sample energies in eV.
        beta : numpy.ndarray
            Absorption samples on ``energy``.
        degree : int
            Requested polynomial degree; reduced when fewer samples exist.
        pivot : float
            Energy origin in eV.

        Returns
        -------
        PolynomialPiece
            Least-squares polynomial on the shifted energy axis.

        Raises
        ------
        ValueError
            If ``energy`` is empty or ``degree`` is negative.
        """
        e = np.asarray(energy, dtype=float)
        y = np.asarray(beta, dtype=float)
        if e.size == 0:
            raise ValueError("PolynomialPiece.fit requires at least one sample")
        if y.shape != e.shape:
            raise ValueError("beta must match energy shape")
        deg = min(max(int(degree), 0), int(e.size) - 1)
        coeffs = polyfit(e - float(pivot), y, deg)
        return cls(coeffs=tuple(float(c) for c in coeffs), pivot=float(pivot))

    def beta(self, energy: np.ndarray) -> np.ndarray:
        """Evaluate this polynomial on ``energy``."""
        e = np.asarray(energy, dtype=float)
        return polyval(e - float(self.pivot), self.coeffs)

    def deriv(self, energy: np.ndarray) -> np.ndarray:
        """Evaluate the energy derivative of this polynomial on ``energy``.

        Parameters
        ----------
        energy : numpy.ndarray
            Photon energies in eV.

        Returns
        -------
        numpy.ndarray
            ``d(beta)/dE`` at each sample; zeros for a constant piece.
        """
        e = np.asarray(energy, dtype=float)
        dcoeff = polyder(self.coeffs)
        if dcoeff.size == 0:
            return np.zeros(e.shape, dtype=float)
        return polyval(e - float(self.pivot), dcoeff)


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
    """Continuum plus an ordered set of named ionization steps (K or L edges).

    When ``pieces`` is set, :meth:`beta` is the nested erf blend of those
    polynomials and the diagnostic ``continuum`` / height / decay values
    do not enter the evaluation. When ``pieces`` is ``None``, beta is the
    additive linear continuum plus :meth:`IonizationStep.beta`.

    Attributes
    ----------
    continuum : Continuum
        Linear background used on the additive path, or frozen diagnostics
        of ``P_pre`` when ``pieces`` is set.
    steps : dict of str to IonizationStep
        Named ionization jumps in energy order.
    rmse : float
        Residual RMS from the last continuum construction.
    pieces : tuple of PolynomialPiece or None
        Pre- and post-edge polynomials for erf blending. ``None`` selects
        the additive continuum-plus-step evaluation.
    """

    continuum: Continuum
    steps: dict[str, IonizationStep]
    rmse: float = float("nan")
    pieces: tuple[PolynomialPiece, ...] | None = None

    def __post_init__(self) -> None:
        if not self.steps:
            raise ValueError("StepEdge requires at least one ionization step")
        if self.pieces is not None and len(self.pieces) != len(self.steps) + 1:
            raise ValueError(
                "pieces must contain one more polynomial than ionization steps"
            )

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
                            300.0, name="step.K.E", units="eV", bounds=(284.0, 320.0)
                        ),
                        height=Parameter(1e-3, name="step.K.height", bounds=(0.0, 1e3)),
                        width=Parameter(
                            1.0, name="step.K.width", units="eV", bounds=(0.1, 20.0)
                        ),
                        decay=Parameter(0.0, name="step.K.decay", vary=True),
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
    def from_bare_atom(
        cls,
        energy: np.ndarray,
        bare_atom: np.ndarray,
        *,
        degree: int = 3,
        width_ev: float = 0.25,
        exclude_half_width_ev: float | None = None,
        template: StepEdge | None = None,
    ) -> StepEdge:
        """Lock a single K-edge continuum to bare-atom beta off the jump.

        Fits independent polynomials to bare-atom beta on either side of
        the ionization energy (the maximum of ``d(bare_atom)/dE``),
        excluding a neighborhood of the discontinuity so the jump does not
        pollute the pieces. Evaluation is the erf blend

        ``(1 - S) P_pre + S P_post`` with
        ``S = 1/2 (1 + erf((E - E0) / w))``.

        Diagnostic ``bkg`` / ``slope`` / height / decay are frozen
        summaries of the polynomials and do not enter :meth:`beta`.
        Erf center and width stay free so a later data polish can delay
        the bridge relative to the bare-atom jump and change its
        breadth.

        Parameters
        ----------
        energy : numpy.ndarray
            Photon energy grid in eV.
        bare_atom : numpy.ndarray
            Bare-atom beta on ``energy``.
        degree : int, optional
            Polynomial degree of each piece. Reduced automatically when a
            side has fewer samples than ``degree + 1``.
        width_ev : float, optional
            Erf width ``w`` in eV bridging the two pieces.
        exclude_half_width_ev : float or None, optional
            Half-width in eV omitted around ``E0`` when fitting. Default
            is ``8 * width_ev``.
        template : StepEdge or None, optional
            Name, bounds, and step-key source. Default is the carbon K
            template from :meth:`for_element`.

        Returns
        -------
        StepEdge
            Frozen piecewise polynomials; erf center and width remain free.
            ``rmse`` is the RMS of ``model - bare_atom`` outside the
            excluded jump neighborhood.

        Raises
        ------
        ValueError
            If ``bare_atom`` does not match ``energy``, the grid is too
            short, ``degree`` is negative, ``template`` has more than one
            step, or either side of the jump has no samples.
        """
        e = np.asarray(energy, dtype=float)
        ba = np.asarray(bare_atom, dtype=float)
        if ba.shape != e.shape:
            raise ValueError("bare_atom must match energy shape")
        if int(degree) < 0:
            raise ValueError("degree must be >= 0")
        base = template if template is not None else cls.for_element("C", edge="K")
        if len(base.steps) != 1:
            raise ValueError(
                "from_bare_atom currently supports a single ionization step"
            )
        name, step = next(iter(base.steps.items()))
        try:
            e_jump = float(e[int(np.argmax(np.gradient(ba, e)))])
        except ValueError as exc:
            raise ValueError(
                "from_bare_atom requires at least two energy samples"
            ) from exc
        if step.energy.bounds is not None:
            lo, hi = step.energy.bounds
            e_jump = float(np.clip(e_jump, lo, hi))
        e_bridge = max(e_jump, float(step.energy.value))
        if step.energy.bounds is not None:
            lo, hi = step.energy.bounds
            e_bridge = float(np.clip(e_bridge, lo, hi))
        width = max(float(width_ev), np.finfo(float).tiny)
        if step.width.bounds is not None:
            width = float(step.width.clip(width))
        gap = (
            8.0 * width
            if exclude_half_width_ev is None
            else max(float(exclude_half_width_ev), 0.0)
        )
        min_pts = int(degree) + 1

        def side_masks(gap_ev: float) -> tuple[np.ndarray, np.ndarray]:
            return e <= (e_jump - gap_ev), e >= (e_jump + gap_ev)

        pre_m, post_m = side_masks(gap)
        while gap > 0.0 and (
            int(np.count_nonzero(pre_m)) < min_pts
            or int(np.count_nonzero(post_m)) < min_pts
        ):
            gap *= 0.5
            pre_m, post_m = side_masks(gap)
        if int(np.count_nonzero(pre_m)) < 1 or int(np.count_nonzero(post_m)) < 1:
            raise ValueError("from_bare_atom needs samples on both sides of the jump")
        p_pre = PolynomialPiece.fit(e[pre_m], ba[pre_m], degree, pivot=e_jump)
        p_post = PolynomialPiece.fit(e[post_m], ba[post_m], degree, pivot=e_jump)
        e0 = np.asarray([e_jump], dtype=float)
        pre0 = float(p_pre.beta(e0)[0])
        post0 = float(p_post.beta(e0)[0])
        dpre = float(p_pre.deriv(e0)[0])
        dpost = float(p_post.deriv(e0)[0])
        decay0 = dpost - dpre
        decay_src = step.decay
        if decay_src is None:
            decay_src = Parameter(0.0, name=f"step.{name}.decay", vary=False)
        continuum = Continuum(
            bkg=base._frozen_parameter(
                base.continuum.bkg, float(p_pre.beta(np.asarray([0.0]))[0])
            ),
            slope=base._frozen_parameter(base.continuum.slope, dpre),
        )
        steps = {
            name: IonizationStep(
                name=step.name,
                energy=Parameter(
                    float(e_bridge),
                    name=step.energy.name,
                    bounds=step.energy.bounds,
                    vary=True,
                    units=step.energy.units,
                ),
                height=base._frozen_parameter(step.height, post0 - pre0),
                width=Parameter(
                    float(width),
                    name=step.width.name,
                    bounds=step.width.bounds,
                    vary=True,
                    units=step.width.units,
                ),
                decay=base._frozen_parameter(decay_src, decay0),
            )
        }
        mix = _erf_weight(e, e_jump, width)
        model = (1.0 - mix) * p_pre.beta(e) + mix * p_post.beta(e)
        away = np.abs(e - e_jump) > gap
        rmse = (
            float(np.sqrt(np.mean((model[away] - ba[away]) ** 2)))
            if np.any(away)
            else float("nan")
        )
        return cls(
            continuum=continuum,
            steps=steps,
            rmse=rmse,
            pieces=(p_pre, p_post),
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
        """Evaluate the ionization continuum on ``energy``.

        With ``pieces`` set, returns the nested erf blend of those
        polynomials. Otherwise returns additive linear continuum plus
        each :meth:`IonizationStep.beta`.
        """
        e = np.asarray(energy, dtype=float)
        if self.pieces is None:
            out = self.continuum.beta(e)
            for step in self.steps.values():
                out = out + step.beta(e)
            return out
        y = self.pieces[0].beta(e)
        for piece, step in zip(self.pieces[1:], self.steps.values(), strict=True):
            mix = _erf_weight(e, float(step.energy.value), float(step.width.value))
            y = (1.0 - mix) * y + mix * piece.beta(e)
        return y

    def replace_bridge(self, energies: np.ndarray, widths: np.ndarray) -> StepEdge:
        """Return a copy with erf centers and widths replaced.

        Polynomial pieces, continuum diagnostics, and step heights / decays
        stay unchanged. ``energies`` and ``widths`` follow ``steps``
        insertion order.

        Parameters
        ----------
        energies : numpy.ndarray
            Erf centers in eV, one per ionization step.
        widths : numpy.ndarray
            Erf widths in eV, one per ionization step.

        Returns
        -------
        StepEdge
            Copy with updated bridge parameters.

        Raises
        ------
        ValueError
            If ``energies`` or ``widths`` do not match the number of steps.
        """
        e_bridge = np.asarray(energies, dtype=float).reshape(-1)
        w_bridge = np.asarray(widths, dtype=float).reshape(-1)
        n = len(self.steps)
        if e_bridge.size != n or w_bridge.size != n:
            raise ValueError("energies and widths must match the number of steps")
        rebuilt: dict[str, IonizationStep] = {}
        for i, (name, step) in enumerate(self.steps.items()):
            rebuilt[name] = IonizationStep(
                name=step.name,
                energy=self._copy_parameter(step.energy, float(e_bridge[i])),
                height=step.height,
                width=self._copy_parameter(step.width, float(w_bridge[i])),
                decay=step.decay,
            )
        return StepEdge(
            continuum=self.continuum,
            steps=rebuilt,
            rmse=self.rmse,
            pieces=self.pieces,
        )

    def _decay_value(self, name: str) -> float:
        decay = self.steps[name].decay
        return 0.0 if decay is None else float(decay.value)

    def _seed_edge_energy_from_bare_atom(
        self, energy: np.ndarray, bare_atom: np.ndarray
    ) -> StepEdge:
        if len(self.steps) != 1:
            return self
        e = np.asarray(energy, dtype=float)
        ba = np.asarray(bare_atom, dtype=float)
        e_jump = float(e[int(np.argmax(np.gradient(ba, e)))])
        name, step = next(iter(self.steps.items()))
        if step.energy.bounds is not None:
            lo, hi = step.energy.bounds
            e_jump = float(np.clip(e_jump, lo, hi))
        steps = dict(self.steps)
        steps[name] = IonizationStep(
            name=step.name,
            energy=self._copy_parameter(step.energy, e_jump),
            height=step.height,
            width=step.width,
            decay=step.decay,
        )
        return StepEdge(
            continuum=self.continuum,
            steps=steps,
            rmse=self.rmse,
            pieces=self.pieces,
        )

    def _seed_linear_continuum(
        self,
        energy: np.ndarray,
        beta: np.ndarray,
        *,
        bare_atom: np.ndarray | None,
        anchors: ContinuumAnchorRegions | None,
    ) -> np.ndarray:
        x0 = self._to_vector()
        if anchors is None or len(self.steps) != 1:
            return x0
        e = np.asarray(energy, dtype=float)
        y = np.asarray(beta, dtype=float)
        step = next(iter(self.steps.values()))
        edge_energy = float(step.energy.value)
        pre = (e >= anchors.far_pre[0]) & (e <= anchors.far_pre[1])
        post = (e >= anchors.far_post[0]) & (e <= anchors.far_post[1])
        if not np.any(pre) or not np.any(post):
            return x0
        blocks: list[np.ndarray] = []
        targets: list[np.ndarray] = []

        def add_window(
            window: np.ndarray, target: np.ndarray, weight: float, *, is_post: bool
        ) -> None:
            n = int(np.count_nonzero(window))
            if n == 0 or weight == 0.0:
                return
            ee = e[window]
            if is_post:
                design = np.column_stack([np.ones(n), ee, np.ones(n), ee - edge_energy])
            else:
                design = np.column_stack([np.ones(n), ee, np.zeros(n), np.zeros(n)])
            blocks.append(float(weight) * design)
            targets.append(float(weight) * target[window])

        w_data = float(anchors.weight_data)
        w_ba = float(anchors.weight_bare_atom)
        add_window(pre, y, w_data, is_post=False)
        add_window(post, y, w_data, is_post=True)
        if bare_atom is not None:
            ba_seed = np.asarray(bare_atom, dtype=float)
            add_window(pre, ba_seed, w_ba, is_post=False)
            add_window(post, ba_seed, w_ba, is_post=True)
        if not blocks:
            return x0
        coef, *_ = np.linalg.lstsq(
            np.vstack(blocks), np.concatenate(targets), rcond=None
        )
        x0[0] = float(coef[0])
        x0[1] = float(coef[1])
        x0[3] = max(float(coef[2]), 0.0)
        x0[5] = float(coef[3])
        return x0

    def _copy_parameter(self, param: Parameter, value: float) -> Parameter:
        return Parameter(
            float(value),
            name=param.name,
            bounds=param.bounds,
            vary=param.vary,
            units=param.units,
        )

    def _frozen_parameter(self, param: Parameter, value: float) -> Parameter:
        return Parameter(
            float(value),
            name=param.name,
            bounds=param.bounds,
            vary=False,
            units=param.units,
        )

    def rescaled(self, scale: float) -> StepEdge:
        """Return a copy with continuum and step heights scaled by ``scale``.

        Parameters
        ----------
        scale : float
            Multiplier applied to ``bkg``, ``slope``, polynomial
            coefficients when ``pieces`` is set, and each step height
            (and decay, when present) so the template lands on a new
            absolute beta scale.
        """
        factor = float(scale)
        scaled_pieces = None
        if self.pieces is not None:
            scaled_pieces = tuple(
                PolynomialPiece(
                    coeffs=tuple(factor * coeff for coeff in piece.coeffs),
                    pivot=piece.pivot,
                )
                for piece in self.pieces
            )
        steps: dict[str, IonizationStep] = {}
        for name, step in self.steps.items():
            decay = step.decay
            steps[name] = IonizationStep(
                name=step.name,
                energy=self._copy_parameter(step.energy, float(step.energy.value)),
                height=self._copy_parameter(
                    step.height, factor * float(step.height.value)
                ),
                width=self._copy_parameter(step.width, float(step.width.value)),
                decay=(
                    None
                    if decay is None
                    else self._copy_parameter(decay, factor * float(decay.value))
                ),
            )
        return StepEdge(
            continuum=Continuum(
                bkg=self._copy_parameter(
                    self.continuum.bkg, factor * float(self.continuum.bkg.value)
                ),
                slope=self._copy_parameter(
                    self.continuum.slope, factor * float(self.continuum.slope.value)
                ),
            ),
            steps=steps,
            rmse=self.rmse,
            pieces=scaled_pieces,
        )

    def _to_vector(self) -> np.ndarray:
        values = [
            float(self.continuum.bkg.value),
            float(self.continuum.slope.value),
        ]
        for name in self.steps:
            step = self.steps[name]
            values.extend(
                [
                    float(step.energy.value),
                    float(step.height.value),
                    float(step.width.value),
                    self._decay_value(name),
                ]
            )
        return np.array(values, dtype=float)

    def _apply_vector(
        self, values: np.ndarray, *, rmse: float = float("nan")
    ) -> StepEdge:
        steps: dict[str, IonizationStep] = {}
        offset = 2
        for name, step in self.steps.items():
            decay = step.decay
            decay_vary = True if decay is None else bool(decay.vary)
            decay_name = "step." + name + ".decay" if decay is None else decay.name
            steps[name] = IonizationStep(
                name=step.name,
                energy=self._copy_parameter(step.energy, float(values[offset])),
                height=self._copy_parameter(step.height, float(values[offset + 1])),
                width=self._copy_parameter(step.width, float(values[offset + 2])),
                decay=Parameter(
                    float(values[offset + 3]),
                    name=decay_name,
                    vary=decay_vary,
                ),
            )
            offset += 4
        return StepEdge(
            continuum=Continuum(
                bkg=self._copy_parameter(self.continuum.bkg, float(values[0])),
                slope=self._copy_parameter(self.continuum.slope, float(values[1])),
            ),
            steps=steps,
            rmse=rmse,
            pieces=self.pieces,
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
        """Fit continuum and ionization steps to background beta.

        A single K step with ``bare_atom`` provided is locked to that
        reference via :meth:`from_bare_atom` (piecewise polynomials
        blended by an error function). Experimental beta is then ignored
        for the continuum so resonances cannot pull the jump. L-edge and
        K-edge fits without ``bare_atom`` keep the additive linear plus
        erf least-squares path.

        Edge energies move within ``+/- edge_energy_window_ev`` of the start
        when ``vary_edge_energies`` is ``True``; otherwise they stay fixed at
        the template values (useful for spectroscopic from-scratch builds).
        Supports any ``StepEdge`` (single K step or L3+L2).

        Linear continuum slope alone cannot match different far-pre and
        far-post bare-atom slopes; per-step post-edge ``decay`` terms are
        therefore free so the effective post-edge slope can track bare atom
        independently of the pre-edge continuum.

        When ``bare_atom`` and ``anchors`` are provided on the additive
        path, the objective also pulls the step continuum toward
        bare-atom beta in the far pre-/post-edge windows and optional
        ``connection`` window (strong term) and toward experimental data
        in the weaker data windows.

        Parameters
        ----------
        energy : numpy.ndarray
            Photon energy grid in eV.
        beta : numpy.ndarray
            Experimental (or background) beta on ``energy``.
        edge_energy_window_ev : float, optional
            Half-width allowed for each step energy when
            ``vary_edge_energies`` is ``True``.
        vary_edge_energies : bool, optional
            When ``False``, each step energy is held at its template value.
        bare_atom : numpy.ndarray or None, optional
            Bare-atom beta on ``energy`` used with ``anchors``.
        anchors : ContinuumAnchorRegions or None, optional
            Far pre-/post-edge windows and residual weights.
        fit_mask : numpy.ndarray or None, optional
            If set, experimental residuals are restricted to these points
            (inspect-only artifact bands should be False).
        max_step_width_ev : float, optional
            Hard upper bound on erf widths.
        max_continuum_slope : float or None, optional
            Hard upper bound on continuum slope when set (``0`` forbids rising
            pre-edge continuum).
        max_step_decay : float or None, optional
            Hard upper bound on each step decay when set (``0`` keeps
            post-edge connection slopes non-positive).

        Returns
        -------
        StepEdge
            Fitted continuum and steps; ``rmse`` is the residual RMS of the
            concatenated objective.

        Raises
        ------
        ValueError
            If ``bare_atom`` or ``fit_mask`` do not match ``energy``.
        """
        e = np.asarray(energy, dtype=float)
        y = np.asarray(beta, dtype=float)
        if bare_atom is not None:
            ba = np.asarray(bare_atom, dtype=float)
            if ba.shape != e.shape:
                raise ValueError("bare_atom must match energy shape")
        else:
            ba = None
        if ba is not None and len(self.steps) == 1:
            width = min(0.25, float(max_step_width_ev))
            return type(self).from_bare_atom(
                e,
                ba,
                width_ev=width,
                template=self,
            )
        seeded = (
            self._seed_edge_energy_from_bare_atom(e, ba) if ba is not None else self
        )
        if fit_mask is None:
            data_mask = np.ones(e.shape, dtype=bool)
        else:
            data_mask = np.asarray(fit_mask, dtype=bool)
            if data_mask.shape != e.shape:
                raise ValueError("fit_mask must match energy shape")
        x0 = seeded._seed_linear_continuum(e, y, bare_atom=ba, anchors=anchors)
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
        decay_span = max(
            5.0e-6,
            50.0 * abs(float(x0[1])) + 1.0e-12,
            2.0 * abs(float(x0[5])),
        )
        decay_hi_cap = (
            decay_span
            if max_step_decay is None
            else min(decay_span, float(max_step_decay))
        )
        slope_hi = x0[1] + span_slope
        if max_continuum_slope is not None:
            slope_hi = min(slope_hi, float(max_continuum_slope))
        slope_lo = x0[1] - span_slope
        if slope_hi <= slope_lo:
            slope_lo = float(slope_hi) - 1e-12
        width_hi = float(max_step_width_ev)
        lower = [x0[0] - span_bkg, slope_lo]
        upper = [x0[0] + span_bkg, slope_hi]
        offset = 2
        for step in seeded.steps.values():
            e0 = float(x0[offset])
            lo_e = e0 - e_slack
            hi_e = e0 + e_slack
            if step.energy.bounds is not None:
                lo_e = max(lo_e, float(step.energy.bounds[0]))
                hi_e = min(hi_e, float(step.energy.bounds[1]))
            if hi_e <= lo_e:
                lo_e = float(hi_e) - 1e-12
            h0 = float(x0[offset + 1])
            decay_vary = step.decay is None or bool(step.decay.vary)
            d0 = float(x0[offset + 3])
            decay_lo = d0 if not decay_vary else -decay_span
            decay_hi = d0 if not decay_vary else decay_hi_cap
            if decay_vary and decay_hi <= decay_lo:
                decay_lo = float(decay_hi) - 1e-12
            lower.extend([lo_e, 0.0, 0.1, decay_lo])
            upper.extend([hi_e, 10.0 * abs(h0) + 1e-12, width_hi, decay_hi])
            offset += 4
        lower_arr = np.array(lower, dtype=float)
        upper_arr = np.array(upper, dtype=float)
        x0 = np.minimum(np.maximum(x0, lower_arr), upper_arr)
        x_scale = np.empty_like(x0)
        x_scale[0] = max(abs(float(x0[0])), 1e-3)
        x_scale[1] = max(abs(float(x0[1])), 1e-6)
        scale_offset = 2
        for _ in seeded.steps:
            x_scale[scale_offset] = max(abs(float(x0[scale_offset])), 1.0)
            x_scale[scale_offset + 1] = max(abs(float(x0[scale_offset + 1])), 1e-4)
            x_scale[scale_offset + 2] = max(abs(float(x0[scale_offset + 2])), 0.1)
            x_scale[scale_offset + 3] = max(abs(float(x0[scale_offset + 3])), 1e-6)
            scale_offset += 4

        def residual(vec: np.ndarray) -> np.ndarray:
            model = seeded._apply_vector(vec).beta(e)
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

        opt = least_squares(
            residual,
            x0,
            bounds=(lower_arr, upper_arr),
            x_scale=x_scale,
            max_nfev=20_000,
        )
        rmse = float(np.sqrt(np.mean(opt.fun**2)))
        return seeded._apply_vector(opt.x, rmse=rmse)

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
