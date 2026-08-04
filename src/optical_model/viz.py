"""Matplotlib visualization for optical models and refine results."""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from .edge import ContinuumAnchorRegions
from .optics import OpticalModel
from .refine import RefineResult

MANUSCRIPT_WIDTH_IN = 3.35


def shade_anchors(
    ax: Axes,
    anchors: ContinuumAnchorRegions,
    *,
    label_once: bool = True,
    color: str = "C1",
    alpha: float = 0.12,
) -> None:
    """Shade far pre-/post-edge continuum bare-atom anchor windows on ``ax``."""
    labeled = False
    for lo, hi, name in (
        (*anchors.far_pre, "bare-atom anchor (pre)"),
        (*anchors.far_post, "bare-atom anchor (post)"),
    ):
        label = None
        if label_once and not labeled:
            label = name
            labeled = True
        elif not label_once:
            label = name
        ax.axvspan(lo, hi, color=color, alpha=alpha, lw=0, label=label)


def shade_excludes(
    ax: Axes,
    exclude_windows: tuple[tuple[float, float], ...],
    *,
    label_once: bool = True,
    color: str = "C3",
    alpha: float = 0.12,
) -> None:
    """Shade inspect-only exclude bands on ``ax``."""
    labeled = False
    for lo, hi in exclude_windows:
        label = None
        if label_once and not labeled:
            label = "inspect-only artifact"
            labeled = True
        elif not label_once:
            label = "inspect-only artifact"
        ax.axvspan(lo, hi, color=color, alpha=alpha, lw=0, label=label)


def _figure_size(manuscript: bool, *, wide: bool = False) -> tuple[float, float]:
    if manuscript:
        width = MANUSCRIPT_WIDTH_IN * (2.0 if wide else 1.0)
        return (width, width * 0.75)
    return (9.0, 6.0) if wide else (9.0, 4.0)


def plot_oc(
    optics: OpticalModel,
    energy: np.ndarray,
    *,
    show: Sequence[str] = ("beta", "delta"),
    peaks: str = "decompose",
    data_beta: np.ndarray | None = None,
    data_delta: np.ndarray | None = None,
    bare_atom: np.ndarray | None = None,
    ax: Axes | Sequence[Axes] | None = None,
    manuscript: bool = False,
    xlim: tuple[float, float] | None = (930.0, 970.0),
) -> tuple[Figure, list[Axes]]:
    """Plot optical constants for ``optics`` on ``energy``.

    Parameters
    ----------
    optics : OpticalModel
        Model to evaluate.
    energy : numpy.ndarray
        Energy grid in eV.
    show : sequence of str, optional
        Channels among ``\"beta\"`` and ``\"delta\"``.
    peaks : {\"off\", \"decompose\", \"total_only\"}
        Peak visualization mode for the beta panel.
    data_beta, data_delta : numpy.ndarray, optional
        Experimental overlays.
    bare_atom : numpy.ndarray, optional
        Black bare-atom reference on the beta panel.
    ax : Axes or sequence of Axes, optional
        Existing axes; created when omitted.
    manuscript : bool, optional
        Use 3.35 in single-column width when creating a figure.
    xlim : tuple of float, optional
        X limits applied to all axes.
    """
    channels = list(show)
    n = len(channels)
    if ax is None:
        fig, axes_arr = plt.subplots(
            n, 1, figsize=_figure_size(manuscript), sharex=True
        )
        axes = [axes_arr] if n == 1 else list(np.ravel(axes_arr))
    else:
        axes = [ax] if isinstance(ax, Axes) else list(ax)
        fig = axes[0].figure
    if len(axes) != n:
        raise ValueError(f"Expected {n} axes for show={channels}, got {len(axes)}")

    e = np.asarray(energy, dtype=float)
    background = optics.background_beta(e)
    beta_model = optics.beta(e)
    e_shift = e + float(optics.energy_offset.value)
    scale = float(optics.density_scale.value)

    for axis, channel in zip(axes, channels, strict=True):
        if channel == "beta":
            if data_beta is not None:
                axis.plot(e, data_beta, color="0.2", lw=0.8, label="exp beta")
            if bare_atom is not None:
                axis.plot(e, bare_atom, color="black", lw=1.0, label="bare atom")
            if peaks == "decompose":
                axis.plot(
                    e, background, color="0.5", lw=1.0, ls="--", label="step edge"
                )
                colors = plt.cm.viridis(
                    np.linspace(0.05, 0.95, max(len(optics.peaks), 1))
                )
                for color, peak in zip(colors, optics.peaks, strict=False):
                    peak_curve = background + scale * peak.beta(e_shift)
                    axis.fill_between(
                        e, background, peak_curve, color=color, alpha=0.35, lw=0
                    )
                    axis.plot(e, peak_curve, color=color, lw=0.7)
            if peaks != "off":
                axis.plot(e, beta_model, color="C1", lw=1.5, label="model")
            axis.set_ylabel(r"$\beta$")
        elif channel == "delta":
            delta_model = optics.delta_kk(e)
            if data_delta is not None:
                axis.plot(e, data_delta, color="C2", lw=0.9, label="exp delta")
            axis.plot(
                e, delta_model, color="C1", lw=1.0, ls="--", label="model delta (KK)"
            )
            axis.set_ylabel(r"$\delta$")
        else:
            raise ValueError(f"Unknown channel: {channel!r}")
        axis.legend(frameon=False, fontsize=8)
        if xlim is not None:
            axis.set_xlim(*xlim)
    axes[-1].set_xlabel("Energy (eV)")
    fig.tight_layout()
    return fig, axes


def plot_peaks(
    optics: OpticalModel,
    energy: np.ndarray,
    *,
    data_beta: np.ndarray | None = None,
    ax: Axes | None = None,
    manuscript: bool = False,
    xlim: tuple[float, float] | None = (930.0, 970.0),
    title: str | None = None,
) -> tuple[Figure, Axes]:
    """Plot step edge plus each peak as continuum + peak (building-block style)."""
    if ax is None:
        fig, ax = plt.subplots(figsize=_figure_size(manuscript))
    else:
        fig = ax.figure
    e = np.asarray(energy, dtype=float)
    background = optics.background_beta(e)
    beta_model = optics.beta(e)
    if data_beta is not None:
        ax.plot(e, data_beta, color="0.2", lw=0.8, label="exp beta")
    ax.plot(e, background, color="0.5", lw=1.0, ls="--", label="step edge")
    colors = plt.cm.viridis(np.linspace(0.05, 0.95, max(len(optics.peaks), 1)))
    scale = float(optics.density_scale.value)
    e_shift = e + float(optics.energy_offset.value)
    for color, peak in zip(colors, optics.peaks, strict=False):
        peak_curve = background + scale * peak.beta(e_shift)
        ax.fill_between(e, background, peak_curve, color=color, alpha=0.35, lw=0)
        ax.plot(e, peak_curve, color=color, lw=0.7)
    ax.plot(e, beta_model, color="C1", lw=1.5, label="model total")
    ax.set_ylabel(r"$\beta$")
    ax.set_xlabel("Energy (eV)")
    if title:
        ax.set_title(title)
    ax.legend(frameon=False, fontsize=8)
    if xlim is not None:
        ax.set_xlim(*xlim)
    fig.tight_layout()
    return fig, ax


def plot_refine_comparison(
    result: RefineResult,
    *,
    manuscript: bool = False,
    xlim: tuple[float, float] | None = (930.0, 970.0),
) -> tuple[Figure, np.ndarray]:
    """Plot beta/delta model vs experiment and relative residuals for a refine."""
    fig, axes = plt.subplots(
        2, 2, figsize=_figure_size(manuscript, wide=True), sharex=True
    )
    e = result.energy
    axes[0, 0].plot(e, result.beta_exp, color="C2", lw=0.9, label="exp beta")
    axes[0, 0].plot(e, result.beta_model, color="C1", lw=1.0, ls="--", label="model")
    axes[0, 0].set_ylabel(r"$\beta$")
    axes[0, 0].legend(frameon=False, fontsize=8)
    axes[0, 0].set_title(f"{result.optics.material or result.optics.chemical}: beta")

    axes[0, 1].plot(
        e, (result.beta_model - result.beta_exp) / result.beta_exp, color="C3", lw=0.8
    )
    axes[0, 1].axhline(0.0, color="0.5", lw=0.6)
    axes[0, 1].set_title("beta residual (model - exp)/exp")
    axes[0, 1].set_ylim(-0.05, 0.05)

    axes[1, 0].plot(e, result.delta_exp, color="C2", lw=0.9, label="exp delta")
    axes[1, 0].plot(
        e, result.delta_model, color="C1", lw=1.0, ls="--", label="model delta (KK)"
    )
    axes[1, 0].set_ylabel(r"$\delta$")
    axes[1, 0].set_xlabel("Energy (eV)")
    axes[1, 0].legend(frameon=False, fontsize=8)
    axes[1, 0].set_title(f"{result.optics.material or result.optics.chemical}: delta")

    axes[1, 1].plot(
        e,
        (result.delta_model - result.delta_exp) / result.delta_exp,
        color="C3",
        lw=0.8,
    )
    axes[1, 1].axhline(0.0, color="0.5", lw=0.6)
    axes[1, 1].set_xlabel("Energy (eV)")
    axes[1, 1].set_title("delta residual (model - exp)/exp")
    axes[1, 1].set_ylim(-0.05, 0.05)
    if xlim is not None:
        for axis in axes.ravel():
            axis.set_xlim(*xlim)
    fig.tight_layout()
    return fig, axes
