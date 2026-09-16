"""Manuscript figure helpers for scattering-mode demos."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from _common import MANUSCRIPT_DPI, MANUSCRIPT_FIGWIDTH_IN
from matplotlib.axes import Axes
from matplotlib.colors import LogNorm, Normalize
from matplotlib.figure import Figure
from matplotlib.patches import Circle, FancyBboxPatch, Polygon
from matplotlib.ticker import LogLocator, MaxNLocator, ScalarFormatter


def _sci_formatter() -> ScalarFormatter:
    fmt = ScalarFormatter(useMathText=True)
    fmt.set_scientific(True)
    fmt.set_powerlimits((-2, 2))
    return fmt


def apply_scientific_yaxis(ax: Axes) -> None:
    """Format the y-axis with scientific notation."""
    ax.yaxis.set_major_formatter(_sci_formatter())
    ax.yaxis.set_major_locator(MaxNLocator(4))


def log_norm_from_data(
    values: np.ndarray,
    *,
    floor: float = 1.0e-30,
    p_lo: float = 2.0,
    p_hi: float = 99.5,
) -> LogNorm:
    """Build a robust LogNorm from finite positive samples.

    Parameters
    ----------
    values :
        Array of intensities or reflectivities (NaNs ignored).
    floor :
        Absolute lower clip when no positive finite samples exist.
    p_lo, p_hi :
        Percentile clip used to avoid a few deep minima dominating the scale.

    Returns
    -------
    LogNorm
        Color norm spanning the clipped positive finite range.
    """
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite) & (finite > 0.0)]
    if finite.size == 0:
        return LogNorm(vmin=floor, vmax=floor * 10.0)
    vmin = float(np.percentile(finite, p_lo))
    vmax = float(np.percentile(finite, p_hi))
    dynamic_floor = vmax * 1.0e-8
    vmin = max(vmin, floor, dynamic_floor)
    vmax = max(vmax, vmin * 10.0)
    return LogNorm(vmin=vmin, vmax=vmax)


def plot_qe_heatmap(
    ax: Axes,
    q: np.ndarray,
    energies: np.ndarray,
    data: np.ndarray,
    *,
    xlabel: str,
    ylabel: str = "Energy (eV)",
    cbar_label: str,
    title: str | None = None,
    log_q: bool = False,
    log_z: bool = True,
    data_is_eq: bool = False,
    norm: Normalize | None = None,
    show_ylabel: bool = True,
    show_cbar: bool = True,
) -> Normalize:
    """Draw a (q, E) intensity or reflectivity map.

    Parameters
    ----------
    ax :
        Target axes.
    q :
        Momentum-transfer grid, shape ``(nq,)``.
    energies :
        Photon energies [eV], shape ``(nE,)``.
    data :
        Map values. Default shape ``(nq, nE)``; if ``data_is_eq`` then ``(nE, nq)``.
    xlabel, ylabel, cbar_label :
        Axis and colorbar labels.
    title :
        Optional axes title.
    log_q :
        If True, use a log-scaled q axis.
    log_z :
        If True, use a logarithmic color scale.
    data_is_eq :
        If True, ``data`` is already ordered as (energy, q).
    norm :
        Optional shared color norm (e.g. across Rs/Rp panels).
    show_ylabel :
        If False, omit the energy ylabel (useful for adjacent panels).
    show_cbar :
        If False, skip the colorbar (when a shared bar is drawn elsewhere).

    Returns
    -------
    Normalize
        The color norm used for this panel.
    """
    z = np.asarray(data, dtype=float)
    if not data_is_eq:
        z = z.T
    if norm is None:
        norm = (
            log_norm_from_data(z)
            if log_z
            else Normalize(vmin=float(np.nanmin(z)), vmax=float(np.nanmax(z)))
        )
    mesh = ax.pcolormesh(q, energies, z, norm=norm, shading="auto", rasterized=True)
    if show_cbar:
        cbar = ax.figure.colorbar(
            mesh, ax=ax, label=cbar_label, pad=0.02, fraction=0.046
        )
        cbar.ax.yaxis.set_major_locator(MaxNLocator(4))
    if log_q:
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(LogLocator(base=10.0, numticks=5))
        ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs="auto", numticks=10))
    else:
        ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.set_xlabel(xlabel)
    if show_ylabel:
        ax.set_ylabel(ylabel)
    if title is not None:
        ax.set_title(title)
    ax.yaxis.set_major_locator(MaxNLocator(5))
    return norm


def draw_coreshell_sphere(
    ax: Axes,
    *,
    r_core_nm: float,
    r_outer_nm: float,
    core_label: str = "Cu",
    shell_label: str = "Cu$_2$O",
) -> None:
    """Draw a 2-D cross-section of a concentric core-shell sphere.

    Parameters
    ----------
    ax :
        Target axes (equal aspect).
    r_core_nm, r_outer_nm :
        Core and outer radii in nm.
    core_label, shell_label :
        Material labels placed on the schematic.
    """
    ax.set_aspect("equal")
    shell = Circle(
        (0.0, 0.0), r_outer_nm, facecolor="C1", edgecolor="k", lw=0.7, alpha=0.55
    )
    core = Circle(
        (0.0, 0.0), r_core_nm, facecolor="C0", edgecolor="k", lw=0.7, alpha=0.9
    )
    ax.add_patch(shell)
    ax.add_patch(core)
    ax.text(0.0, 0.0, core_label, ha="center", va="center", fontsize=8, color="w")
    ax.text(
        0.0,
        -0.70 * r_outer_nm,
        shell_label,
        ha="center",
        va="center",
        fontsize=7,
    )
    ax.text(
        0.0,
        r_outer_nm + 0.12 * r_outer_nm,
        rf"$R_{{\mathrm{{c}}}}={r_core_nm:g}$, $t={r_outer_nm - r_core_nm:g}$ nm",
        ha="center",
        va="bottom",
        fontsize=7,
    )
    pad = 1.15 * r_outer_nm
    ax.set_xlim(-pad, pad)
    ax.set_ylim(-pad, pad * 1.2)
    ax.set_xlabel("$x$ (nm)")
    ax.set_ylabel("$z$ (nm)")
    ax.set_title("Core-shell NP")
    ax.xaxis.set_major_locator(MaxNLocator(3))
    ax.yaxis.set_major_locator(MaxNLocator(3))


def _trapezoid_vertices(
    *,
    bot_cd: float,
    height: float,
    swa_deg: float,
    y0: float = 0.0,
) -> np.ndarray:
    """Return (4, 2) vertices for a centered upright trapezoid."""
    half = 0.5 * bot_cd
    inset = height / np.tan(np.deg2rad(swa_deg))
    return np.asarray(
        [
            [-half, y0],
            [half, y0],
            [half - inset, y0 + height],
            [-half + inset, y0 + height],
        ],
        dtype=float,
    )


def draw_coated_trapezoid(
    ax: Axes,
    *,
    pitch_nm: float,
    bot_cd_outer: float,
    height_outer: float,
    bot_cd_inner: float,
    height_inner: float,
    swa_deg: float,
    shell_nm: float,
    core_label: str = "Cu",
    shell_label: str = "Cu$_2$O",
) -> None:
    """Draw one pitch of a conformal core-shell trapezoid line grating.

    Parameters
    ----------
    ax :
        Target axes.
    pitch_nm :
        Grating pitch [nm].
    bot_cd_outer, height_outer :
        Outer (shell envelope) bottom CD and height [nm].
    bot_cd_inner, height_inner :
        Inner (core) bottom CD and height [nm].
    swa_deg :
        Sidewall angle in degrees from the substrate plane.
    shell_nm :
        Nominal shell thickness used for annotation.
    core_label, shell_label :
        Material labels.
    """
    ax.set_aspect("equal")
    outer = _trapezoid_vertices(
        bot_cd=bot_cd_outer, height=height_outer, swa_deg=swa_deg, y0=0.0
    )
    inner = _trapezoid_vertices(
        bot_cd=bot_cd_inner, height=height_inner, swa_deg=swa_deg, y0=0.0
    )
    ax.add_patch(
        Polygon(outer, closed=True, facecolor="C1", edgecolor="k", lw=0.7, alpha=0.55)
    )
    ax.add_patch(
        Polygon(inner, closed=True, facecolor="C0", edgecolor="k", lw=0.7, alpha=0.9)
    )
    half_pitch = 0.5 * pitch_nm
    ax.plot([-half_pitch, half_pitch], [0.0, 0.0], "k-", lw=0.9)
    ax.text(
        0.0,
        0.45 * height_inner,
        core_label,
        ha="center",
        va="center",
        fontsize=8,
        color="w",
    )
    ax.text(
        0.32 * bot_cd_outer,
        height_outer - 0.55 * shell_nm,
        shell_label,
        ha="left",
        va="center",
        fontsize=7,
    )
    ax.text(
        0.0,
        -0.18 * height_outer,
        rf"$p={pitch_nm:g}$, CD$={bot_cd_outer:g}$, $h={height_outer:g}$ nm",
        ha="center",
        va="top",
        fontsize=6.5,
    )
    ax.set_xlim(-half_pitch - 1.0, half_pitch + 1.0)
    ax.set_ylim(-0.35 * height_outer, height_outer + 0.2 * height_outer)
    ax.set_xlabel("$y$ (nm)")
    ax.set_ylabel("$z$ (nm)")
    ax.set_title("Coated grating")
    ax.xaxis.set_major_locator(MaxNLocator(3))
    ax.yaxis.set_major_locator(MaxNLocator(3))


def draw_xrr_stack(
    ax: Axes,
    *,
    layers: list[tuple[str, float, str]],
    width: float = 1.0,
) -> None:
    """Draw a vertical multilayer stack schematic (vacuum at top).

    Parameters
    ----------
    ax :
        Target axes.
    layers :
        Sequence of ``(label, thickness_A, color)`` from vacuum-side downward.
        Substrate may use thickness 0 (drawn with a fixed visual height).
    width :
        Horizontal span of the schematic in axes data units.
    """
    visual_heights: list[float] = []
    for _label, thick, _color in layers:
        if thick <= 0.0:
            visual_heights.append(22.0)
        else:
            visual_heights.append(max(float(thick), 10.0))
    total = float(sum(visual_heights))
    y = total
    for (label, thick, color), vh in zip(layers, visual_heights, strict=True):
        y -= vh
        ax.add_patch(
            FancyBboxPatch(
                (0.0, y),
                width,
                vh,
                boxstyle="square,pad=0",
                facecolor=color,
                edgecolor="k",
                lw=0.6,
                alpha=0.88,
            )
        )
        thick_txt = "" if thick <= 0.0 else rf" ${thick:g}\,\mathrm{{\AA}}$"
        ax.text(
            0.5 * width,
            y + 0.5 * vh,
            f"{label}{thick_txt}",
            ha="center",
            va="center",
            fontsize=6.5,
        )
    ax.set_xlim(0.0, width)
    ax.set_ylim(0.0, total)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("XRR stack")


def plot_ground_truth_optics(
    ax_delta: Axes,
    ax_beta: Axes,
    traces: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]],
    *,
    energy_window: tuple[float, float] | None = None,
) -> None:
    """Plot ground-truth delta and beta sharing one energy axis.

    Parameters
    ----------
    ax_delta, ax_beta :
        Stacked axes that should share ``x`` (energy). Only ``ax_beta`` keeps
        an energy label.
    traces :
        Sequence of ``(label, energy_eV, delta, beta)`` arrays.
    energy_window :
        Optional ``(e_min, e_max)`` display window in eV.
    """
    for i, (label, energy, delta, beta) in enumerate(traces):
        e = np.asarray(energy, dtype=float)
        d = np.asarray(delta, dtype=float)
        b = np.asarray(beta, dtype=float)
        if energy_window is not None:
            lo, hi = energy_window
            mask = (e >= lo) & (e <= hi)
            e, d, b = e[mask], d[mask], b[mask]
        color = f"C{i}"
        ax_delta.plot(e, d, color=color, label=label, lw=1.0)
        ax_beta.plot(e, b, color=color, label=label, lw=1.0)
    ax_delta.set_ylabel(r"$\delta$")
    ax_delta.set_title("Optical constants")
    ax_delta.tick_params(labelbottom=False)
    ax_delta.legend(fontsize=6, frameon=False, loc="best")
    apply_scientific_yaxis(ax_delta)
    ax_beta.set_xlabel("Energy (eV)")
    ax_beta.set_ylabel(r"$\beta$")
    apply_scientific_yaxis(ax_beta)
    ax_beta.xaxis.set_major_locator(MaxNLocator(4))


def optics_traces_from_frames(
    labeled_frames: list[tuple[str, object]],
) -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    """Build optics traces from DataFrames with energy/delta/beta columns.

    Parameters
    ----------
    labeled_frames :
        Sequence of ``(label, dataframe)`` pairs.

    Returns
    -------
    list
        Trace tuples suitable for :func:`plot_ground_truth_optics`.
    """
    traces: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    for label, frame in labeled_frames:
        traces.append(
            (
                label,
                np.asarray(frame["energy"], dtype=float),
                np.asarray(frame["delta"], dtype=float),
                np.asarray(frame["beta"], dtype=float),
            )
        )
    return traces


def _map_to_eq(data: np.ndarray, *, data_is_eq: bool) -> np.ndarray:
    z = np.asarray(data, dtype=float)
    return z if data_is_eq else z.T


def _draw_map_row(
    fig: Figure,
    map_axes: list[Axes],
    *,
    q: np.ndarray,
    energies: np.ndarray,
    maps: list[tuple[np.ndarray, str, str]],
    xlabel: str,
    log_q: bool,
    data_is_eq: bool,
    shared_norm: Normalize | None,
) -> None:
    meshes: list[tuple[object, str]] = []
    for i, (ax, (data, cbar_label, title)) in enumerate(
        zip(map_axes, maps, strict=True)
    ):
        z = _map_to_eq(data, data_is_eq=data_is_eq)
        norm = shared_norm if shared_norm is not None else log_norm_from_data(z)
        mesh = ax.pcolormesh(q, energies, z, norm=norm, shading="auto", rasterized=True)
        meshes.append((mesh, cbar_label))
        if log_q:
            ax.set_xscale("log")
            ax.xaxis.set_major_locator(LogLocator(base=10.0, numticks=5))
        else:
            ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.set_xlabel(xlabel)
        if i == 0:
            ax.set_ylabel("Energy (eV)")
        ax.set_title(title)
        ax.yaxis.set_major_locator(MaxNLocator(5))
    if shared_norm is not None:
        cbar = fig.colorbar(
            meshes[0][0], ax=map_axes, label=r"$R$", pad=0.02, fraction=0.035
        )
        cbar.ax.yaxis.set_major_locator(MaxNLocator(4))
        return
    for ax, (mesh, cbar_label) in zip(map_axes, meshes, strict=True):
        cbar = fig.colorbar(mesh, ax=ax, label=cbar_label, pad=0.02, fraction=0.046)
        cbar.ax.yaxis.set_major_locator(MaxNLocator(4))


def save_structure_and_heatmap(
    path: Path,
    *,
    draw_structure: Callable[[Axes], None],
    q: np.ndarray,
    energies: np.ndarray,
    maps: list[tuple[np.ndarray, str, str]],
    xlabel: str,
    log_q: bool = False,
    data_is_eq: bool = False,
    optics_traces: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] | None = None,
    energy_window: tuple[float, float] | None = None,
    figsize: tuple[float, float] | None = None,
    dpi: int = MANUSCRIPT_DPI,
    share_map_norm: bool = False,
) -> Figure:
    """Compose a manuscript-width structure / optics / map figure.

    Default width is :data:`~_common.MANUSCRIPT_FIGWIDTH_IN` (5.5 in). Delta sits
    above beta with a shared energy axis. When ``share_map_norm`` is True
    (typical for Rs/Rp), both maps use one LogNorm and a shared colorbar.

    Parameters
    ----------
    path :
        Output PNG path.
    draw_structure :
        Callable ``draw_structure(ax)``.
    q, energies :
        Shared grids for every heatmap panel.
    maps :
        List of ``(data, cbar_label, title)`` heatmap panels.
    xlabel :
        Shared q-axis label for heatmaps.
    log_q :
        Log-scale the q axis on heatmaps.
    data_is_eq :
        If True, each map array is shaped ``(nE, nq)``.
    optics_traces :
        Optional ground-truth optics traces.
    energy_window :
        Optional energy window for optics panels.
    figsize :
        Optional figure size; defaults to width 5.5 in.
    dpi :
        Raster resolution.
    share_map_norm :
        Share one color scale across all heatmap panels.

    Returns
    -------
    Figure
        The constructed figure.
    """
    n_maps = len(maps)
    has_optics = optics_traces is not None and len(optics_traces) > 0
    if figsize is None:
        height = 2.8 if n_maps == 1 else 4.0
        figsize = (MANUSCRIPT_FIGWIDTH_IN, height)

    shared_norm: Normalize | None = None
    if share_map_norm and n_maps >= 2:
        stacked = np.concatenate([np.asarray(m[0], dtype=float).ravel() for m in maps])
        shared_norm = log_norm_from_data(stacked)

    fig = plt.figure(figsize=figsize, layout="constrained")
    if has_optics and n_maps == 1:
        grid = fig.add_gridspec(2, 3, width_ratios=[1.0, 1.05, 1.35])
        ax_struct = fig.add_subplot(grid[:, 0])
        ax_delta = fig.add_subplot(grid[0, 1])
        ax_beta = fig.add_subplot(grid[1, 1], sharex=ax_delta)
        ax_map = fig.add_subplot(grid[:, 2])
        draw_structure(ax_struct)
        plot_ground_truth_optics(
            ax_delta, ax_beta, optics_traces, energy_window=energy_window
        )
        data, cbar_label, title = maps[0]
        plot_qe_heatmap(
            ax_map,
            q,
            energies,
            data,
            xlabel=xlabel,
            cbar_label=cbar_label,
            title=title,
            log_q=log_q,
            data_is_eq=data_is_eq,
        )
    elif has_optics:
        grid = fig.add_gridspec(
            2, 2, height_ratios=[1.0, 1.05], width_ratios=[1.0, 1.2]
        )
        ax_struct = fig.add_subplot(grid[0, 0])
        optics_gs = grid[0, 1].subgridspec(2, 1, hspace=0.08)
        ax_delta = fig.add_subplot(optics_gs[0, 0])
        ax_beta = fig.add_subplot(optics_gs[1, 0], sharex=ax_delta)
        draw_structure(ax_struct)
        plot_ground_truth_optics(
            ax_delta, ax_beta, optics_traces, energy_window=energy_window
        )
        map_gs = grid[1, :].subgridspec(1, n_maps, wspace=0.12)
        map_axes = [fig.add_subplot(map_gs[0, i]) for i in range(n_maps)]
        _draw_map_row(
            fig,
            map_axes,
            q=q,
            energies=energies,
            maps=maps,
            xlabel=xlabel,
            log_q=log_q,
            data_is_eq=data_is_eq,
            shared_norm=shared_norm,
        )
    else:
        grid = fig.add_gridspec(1, 1 + n_maps)
        ax_struct = fig.add_subplot(grid[0, 0])
        draw_structure(ax_struct)
        for i, (data, cbar_label, title) in enumerate(maps):
            ax = fig.add_subplot(grid[0, 1 + i])
            plot_qe_heatmap(
                ax,
                q,
                energies,
                data,
                xlabel=xlabel,
                cbar_label=cbar_label,
                title=title,
                log_q=log_q,
                data_is_eq=data_is_eq,
                norm=shared_norm,
            )

    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return fig
