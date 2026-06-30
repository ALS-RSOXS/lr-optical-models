"""
Plotting utilities for SAXS simulation output.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm


def plot_iq(
    q: np.ndarray,
    I: np.ndarray,
    ax: Optional[plt.Axes] = None,
    label: Optional[str] = None,
    **kwargs,
) -> plt.Axes:
    """
    Log-log plot of I(q).

    Parameters
    ----------
    q : q values [nm⁻¹]
    I : intensity array
    ax : existing Axes to draw on (creates a new figure if None)
    label : legend label
    **kwargs : passed to ax.loglog
    """
    if ax is None:
        _, ax = plt.subplots()
    ax.loglog(q, I, label=label, **kwargs)
    ax.set_xlabel("q [nm⁻¹]")
    ax.set_ylabel("Intensity [arb.]")
    if label:
        ax.legend()
    return ax


def plot_energy_scan(
    q: np.ndarray,
    energies: np.ndarray,
    I_2d: np.ndarray,
    log_scale: bool = True,
    ax: Optional[plt.Axes] = None,
    **kwargs,
) -> plt.Axes:
    """
    2D colour map of I(q, energy).

    Parameters
    ----------
    q : q values [nm⁻¹]
    energies : photon energies [eV]
    I_2d : intensity array of shape (len(q), len(energies))
    log_scale : use logarithmic colour scale
    ax : existing Axes to draw on (creates a new figure if None)
    **kwargs : passed to ax.pcolormesh
    """
    if ax is None:
        _, ax = plt.subplots()

    norm = LogNorm() if log_scale else None
    mesh = ax.pcolormesh(q, energies, I_2d.T, norm=norm, shading="auto", **kwargs)
    plt.colorbar(mesh, ax=ax, label="Intensity [arb.]")
    ax.set_xlabel("q [nm⁻¹]")
    ax.set_ylabel("Energy [eV]")
    return ax


def plot_iq_stack(
    q: np.ndarray,
    energies: np.ndarray,
    I_2d: np.ndarray,
    step: int = 1,
    ax: Optional[plt.Axes] = None,
    cmap: str = "viridis",
    **kwargs,
) -> plt.Axes:
    """
    Waterfall log-log plot: one I(q) curve per energy, coloured by energy.

    Parameters
    ----------
    q : q values [nm⁻¹]
    energies : photon energies [eV]
    I_2d : intensity array of shape (len(q), len(energies))
    step : plot every nth energy slice
    ax : existing Axes to draw on
    cmap : matplotlib colourmap name
    """
    if ax is None:
        _, ax = plt.subplots()

    colours = plt.get_cmap(cmap)(np.linspace(0, 1, len(energies[::step])))
    for colour, i in zip(colours, range(0, len(energies), step)):
        ax.loglog(q, I_2d[:, i], color=colour, **kwargs)

    sm = plt.cm.ScalarMappable(
        cmap=cmap,
        norm=plt.Normalize(vmin=energies[0], vmax=energies[-1]),
    )
    plt.colorbar(sm, ax=ax, label="Energy [eV]")
    ax.set_xlabel("q [nm⁻¹]")
    ax.set_ylabel("Intensity [arb.]")
    return ax
