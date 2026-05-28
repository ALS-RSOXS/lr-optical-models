"""
Helper functions for matplotlib plotting defaults.

This module sets default rcParams for fontsize and grid styling
to ensure consistent appearance across all plots.
"""

import matplotlib.pyplot as plt
import scienceplots  # noqa: F401


def set_plotting_defaults():
    """
    Set matplotlib rcParams for fontsize and grid defaults.

    This function configures:
    - Font sizes for labels, ticks, legend, and titles
    - Grid appearance (alpha, linestyle, linewidth)
    - General figure aesthetics

    Examples
    --------
    >>> from src.utils.helpers.plotting_helper import set_plotting_defaults
    >>> set_plotting_defaults()
    >>> plt.plot([1, 2, 3], [1, 4, 9])
    >>> plt.show()
    """
    plt.style.use(["science", "no-latex"])
    plt.rcParams.update(
        {
            "text.usetex": False,
            "font.size": 10,
            "font.family": "sans-serif",  # non serif font for all text
            "mathtext.fontset": "dejavusans",
            "axes.labelsize": 10,
            "axes.titlesize": 11,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8,
            "figure.titlesize": 12,
            "grid.alpha": 0.3,
            "grid.linestyle": "-",
            "grid.linewidth": 0.5,
            "axes.grid": True,
            "axes.grid.axis": "both",
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.minor.visible": True,
            "ytick.minor.visible": True,
        }
    )


def reset_plotting_defaults():
    """
    Reset matplotlib rcParams to default values.

    Examples
    --------
    >>> from src.utils.helpers.plotting_helper import reset_plotting_defaults
    >>> reset_plotting_defaults()
    """
    plt.rcParams.update(plt.rcParamsDefault())  # type: ignore
