"""
Size distribution functions and polydispersity-averaged intensity.

Named distributions
-------------------
"lognormal"      Log-normal (default). Parameterised so mean = R0 and std/mean = sigma_r.
"schulz"         Schulz–Zimm / Gamma distribution. Same mean/std parameterisation.
"gaussian"       Gaussian truncated at R = 0 to keep radii positive.

You may also pass any *frozen* scipy.stats distribution directly instead of a
string name. The distribution must support .pdf() and .ppf() (all scipy
rv_continuous frozen instances do).
"""

from __future__ import annotations

from typing import Any, Callable, Union

import numpy as np
from numpy.typing import NDArray
from scipy import stats


# Type alias for a frozen scipy distribution or a string name
DistributionLike = Union[str, Any]


def _build_distribution(distribution: DistributionLike, R0: float, sigma_r: float) -> Any:
    """
    Return a frozen scipy distribution centred on R0 with relative width sigma_r.

    Parameters
    ----------
    distribution : "lognormal", "schulz"/"gamma", "gaussian", or a frozen scipy dist
    R0 : mean value [nm]
    sigma_r : relative width σ/R0
    """
    if not isinstance(distribution, str):
        return distribution  # assume already a frozen scipy distribution

    sigma = sigma_r * R0

    if distribution == "lognormal":
        sigma_ln = float(np.sqrt(np.log(1.0 + sigma_r**2)))
        mu_ln = float(np.log(R0)) - 0.5 * sigma_ln**2
        return stats.lognorm(s=sigma_ln, scale=np.exp(mu_ln))

    if distribution in ("schulz", "gamma"):
        k = 1.0 / sigma_r**2
        return stats.gamma(a=k, scale=R0 / k)

    if distribution == "gaussian":
        a = -R0 / sigma
        return stats.truncnorm(a=a, b=np.inf, loc=R0, scale=sigma)

    raise ValueError(
        f"Unknown distribution {distribution!r}. "
        "Choose 'lognormal', 'schulz', 'gaussian', or pass a frozen scipy distribution."
    )


def polydisperse_intensity(
    q: NDArray[np.float64],
    R0: float,
    sigma_r: float,
    form_factor_fn: Callable[[NDArray[np.float64], float], NDArray[Any]],
    distribution: DistributionLike = "lognormal",
    n_points: int = 150,
) -> NDArray[np.float64]:
    """
    1-D polydispersity-averaged intensity via trapezoidal quadrature.

    I(q) = ∫ P(x) |F(q, x)|² dx  /  ∫ P(x) dx

    When sigma_r == 0.0 the integral is skipped and |F(q, R0)|² is returned directly.

    Parameters
    ----------
    q : q values [nm⁻¹]
    R0 : mean parameter value [nm]
    sigma_r : relative polydispersity σ/R0 (0.0 = monodisperse)
    form_factor_fn : callable(q, x) → complex amplitude array
    distribution : size distribution (see module docstring)
    n_points : number of quadrature points

    Returns
    -------
    I(q) array of shape (len(q),).
    """
    if sigma_r == 0.0:
        return np.asarray(np.abs(form_factor_fn(q, R0)) ** 2, dtype=np.float64)

    dist = _build_distribution(distribution, R0, sigma_r)
    x_min = float(dist.ppf(0.001))
    x_max = float(dist.ppf(0.999))
    x_grid = np.linspace(x_min, x_max, n_points, dtype=np.float64)

    P = np.asarray(dist.pdf(x_grid), dtype=np.float64)

    intensities = np.stack(
        [np.abs(form_factor_fn(q, float(x))) ** 2 for x in x_grid]
    ).astype(np.float64)

    norm = float(np.trapezoid(P, x_grid))
    I = np.asarray(np.trapezoid(P[:, np.newaxis] * intensities, x_grid, axis=0), dtype=np.float64)
    return I / norm


def polydisperse_intensity_2d(
    q: NDArray[np.float64],
    R0_1: float,
    sigma_r_1: float,
    R0_2: float,
    sigma_r_2: float,
    form_factor_fn: Callable[[NDArray[np.float64], float, float], NDArray[Any]],
    distribution: DistributionLike = "lognormal",
    n_points: int = 50,
) -> NDArray[np.float64]:
    """
    2-D polydispersity-averaged intensity over two independent parameters.

    I(q) = ∫∫ P₁(x) P₂(y) |F(q, x, y)|² dx dy

    Since P₁ and P₂ are each normalised to 1, no separate normalisation is needed.
    Cost scales as n_points² — keep n_points modest (30–75) for energy scans.

    Parameters
    ----------
    q : q values [nm⁻¹]
    R0_1, sigma_r_1 : mean and relative width of the first parameter (core radius)
    R0_2, sigma_r_2 : mean and relative width of the second parameter (shell thickness)
    form_factor_fn : callable(q, x, y) → complex amplitude array
    distribution : distribution type applied to both parameters (see module docstring)
    n_points : quadrature points per axis (total evaluations = n_points²)

    Returns
    -------
    I(q) array of shape (len(q),).
    """
    dist_1 = _build_distribution(distribution, R0_1, sigma_r_1)
    dist_2 = _build_distribution(distribution, R0_2, sigma_r_2)

    grid_1 = np.linspace(float(dist_1.ppf(0.001)), float(dist_1.ppf(0.999)), n_points, dtype=np.float64)
    grid_2 = np.linspace(float(dist_2.ppf(0.001)), float(dist_2.ppf(0.999)), n_points, dtype=np.float64)

    P1 = np.asarray(dist_1.pdf(grid_1), dtype=np.float64)
    P2 = np.asarray(dist_2.pdf(grid_2), dtype=np.float64)

    # Build (n_points, n_points, len(q)) intensity tensor
    intensities = np.stack([
        np.stack([
            np.abs(form_factor_fn(q, float(x), float(y))) ** 2
            for y in grid_2
        ])
        for x in grid_1
    ]).astype(np.float64)

    # Outer weight matrix (n_points, n_points), broadcast to match intensities
    W = (P1[:, np.newaxis] * P2[np.newaxis, :])[:, :, np.newaxis]

    # Integrate over axis 1 (y / shell thickness), then axis 0 (x / core radius)
    I = np.asarray(
        np.trapezoid(
            np.trapezoid(W * intensities, grid_2, axis=1),
            grid_1,
            axis=0,
        ),
        dtype=np.float64,
    )
    return I
