"""Shared optical-constant loaders and paths for scattering-mode demos."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from utils.helpers.io import resolve_special_path
from utils.plotting.mpl import set_plotting_defaults

SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = SCRIPT_DIR / "outputs"

CU_L_RESONANCE_EV = (920.0, 980.0)
ALQ3_C_K_WINDOW_EV = (280.0, 320.0)
MANUSCRIPT_FIGWIDTH_IN = 5.5
MANUSCRIPT_DPI = 300


@dataclass(frozen=True)
class CoreShellDensities:
    """Multiplicative density scales for core and shell optical constants.

    Building-block tables are treated as reference optical constants. Scaling
    ``core`` or ``shell`` multiplies both ``delta`` and ``beta`` for that region
    (linear density contrast approximation).
    """

    core: float = 1.0
    shell: float = 1.0


@dataclass(frozen=True)
class XRRDensities:
    """Mass densities (g/cm^3) for each Alq3 / oxide / Si stack component."""

    surface: float = 1.5
    bulk: float = 1.5
    interface: float = 1.2
    oxide: float = 2.2
    substrate: float = 2.33


@dataclass(frozen=True)
class CoreShellGeometry:
    """Manuscript geometry for a monodisperse Cu@Cu2O sphere.

    Parameters
    ----------
    r_core_nm :
        Core radius in nm.
    shell_nm :
        Conformal shell thickness in nm.
    """

    r_core_nm: float = 10.0
    shell_nm: float = 5.0

    @property
    def r_outer_nm(self) -> float:
        """Outer particle radius in nm."""
        return self.r_core_nm + self.shell_nm


@dataclass(frozen=True)
class GratingGeometry:
    """Manuscript geometry for a conformal core-shell trapezoid grating.

    Parameters
    ----------
    pitch_nm :
        Line pitch in nm.
    bot_cd_nm :
        Outer (shell envelope) bottom critical dimension in nm.
    height_nm :
        Outer line height in nm.
    shell_nm :
        Conformal shell thickness in nm.
    swa_deg :
        Sidewall angle in degrees from the substrate.
    """

    pitch_nm: float = 50.0
    bot_cd_nm: float = 30.0
    height_nm: float = 25.0
    shell_nm: float = 5.0
    swa_deg: float = 80.0

    @property
    def bot_cd_inner_nm(self) -> float:
        """Inner (core) bottom CD after left/right shell inset."""
        return self.bot_cd_nm - 2.0 * self.shell_nm

    @property
    def height_inner_nm(self) -> float:
        """Inner (core) height after top shell inset."""
        return self.height_nm - self.shell_nm


@dataclass(frozen=True)
class XRRGeometry:
    """Manuscript thicknesses (angstrom) for the Alq3 / SiO2 / Si stack."""

    surface_angstrom: float = 20.0
    bulk_angstrom: float = 160.0
    interface_angstrom: float = 20.0
    oxide_angstrom: float = 10.0
    alq3_rough_angstrom: float = 5.0
    oxide_rough_angstrom: float = 5.0
    substrate_rough_angstrom: float = 1.2

    @property
    def total_alq3_angstrom(self) -> float:
        """Total organic film thickness in angstrom."""
        return self.surface_angstrom + self.bulk_angstrom + self.interface_angstrom


DEFAULT_CORE_SHELL_DENSITIES = CoreShellDensities()
DEFAULT_XRR_DENSITIES = XRRDensities()
DEFAULT_CORE_SHELL_GEOMETRY = CoreShellGeometry()
DEFAULT_GRATING_GEOMETRY = GratingGeometry()
DEFAULT_XRR_GEOMETRY = XRRGeometry()


def ensure_output_dir() -> Path:
    """Create and return ``scripts/demo_scattering/outputs``."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUTPUT_DIR


def scale_optical_constants(df: pd.DataFrame, scale: float) -> pd.DataFrame:
    """Return a copy of ``df`` with ``delta`` and ``beta`` multiplied by ``scale``.

    Parameters
    ----------
    df :
        Optical-constant table with ``delta`` and ``beta`` columns.
    scale :
        Density scale relative to the tabulated reference. Must be positive.

    Returns
    -------
    pandas.DataFrame
        Scaled copy; ``energy`` is unchanged.
    """
    if scale <= 0.0:
        raise ValueError(f"density scale must be positive, got {scale}")
    out = df.copy()
    out["delta"] = out["delta"].to_numpy(dtype=float) * float(scale)
    out["beta"] = out["beta"].to_numpy(dtype=float) * float(scale)
    return out


def load_bb_optical_constants(material: str) -> pd.DataFrame:
    """Load building-block polished ``energy, delta, beta`` for ``cu`` or ``cu2o``.

    Prefers ``@models/optical/<material>/bb/polished_model.csv``. Raises if the
    table is empty, missing required columns, or lacks finite values.

    Parameters
    ----------
    material :
        Material slug (``\"cu\"`` or ``\"cu2o\"``).

    Returns
    -------
    pandas.DataFrame
        Columns ``energy``, ``delta``, ``beta`` sorted by energy.
    """
    path = resolve_special_path(f"@models/optical/{material}/bb/polished_model.csv")
    if not path.is_file():
        raise FileNotFoundError(f"Missing polished BB OC: {path}")
    df = pd.read_csv(path)
    required = {"energy", "delta", "beta"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} missing columns {sorted(missing)}")
    out = (
        df.loc[:, ["energy", "delta", "beta"]]
        .dropna()
        .sort_values("energy")
        .reset_index(drop=True)
    )
    if out.empty:
        raise ValueError(f"{path} has no usable rows")
    if not np.isfinite(out.to_numpy(dtype=float)).all():
        raise ValueError(f"{path} contains non-finite optical constants")
    return out


def assert_resonance_coverage(
    df: pd.DataFrame,
    window_ev: tuple[float, float],
    *,
    label: str,
) -> None:
    """Assert ``df['energy']`` covers ``window_ev`` inclusive.

    Parameters
    ----------
    df :
        Optical-constant table with an ``energy`` column in eV.
    window_ev :
        ``(e_min, e_max)`` resonance window that must lie inside the table.
    label :
        Name used in assertion messages.
    """
    e_min = float(df["energy"].min())
    e_max = float(df["energy"].max())
    lo, hi = window_ev
    if e_min > lo or e_max < hi:
        raise AssertionError(
            f"{label} energy grid [{e_min:.3f}, {e_max:.3f}] eV does not "
            f"cover resonance window [{lo:.3f}, {hi:.3f}] eV"
        )


def load_alq3_isotropic_oc() -> pd.DataFrame:
    """Load Alq3 clustered OC and assert the tabulated tensor is isotropic.

    Returns
    -------
    pandas.DataFrame
        Columns ``energy``, ``n_xx``, ``n_ixx``, ``n_zz``, ``n_izz`` plus
        convenience ``delta`` / ``beta`` copies of the ordinary components.
    """
    path = resolve_special_path("@models/optical/alq3/exp/Alq3_model_oc.csv")
    if not path.is_file():
        raise FileNotFoundError(f"Missing Alq3 OC: {path}")
    df = pd.read_csv(path)
    required = {"energy", "n_xx", "n_ixx", "n_zz", "n_izz"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} missing columns {sorted(missing)}")
    out = (
        df.loc[:, list(required)].dropna().sort_values("energy").reset_index(drop=True)
    )
    if out.empty:
        raise ValueError(f"{path} has no usable rows")
    if not np.isfinite(out.to_numpy(dtype=float)).all():
        raise ValueError(f"{path} contains non-finite optical constants")
    max_d = float(np.max(np.abs(out["n_xx"] - out["n_zz"])))
    max_b = float(np.max(np.abs(out["n_ixx"] - out["n_izz"])))
    if max_d > 1e-12 or max_b > 1e-12:
        raise AssertionError(
            f"Alq3 OC is anisotropic (max |n_xx-n_zz|={max_d}, "
            f"|n_ixx-n_izz|={max_b}); demo expects isotropic tables"
        )
    out = out.copy()
    out["delta"] = out["n_xx"]
    out["beta"] = out["n_ixx"]
    return out


def alq3_oc_path() -> Path:
    """Return the absolute path to the Alq3 isotropic OC CSV."""
    return resolve_special_path("@models/optical/alq3/exp/Alq3_model_oc.csv")


def configure_plotting() -> None:
    """Apply the project matplotlib theme SSOT."""
    set_plotting_defaults()


def summarize_oc(df: pd.DataFrame, label: str) -> str:
    """Format a one-line optical-constant summary for console gates."""
    e = df["energy"].to_numpy(dtype=float)
    beta_col = "beta" if "beta" in df.columns else "n_ixx"
    beta = df[beta_col].to_numpy(dtype=float)
    return (
        f"{label}: n={len(df)}  E=[{e.min():.2f}, {e.max():.2f}] eV  "
        f"beta=[{beta.min():.3e}, {beta.max():.3e}]"
    )
