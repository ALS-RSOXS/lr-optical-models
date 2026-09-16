"""Stage-1 optics sanity: prove Cu/Cu2O BB and isotropic Alq3 OC load correctly."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from _common import (  # noqa: E402
    ALQ3_C_K_WINDOW_EV,
    CU_L_RESONANCE_EV,
    assert_resonance_coverage,
    configure_plotting,
    ensure_output_dir,
    load_alq3_isotropic_oc,
    load_bb_optical_constants,
    summarize_oc,
)


def main() -> None:
    """Load Cu, Cu2O, and Alq3 OCs; assert coverage; write quicklook PNG."""
    out = ensure_output_dir()
    configure_plotting()

    cu = load_bb_optical_constants("cu")
    cu2o = load_bb_optical_constants("cu2o")
    alq3 = load_alq3_isotropic_oc()

    assert_resonance_coverage(cu, CU_L_RESONANCE_EV, label="Cu BB")
    assert_resonance_coverage(cu2o, CU_L_RESONANCE_EV, label="Cu2O BB")
    assert_resonance_coverage(alq3, ALQ3_C_K_WINDOW_EV, label="Alq3 OC")

    print(summarize_oc(cu, "Cu BB polished"))
    print(summarize_oc(cu2o, "Cu2O BB polished"))
    print(summarize_oc(alq3, "Alq3 isotropic"))

    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.2), constrained_layout=True)

    for df, label in ((cu, "Cu"), (cu2o, "Cu2O")):
        mask = (df["energy"] >= 920.0) & (df["energy"] <= 980.0)
        axes[0].plot(df.loc[mask, "energy"], df.loc[mask, "beta"], label=label)
    axes[0].set_xlabel("Energy (eV)")
    axes[0].set_ylabel(r"$\beta$")
    axes[0].set_title("Cu L-edge building-block $\\beta$")
    axes[0].legend()

    mask_a = (alq3["energy"] >= 280.0) & (alq3["energy"] <= 320.0)
    axes[1].plot(alq3.loc[mask_a, "energy"], alq3.loc[mask_a, "beta"], color="C2")
    axes[1].set_xlabel("Energy (eV)")
    axes[1].set_ylabel(r"$\beta$")
    axes[1].set_title("Alq3 isotropic $\\beta$ (C K)")

    fig_path = out / "01_optics_sanity.png"
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)
    print(f"wrote {fig_path}")

    assert np.isfinite(cu["beta"]).all()
    assert np.isfinite(cu2o["beta"]).all()
    assert np.isfinite(alq3["beta"]).all()
    print("optics sanity PASSED")


if __name__ == "__main__":
    main()
