"""Dumpable Cu2O construction preset for Cu L-edge workflows."""

from __future__ import annotations

from typing import Any

_CU2O_SCRATCH_PEAKS_EV: tuple[float, ...] = (
    933.08,
    934.56,
    935.44,
    936.12,
    938.05,
    938.34,
    942.68,
    948.00,
    953.24,
    954.69,
    955.96,
)

CU2O: dict[str, Any] = {
    "element": "Cu",
    "core": "L",
    "identity": {
        "material": "cu2o",
        "chemical": "Cu2O",
        "label": "Cu2O",
    },
    "anchors": {
        "far_pre": (900.0, 920.0),
        "far_post": (970.0, 1015.0),
    },
    "constraints": {},
    "fit": {
        "exclude_windows": (),
        "min_peak_energy_ev": 932.5,
        "resonance_window": (932.5, 968.0),
        "scratch_peak_locations_ev": _CU2O_SCRATCH_PEAKS_EV,
        "scratch_width_guess_ev": 0.85,
        "plot_resonance_xlim": (930.0, 970.0),
        "plot_full_xlim": (900.0, 1020.0),
    },
}
