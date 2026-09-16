"""Dumpable metallic Cu construction preset for Cu L-edge workflows."""

from __future__ import annotations

from typing import Any

_CU_SCRATCH_PEAKS_EV: tuple[float, ...] = (
    933.81,
    934.42,
    935.72,
    938.28,
    939.52,
    941.51,
    941.57,
    954.08,
    954.98,
    957.57,
    958.77,
)

CU: dict[str, Any] = {
    "element": "Cu",
    "core": "L",
    "identity": {
        "material": "cu",
        "chemical": "Cu",
        "label": "Cu metal",
    },
    "anchors": {
        "far_pre": (900.0, 920.0),
        "far_post": (970.0, 1015.0),
    },
    "constraints": {},
    "fit": {
        "exclude_windows": ((920.0, 931.0),),
        "min_peak_energy_ev": 933.0,
        "resonance_window": (933.0, 968.0),
        "scratch_peak_locations_ev": _CU_SCRATCH_PEAKS_EV,
        "scratch_width_guess_ev": 0.85,
        "plot_resonance_xlim": (930.0, 970.0),
        "plot_full_xlim": (900.0, 1020.0),
    },
}
