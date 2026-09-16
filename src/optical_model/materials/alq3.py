"""Dumpable Alq3 construction preset for carbon K-edge DFT-seed workflows."""

from __future__ import annotations

from typing import Any

ALQ3: dict[str, Any] = {
    "element": "C",
    "core": "K",
    "identity": {
        "material": "alq3",
        "chemical": "C27H18AlN3O3",
        "label": "Alq3",
    },
    "anchors": {
        "far_pre": (250.0, 280.0),
        "far_post": (330.0, 370.0),
        "weight_bare_atom": 5.0,
        "connection": (280.0, 380.0),
    },
    "constraints": {},
    "fit": {
        "continuum_exclude_windows": ((284.0, 288.0),),
        "min_peak_energy_ev": 283.0,
        "resonance_window": (283.0, 325.0),
        "scratch_peak_locations_ev": (),
        "scratch_width_guess_ev": 0.85,
        "plot_resonance_xlim": (280.0, 335.0),
        "plot_full_xlim": (250.0, 380.0),
    },
}
