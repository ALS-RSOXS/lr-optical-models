"""High-level building-block construction from a typed material policy."""

from __future__ import annotations

from typing import Literal

import numpy as np

from .edge import StepEdge
from .optics import OpticalModel
from .peak_set import Peak, PeakSet, filter_peaks_by_energy
from .policy import ConstructionPolicy
from .qant import optical_model_from_qant
from .refine import (
    NormalizedNexafs,
    grow_peaks_from_residual,
    joint_polish,
    label_peaks_by_edge,
    load_normalized_nexafs,
    refine_to_nexafs,
    refit_peak_widths_heights,
    step_flattened_residual,
)

ConstructionStrategy = Literal["scratch", "qant_seeds", "refine"]


def _fit_step_from_policy(
    data: NormalizedNexafs,
    policy: ConstructionPolicy,
    *,
    density: float = 1.0,
) -> StepEdge:
    template = StepEdge.for_element(data.chemical, edge="L")
    scale0 = float(np.median(data.beta_bkg)) / float(template.continuum.bkg.value)
    template = StepEdge.from_ionization_json(
        template.to_ionization_dict(), scale=scale0
    )
    return template.fit_to_background(
        data.energy_bkg,
        data.beta_bkg,
        vary_edge_energies=False,
        bare_atom=data.bare_atom_on(data.energy_bkg, density=density),
        anchors=policy.anchors,
        fit_mask=policy.energy_fit_mask(data.energy_bkg),
        max_step_width_ev=policy.constraints.max_step_width_ev,
        max_continuum_slope=policy.constraints.max_continuum_slope,
        max_step_decay=policy.constraints.max_step_decay,
    )


def _construct_scratch(
    data: NormalizedNexafs,
    policy: ConstructionPolicy,
    *,
    density: float = 1.0,
) -> OpticalModel:
    constraints = policy.constraints
    step = _fit_step_from_policy(data, policy, density=density)
    residual = step_flattened_residual(data.energy, data.beta, step)
    floor = (
        float("-inf")
        if policy.min_peak_energy_ev is None
        else float(policy.min_peak_energy_ev)
    )
    locs = [loc for loc in policy.scratch_peak_locations_ev if loc >= floor]
    seed = PeakSet(
        [
            Peak.from_values(
                loc,
                policy.scratch_width_guess_ev,
                float(max(np.interp(loc, data.energy, residual), 1e-8)),
                label=f"{data.material}_p{i}",
            )
            for i, loc in enumerate(locs)
        ]
    )
    cleaned = refit_peak_widths_heights(
        data.energy,
        data.beta,
        step.beta(data.energy),
        seed,
        mode=constraints.local_refit,
    )
    step_p, peaks_p, _ = joint_polish(
        data.energy,
        data.beta,
        step,
        cleaned,
        constraints=constraints,
        fit_mask=policy.energy_fit_mask(data.energy),
        bare_atom=data.bare_atom,
        anchors=policy.anchors,
    )
    peaks_p = label_peaks_by_edge(peaks_p, step_p)
    return OpticalModel(
        chemical=data.chemical,
        step_edge=step_p,
        peaks=peaks_p,
        material=data.material,
    )


def _construct_qant_seeds(
    data: NormalizedNexafs,
    policy: ConstructionPolicy,
    *,
    density: float = 1.0,
) -> OpticalModel:
    constraints = policy.constraints
    step = _fit_step_from_policy(data, policy, density=density)
    qant_model = optical_model_from_qant(
        data.material,
        data.chemical,
        energy=data.energy,
        beta=data.beta,
        energy_window=policy.resonance_window,
        refit_density_scale=True,
    )
    seed = filter_peaks_by_energy(
        PeakSet(
            [
                Peak.from_values(
                    float(peak.energy.value),
                    min(float(peak.width.value), 3.0),
                    float(peak.amplitude.value),
                    label=f"qant_seed_{i}",
                )
                for i, peak in enumerate(qant_model.peaks)
            ]
        ),
        policy.min_peak_energy_ev,
    )
    grown = grow_peaks_from_residual(
        data.energy,
        data.beta,
        step,
        strategy="post_polish_loop",
        seed_peaks=seed,
        constraints=constraints,
        energy_window=policy.resonance_window,
        max_peaks=20,
        max_iters=6,
        min_peak_energy_ev=policy.min_peak_energy_ev,
        exclude_windows=policy.exclude_windows,
        bare_atom=data.bare_atom,
        anchors=policy.anchors,
    )
    peaks = filter_peaks_by_energy(grown.peaks, policy.min_peak_energy_ev)
    return OpticalModel(
        chemical=data.chemical,
        step_edge=grown.step_edge,
        peaks=peaks,
        material=data.material,
    )


def construct_building_block(
    policy: ConstructionPolicy,
    *,
    strategy: ConstructionStrategy = "scratch",
    data: NormalizedNexafs | None = None,
    density: float = 1.0,
) -> OpticalModel:
    """Build an ``OpticalModel`` for ``policy`` using the chosen strategy.

    Parameters
    ----------
    policy : ConstructionPolicy
        Typed material construction knobs (anchors, excludes, seeds, ...).
    strategy : {\"scratch\", \"qant_seeds\", \"refine\"}, optional
        ``scratch`` seeds from ``policy.scratch_peak_locations_ev`` and polishes.
        ``qant_seeds`` grows from the archived QANT peak table.
        ``refine`` delegates to :func:`refine_to_nexafs` with ``policy``.
    data : NormalizedNexafs or None, optional
        Preloaded normalized grids; loaded from artifacts when omitted.
    density : float, optional
        Bare-atom / KK density (g/cm^3).

    Returns
    -------
    OpticalModel
        Constructed resonant building-block model.
    """
    if strategy == "refine":
        return refine_to_nexafs(
            policy.material, policy.chemical, density=density, policy=policy
        ).optics
    nexafs = data or load_normalized_nexafs(
        policy.material, policy.chemical, density=density
    )
    if strategy == "scratch":
        return _construct_scratch(nexafs, policy, density=density)
    if strategy == "qant_seeds":
        return _construct_qant_seeds(nexafs, policy, density=density)
    raise ValueError(f"Unknown construction strategy: {strategy!r}")
