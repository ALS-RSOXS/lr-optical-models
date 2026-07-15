# Validation building-block notebook — design

## Problem

`src/optical_model/{step_edge.py,peaks.py,building_block.py}` fit the Cu/Cu2O
building-block optical model directly against raw, un-normalized
`exp/beta.csv`/`exp/bkg.csv` by design (no bare-atom normalization). Separately,
`notebooks/optical_models/building-block.ipynb` explores a bare-atom-normalized
approach (affine `scale`/`shift` fit against `periodictable.xsf.index_of_refraction`,
an `LEdgeBaselineModel` erf-step background, Gaussian+Dawson peaks, delta via
`kkcalc2`), but only for `cu2o`, with `density=1` hardcoded in the bare-atom
reference, and only exploratory/ad hoc cell-by-cell fitting.

`@models/optical/{cu,cu2o}/bb/{peaks.json,ionization_edge.json,polished_model.csv}`
already exist on disk, matching the JSON schema exported from
`building-block.ipynb` this session — but their peak tables are byte-identical
between `cu` and `cu2o`, which is not physically plausible, indicating these
files are stale/placeholder and should be treated as untrusted.

`notebooks/saxs_fitting/energy_scan_fit.ipynb` consumes `peaks.json`/
`ionization_edge.json` via a `read_from_jsons`/`optical_model` pair and was
found to have a large delta-channel offset versus `oc.csv`, because the local
`edge_step` reconstruction of delta (zeroed at 900 eV) has no way to capture
the true bare-atom baseline that a full KK transform provides.

## Goal

A standalone, self-contained validation/fitting notebook that produces a
trustworthy, bare-atom-normalized building-block model for **both** Cu and
Cu2O, replacing the untrusted JSON/CSV artifacts currently on disk, without
touching `src/optical_model/`.

## Non-goals

- Fixing `energy_scan_fit.ipynb`'s delta-offset issue (flagged as a follow-up;
  out of scope here since it requires that notebook to consume
  `polished_model.csv` directly instead of reconstructing delta locally).
- Changing `src/optical_model/{step_edge.py,peaks.py,building_block.py}` (the
  raw, un-normalized pipeline stays as-is; this is a fully separate,
  self-contained approach reimplemented inline in the notebook, per user
  choice).
- Re-searching the peak width/amplitude convention (hardcode the
  already-established best choice).

## Pipeline (one parameterized function, called once per material)

File: `notebooks/optical_models/validation-building-block.ipynb`

1. **Load Igor data** — `exp/beta.csv`, `exp/bkg.csv`, `exp/oc.csv` (energy,
   delta, beta, plus the real tabulated density from the `oc.csv` metadata
   preamble — `8.9` for Cu, `6` for Cu2O), and `bb/buildingblock.csv` (Igor's
   multi-peak table: location, width, height + errors).
2. **Bare-atom normalize** — affine-fit `scale, shift` so
   `scale*beta_exp + shift ≈ bare_atom_beta(chemical, density=<real density>)`
   off-resonance (same logic as `building-block.ipynb`, but using the real
   density from step 1 instead of a hardcoded `1`).
3. **Raw comparison (pre-fit sanity check)** — plot the Igor-default
   `LEdgeBaselineModel` starting parameters against the normalized `bkg.csv`,
   before any fitting.
4. **Fit step edge to bkg** — `least_squares` fit of `bkg`, `slope`, and both
   erf edges (`edge_energy` free within a bounded window, e.g. ±5 eV) against
   normalized `bkg.csv`. Plot result, print RMSE.
5. **Add peaks, background held fixed** — load Igor's peak table; refit only
   the implausible/degenerate ones (near-zero width, matching `peaks.py`'s
   existing heuristic) against the residual (`beta_exp − background`). Plot
   result, print RMSE.
6. **Joint polish** — one global `least_squares` pass against the full
   normalized `beta_exp`: `bkg`, `slope`, edge `heights`/`widths`, and peak
   `widths`/`heights` all free; edge `edge_energy` and peak `location` held
   fixed. Plot final residual, print RMSE.
7. **Delta via kkcalc2** — KK-transform the final assembled beta (via
   `asp_db_im_extended.kk_transform`, same approach as `building-block.ipynb`)
   to get delta on the correct absolute scale.
8. **Export** — write, for both materials:
   - `@models/optical/<material>/bb/peaks.json` — unchanged schema:
     `{"width_rule", "norm_rule", "peaks": [{"index","location","location_err","width","width_err","height","height_err"}, ...]}`
   - `@models/optical/<material>/bb/ionization_edge.json` — unchanged schema:
     `{"bkg","slope","edges": {"l3": {...}, "l2": {...}}, "rmse_beta"}`
   - `@models/optical/<material>/bb/polished_model.csv` — `energy, beta, delta`
     on that material's own `exp/oc.csv` energy grid (not a hardcoded range),
     so it lines up with `oc.csv` for direct comparison.
9. **Validation per material:**
   - RMSE printed at each stage (starting, step-edge fit, peaks added, joint
     polish) to confirm monotonic improvement.
   - Final overlay plot: model vs. experimental beta *and* delta (from
     `oc.csv`), with a residual sub-panel.
   - Read-back parity check: reload the just-written JSON/CSV and confirm it
     reproduces the in-notebook fitted model exactly (mirrors `repl_cu.py`'s
     existing parity check).
10. Run the pipeline for `("cu", "Cu")` then `("cu2o", "Cu2O")`.

## Cleanup

Remove the `peaks.json`/`ionization_edge.json` export cells added to
`notebooks/optical_models/building-block.ipynb` this session (the cells
titled `# Export the polished L-edge bkg (ionization edge)` and
`# Export the polished building block peaks`) — superseded by this notebook.
`building-block.ipynb` reverts to exploratory/scratch status; this new
notebook is the authoritative fit+export pipeline for both materials.

## Follow-up (not in this spec)

`energy_scan_fit.ipynb`'s `edge_step`/`optical_model` reconstruct delta
locally from `peaks.json`/`ionization_edge.json` rather than reading
`polished_model.csv`, so the delta-offset issue observed there will likely
persist until that notebook is updated to consume `polished_model.csv`
directly.
