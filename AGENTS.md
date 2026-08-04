## Learned User Preferences

- Use single-column figure width 3.35 in and dpi=300 for manuscript figures (half of a two-column layout).
- Treat `set_plotting_defaults()` from `utils.plotting.mpl` as the plotting theme SSOT; avoid custom palettes or one-off styling.
- Use Jupyter notebook edit tools (`EditNotebook`) for notebook cell changes rather than raw JSON edits when possible.
- Mirror the `refl-analysis` project layout and Hugging Face sync conventions (`@data`, `@models`, Makefile targets).
- In building-block beta/delta figures, plot bare-atom background as a black trace and offset individual peaks as bkg + peak.
- When refitting building-block peaks, hold non-target peaks fixed; allow overriding initial peak parameters and inspect the initial beta before running the fit.
- Prefer a human-readable `Parameter`/`PeakSet`/`OpticalModel` API (ordering, labels, constraints) inspired by refnx; treat scattering as plugins over the (E, q, polarization) manifold.
- Per-material building-block construction knobs live in `ConstructionPolicy` (`for_cu()` / `for_cu2o()` / `for_material`); avoid loose notebook `MATERIAL_FIT` dicts once the construct API lands.
- When refining NEXAFS peaks, prefer energy-dependent width constraints (tighter on the first/pre-edge peak) and step-flattened residual discovery (`beta − step`) with iterative peak addition until residual structure is recovered.

## Learned Workspace Facts

- Repository focus: long-range optical constants and resonant scattering models; primary notebooks under `notebooks/optical_models/` (including `optical-model-mvp.ipynb`, `building-block-construction.ipynb`) and manuscript pipelines under `notebooks/manuscript/`.
- Model artifacts live at `@models/optical/<material>/<method>/<product>.csv`, loaded via `read_oc(material, method, product)`.
- Supported methods: `dft`, `exp`, `lr`, `bb`; experimental products include `oc`, `beta`, `bkg`; building blocks use `bb`/`buildingblock`.
- kkcalc2 (git dependency) performs Kramers-Kronig delta from beta in building-block workflows; interpolate KK output onto the model energy grid instead of passing `target_energies` to `kk_transform`; use `eval_betas` for background beta on the KK energy grid.
- Analytic optical model in `src/optical_model/`: `Parameter`, `Peak`/`PeakSet`, `StepEdge`/`Continuum`/`IonizationStep`, `OpticalModel` (`beta`, `delta_kk`, `freeze`), `RefineConstraints`/`EnergyDependentWidthLaw`, residual helpers (`step_flattened_residual`, `propose_peaks_from_residual`); legacy `build_material_model`/`StepEdgeParams` and `utils.building_block_pipeline` remain.
- QANT/Igor baseline exports live under `@models/optical/<material>/bb/`; load original peaks + step edge via `load_qant_export` / `optical_model_from_qant`, applying archived `peak_scale` as `OpticalModel.density_scale` (optionally refit that global scale onto bare-atom-normalized beta).
- Affine-normalize experimental beta to bare-atom reference off-resonance (`scale * beta_exp + shift`) before kkcalc2 and building-block assembly.
- Step continuum far pre/post tracking uses `ContinuumAnchorRegions` (required `far_pre`/`far_post`; Cu L-edge via `defaults_cu_l_edge()` 900–920 and 970–1015 eV): strong `weight_bare_atom` vs bare-atom beta, primary data residual on `fit_mask`, optional sparse `data_windows`; override with `ConstructionPolicy.for_cu().with_anchors(...)`.
- Build models with `construct_building_block(policy, strategy="scratch"|"qant_seeds"|"refine")`; `refine_to_nexafs(..., policy=...)` wires anchors/excludes when a policy is passed.
- Peak-count selection: `select_peak_complexity(policy, criterion="aic"|"bic")` merges grow / forward / RSS-backward / overlap-elimination paths, pools best RSS per `n`, returns `best_aic` / `best_bic` / `overlap_ladder` (`notebooks/optical_models/peak-complexity-selection.ipynb`). Pairwise overlap \(O_i=\sum_{j\neq i}\int\beta_i\beta_j\) drives the overlap drop order.
- Pre- vs post-edge bare-atom slopes differ; fit L3/L2 post-edge `decay` in `StepEdge.fit_to_background` / `joint_polish` so the effective post-edge slope can track bare atom independently of the pre-edge continuum slope. Cu L-edge policy caps continuum `slope` and step `decay` at `<= 0` and erf widths at `max_step_width_ev=2` so inter-edge connection regions cannot rise and steps cannot absorb resonances via oversized broadening.
- Cu inspect-only artifact exclude is a narrow near-edge band ending before the white line (default 920–931 eV), not into resonances and not covering the far-pre continuum anchors.
- `write_exp_csv` preserves experimental CSV preamble and legacy `enegy` column spelling on overwrite.
- Building-block peaks use width rules (`sigma`, `FWHM`, `1/e half (Igor)`) and height norms (`peak`, `area`); constrained refine applies soft/hard and energy-dependent width laws via `RefineConstraints`/`EnergyDependentWidthLaw`, validated by resonance-window RMSE.
- Photon energy to wavelength uses CODATA via `scipy.constants` (`optical_model.constants.HC_EV_NM` / `ev_to_wavelength_nm`), not hand-rolled hc factors.
- SAXS energy-scan fitting (`notebooks/saxs_fitting/`) recovers structure and optical constants without polydispersity; stage-1 refines density and step-edge/bkg off-resonance, then opens remaining parameters.
- Hugging Face artifacts sync via `scripts/hf_sync.py` and `make hf-*`; namespace `carbon-lab` in `configs/hf-artifacts.toml`.
- Package manager is uv; Python 3.12+; lint and format with ruff via Makefile.
