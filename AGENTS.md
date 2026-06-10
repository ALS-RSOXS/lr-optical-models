## Learned User Preferences

- Use single-column figure width 3.35 in and dpi=300 for manuscript figures (half of a two-column layout).
- Treat `set_plotting_defaults()` from `utils.plotting.mpl` as the plotting theme SSOT; avoid custom palettes or one-off styling.
- Use Jupyter notebook edit tools (`EditNotebook`) for notebook cell changes rather than raw JSON edits when possible.
- Mirror the `refl-analysis` project layout and Hugging Face sync conventions (`@data`, `@models`, Makefile targets).
- In building-block beta/delta figures, plot bare-atom background as a black trace and offset individual peaks as bkg + peak.

## Learned Workspace Facts

- Repository focus: long-range optical constants and resonant scattering models; primary notebooks under `notebooks/optical_models/` and manuscript pipelines under `notebooks/manuscript/`.
- Model artifacts live at `@models/optical/<material>/<method>/<product>.csv`, loaded via `read_oc(material, method, product)`.
- Supported methods: `dft`, `exp`, `lr`, `bb`; experimental products include `oc`, `beta`, `bkg`; building blocks use `bb`/`buildingblock`.
- kkcalc2 (git dependency) performs Kramers-Kronig delta from beta in building-block workflows; interpolate KK output onto the model energy grid instead of passing `target_energies` to `kk_transform`; use `eval_betas` for background beta on the KK energy grid.
- Building-block pipeline lives in `utils.building_block_pipeline` (`run_building_block_pipeline`, `save_building_block_pipeline`); manuscript notebook at `notebooks/manuscript/building-block-pipeline.ipynb`.
- Affine-normalize experimental beta to bare-atom reference off-resonance (`scale * beta_exp + shift`) before kkcalc2 and building-block assembly.
- `write_exp_csv` preserves experimental CSV preamble and legacy `enegy` column spelling on overwrite.
- Building-block peaks use width rules (`sigma`, `FWHM`, `1/e half (Igor)`) and height norms (`peak`, `area`), chosen by resonance-window RMSE.
- Hugging Face artifacts sync via `scripts/hf_sync.py` and `make hf-*`; namespace `carbon-lab` in `configs/hf-artifacts.toml`.
- Package manager is uv; Python 3.12+; lint and format with ruff via Makefile.
