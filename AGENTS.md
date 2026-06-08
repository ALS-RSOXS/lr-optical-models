## Learned User Preferences

- Use single-column figure width 3.35 in and dpi=300 for manuscript figures (half of a two-column layout).
- Treat `set_plotting_defaults()` from `utils.plotting.mpl` as the plotting theme SSOT; avoid custom palettes or one-off styling.
- Use Jupyter notebook edit tools (`EditNotebook`) for notebook cell changes rather than raw JSON edits when possible.
- Mirror the `refl-analysis` project layout and Hugging Face sync conventions (`@data`, `@models`, Makefile targets).

## Learned Workspace Facts

- Repository focus: long-range optical constants and resonant scattering models; primary notebooks under `notebooks/optical_models/`.
- Model artifacts live at `@models/optical/<material>/<method>/<product>.csv`, loaded via `read_oc(material, method, product)`.
- Supported methods: `dft`, `exp`, `lr`, `bb`; experimental products include `oc`, `beta`, `bkg`; building blocks use `bb`/`buildingblock`.
- kkcalc2 (git dependency) performs Kramers-Kronig delta from beta in building-block workflows; interpolate KK output onto the model energy grid instead of passing `target_energies` to `kk_transform`.
- Hugging Face artifacts sync via `scripts/hf_sync.py` and `make hf-*`; namespace `carbon-lab` in `configs/hf-artifacts.toml`.
- Package manager is uv; Python 3.12+; lint and format with ruff via Makefile.
