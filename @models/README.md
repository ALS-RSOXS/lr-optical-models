# Models Folder Contract

Local mirror of Hugging Face **model** repositories.

## Layout

- `@models/<model-type>/<material>/` — for example `@models/optical/cu`
- Hub: `als-rixs/<model-type>-<material>` (see `configs/hf-artifacts.toml`)

Optical constants use method subfolders under each material; see `@models/optical/README.md`.

## Sync

`scripts/hf_sync.py` and `make hf-*` targets. Only scaffolds and READMEs belong in git; artifact bytes live on the Hub.
