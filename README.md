# LR Optical Models

Repository for long-range optical constants modeling, NEXAFS/OOC analysis, and manuscript figure workflows.

## Structure

This repository follows the same code-first layout as `refl-analysis`, with Hugging Face-backed artifact storage:

- **`@data/`** - Local mirror root for Hugging Face datasets
- **`@models/`** - Local mirror root for Hugging Face model repos
- **`notebooks/`** - Jupyter notebooks (`manuscript/`, `optical_models/`)
- **`src/utils/`** - Reusable Python utilities (paths, HF resolution, `read_oc`)
- **`scripts/`** - Bootstrap and Hugging Face sync tooling
- **`configs/`** - HF artifact mapping (`hf-artifacts.toml`)
- **`reports/`** - Generated figures and tables
- **`references/`** - External reference materials
- **`docs/`** - Project documentation

## Hugging Face Artifact Mapping

### Data

- Local: `@data/<experiment-type>/<material>`
- Hub: `als-rixs/<experiment-type>-<material>`

### Models

- Local: `@models/<model-type>/<material>/<method>/...`
- Hub: `als-rixs/<model-type>-<material>`

Examples (in `configs/hf-artifacts.toml`):

- `@models/optical/cu` -> `als-rixs/optical-cu`
- `@models/optical/cu2o` -> `als-rixs/optical-cu2o`

Per-material tree: `exp/` (experimental), `bb/` (building blocks), `dft/`, `lr/`. See `@models/optical/README.md`.

### Sync tooling

- Script: `scripts/hf_sync.py`
- Make targets: `make hf-plan`, `make hf-validate`, `make hf-pull-all`, `make hf-push-all`
- Targeted: `make hf-pull-target TARGET=@models/optical/cu`
- Dry run: `make hf-pull-all DRY_RUN=--dry-run`

## Getting Started

### Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) package manager
- Hugging Face CLI (`hf`) for artifact sync

### Installation

```bash
uv sync
source .venv/bin/activate
```

### Bootstrap (optional)

After cloning and authenticating with Hugging Face (`hf auth login`):

```bash
make bootstrap
```

Dry run:

```bash
make bootstrap-dry-run
```

### Utilities in notebooks

```python
from utils import read_oc, model_dir_for, notebooks_manuscript

exp_oc = read_oc("cu", "exp")
bb = read_oc("cu", "bb")
optical_dir = model_dir_for("optical", "cu")
```

## Development

- **ruff** for lint and format: `make lint`, `make format`
- **uv** for dependencies: `uv add <package>`, `uv sync`
