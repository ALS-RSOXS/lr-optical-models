# Optical model artifacts

Local mirror root: `@models/optical/<material>/`

Each material maps to one Hugging Face model repo (`als-rixs/optical-<material>` in `configs/hf-artifacts.toml`).

## Layout

```
optical/
  cu/
    exp/oc.csv, beta.csv, bkg.csv
    bb/buildingblock.csv
    dft/oc.csv
    lr/oc.csv
  cu2o/
    ...
```

## Loading in Python

```python
from utils import read_oc

read_oc("cu", "exp")
read_oc("cu", "exp", "beta")
read_oc("cu", "bb")
read_oc("cu", "dft")
```

Sync: `make hf-pull-target TARGET=@models/optical/cu`
