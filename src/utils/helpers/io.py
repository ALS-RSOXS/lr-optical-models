"""Project paths, Hugging Face artifact resolution, and optical-constants I/O."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Final, Literal

import pandas as pd
from huggingface_hub import hf_hub_download, snapshot_download

project_root = Path(__file__).parent.parent.parent.parent.resolve()
hf_artifacts_config_path = project_root / "configs" / "hf-artifacts.toml"

data_root = project_root / "@data"
data_raw = data_root / "raw"
data_interim = data_root / "interim"
data_processed = data_root / "processed"
data_external = data_root / "external"

notebooks_root = project_root / "notebooks"
notebooks_manuscript = notebooks_root / "manuscript"
notebooks_optical_models = notebooks_root / "optical_models"

models_root = project_root / "@models"
models_fitting_results = models_root / "xrr"
models_checkpoints = models_root / "checkpoints"
models_optical = models_root / "optical"

reports_root = project_root / "reports"
scripts_root = project_root / "scripts"
references_root = project_root / "references"
docs_root = project_root / "docs"
src_root = project_root / "src"

OpticalMethod = Literal["dft", "exp", "lr", "bb"]
OpticalProduct = Literal["oc", "beta", "bkg", "buildingblock"]
OpticalSource = Literal["local", "hub", "auto"]

_OPTICAL_MODEL_TYPE: Final = "optical"
_METHOD_DEFAULT_PRODUCT: Final[dict[str, str]] = {"bb": "buildingblock"}


def _load_hf_artifact_config(config_path: Path = hf_artifacts_config_path) -> dict:
    with config_path.open("rb") as handle:
        return tomllib.load(handle)


def resolve_special_path(value: str | Path) -> Path:
    """
    Resolve ``@data`` and ``@models`` prefixes to absolute paths under the repo root.

    Parameters
    ----------
    value : str or Path
        Path string, optionally starting with ``@data/`` or ``@models/``.

    Returns
    -------
    Path
        Absolute resolved path.
    """
    path = Path(value)
    path_str = path.as_posix()
    if path_str.startswith("@data/") or path_str == "@data":
        suffix = path_str.removeprefix("@data").lstrip("/")
        return (data_root / suffix).resolve()
    if path_str.startswith("@models/") or path_str == "@models":
        suffix = path_str.removeprefix("@models").lstrip("/")
        return (models_root / suffix).resolve()
    if path.is_absolute():
        return path.resolve()
    return (project_root / path).resolve()


def resolve_hf_mapping(
    kind: Literal["data", "models"],
    group: str,
    material: str,
    config_path: Path = hf_artifacts_config_path,
) -> dict[str, str]:
    """
    Look up Hugging Face repository metadata for a mapped artifact directory.

    Parameters
    ----------
    kind : {"data", "models"}
        Artifact category from ``configs/hf-artifacts.toml``.
    group : str
        Experiment or model type (for example ``"optical"``).
    material : str
        Material slug (for example ``"znpc"``).
    config_path : Path, optional
        Path to the HF artifacts TOML config.

    Returns
    -------
    dict[str, str]
        Keys ``repo_id``, ``repo_type``, ``revision``, and ``local_path``.

    Raises
    ------
    ValueError
        If no row matches ``kind``, ``group``, and ``material``.
    """
    config = _load_hf_artifact_config(config_path)
    rows = config.get(kind, [])
    group_key = "experiment_type" if kind == "data" else "model_type"
    for row in rows:
        if row[group_key] == group and row["material"] == material:
            return {
                "repo_id": row["repo_id"],
                "repo_type": row["repo_type"],
                "revision": row.get("revision", "main"),
                "local_path": str(resolve_special_path(row["local_path"])),
            }
    raise ValueError(
        "No Hugging Face mapping found for "
        f"kind={kind}, group={group}, material={material}"
    )


def data_dir_for(
    experiment_type: str,
    material: str,
    source: Literal["local", "hub", "auto"] = "auto",
    config_path: Path = hf_artifacts_config_path,
) -> Path:
    """
    Resolve the local directory for a mapped dataset artifact.

    Parameters
    ----------
    experiment_type : str
        Experiment category (for example ``"xrr"``).
    material : str
        Material slug.
    source : {"local", "hub", "auto"}, optional
        Retrieval policy passed to :func:`resolve_artifact_directory`.
    config_path : Path, optional
        HF artifacts config path.

    Returns
    -------
    Path
        Absolute path to the artifact directory.
    """
    return resolve_artifact_directory(
        kind="data",
        group=experiment_type,
        material=material,
        source=source,
        config_path=config_path,
    )


def model_dir_for(
    model_type: str,
    material: str,
    source: Literal["local", "hub", "auto"] = "auto",
    config_path: Path = hf_artifacts_config_path,
) -> Path:
    """
    Resolve the local directory for a mapped model artifact.

    Parameters
    ----------
    model_type : str
        Model category (for example ``"optical"``).
    material : str
        Material slug.
    source : {"local", "hub", "auto"}, optional
        Retrieval policy passed to :func:`resolve_artifact_directory`.
    config_path : Path, optional
        HF artifacts config path.

    Returns
    -------
    Path
        Absolute path to the artifact directory.
    """
    return resolve_artifact_directory(
        kind="models",
        group=model_type,
        material=material,
        source=source,
        config_path=config_path,
    )


def resolve_artifact_directory(
    kind: Literal["data", "models"],
    group: str,
    material: str,
    source: Literal["local", "hub", "auto"] = "auto",
    config_path: Path = hf_artifacts_config_path,
) -> Path:
    """
    Resolve a mapped artifact directory, optionally syncing from the Hub.

    Parameters
    ----------
    kind : {"data", "models"}
        Artifact category.
    group : str
        Experiment or model type.
    material : str
        Material slug.
    source : {"local", "hub", "auto"}, optional
        ``local`` requires an on-disk tree; ``hub`` always snapshots from the Hub;
        ``auto`` downloads when the local tree is missing.
    config_path : Path, optional
        HF artifacts config path.

    Returns
    -------
    Path
        Absolute path to the artifact directory.

    Raises
    ------
    FileNotFoundError
        If ``source`` is ``local`` or resolution fails after sync.
    """
    mapping = resolve_hf_mapping(
        kind=kind, group=group, material=material, config_path=config_path
    )
    local_path = Path(mapping["local_path"])
    if source == "local":
        if not local_path.exists():
            raise FileNotFoundError(f"Local artifact directory not found: {local_path}")
        return local_path
    if source == "hub" or (source == "auto" and not local_path.exists()):
        local_path.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=mapping["repo_id"],
            repo_type=mapping["repo_type"],
            revision=mapping["revision"],
            local_dir=str(local_path),
            local_dir_use_symlinks=False,
        )
    if not local_path.exists():
        raise FileNotFoundError(
            f"Artifact directory not found after resolution: {local_path}"
        )
    return local_path


def resolve_artifact_file(
    *,
    kind: Literal["data", "models"],
    group: str,
    material: str,
    filename: str | Path,
    source: Literal["local", "hub", "auto"] = "auto",
    config_path: Path = hf_artifacts_config_path,
) -> Path:
    """
    Resolve a single file inside a mapped Hugging Face artifact repository.

    Parameters
    ----------
    kind : {"data", "models"}
        Artifact category from ``configs/hf-artifacts.toml``.
    group : str
        Experiment or model type.
    material : str
        Material slug.
    filename : str or Path
        Repo-relative path (for example ``"dft.csv"``).
    source : {"local", "hub", "auto"}, optional
        ``local`` requires an on-disk copy; ``hub`` always fetches via
        ``hf_hub_download``; ``auto`` uses local files when present.
    config_path : Path, optional
        HF artifacts config path.

    Returns
    -------
    Path
        Absolute path to the resolved file.

    Raises
    ------
    FileNotFoundError
        If ``source`` is ``local`` and the file is missing.
    """
    mapping = resolve_hf_mapping(
        kind=kind, group=group, material=material, config_path=config_path
    )
    local_root = Path(mapping["local_path"])
    rel = Path(filename).as_posix().lstrip("/")
    local_file = (local_root / rel).resolve()

    if source == "local":
        if not local_file.is_file():
            raise FileNotFoundError(f"Local artifact file not found: {local_file}")
        return local_file

    if source == "auto" and local_file.is_file():
        return local_file

    return Path(
        hf_hub_download(
            repo_id=mapping["repo_id"],
            filename=rel,
            repo_type=mapping["repo_type"],
            revision=mapping["revision"],
            local_dir=str(local_root),
        )
    )


def _normalize_material(material: str) -> str:
    return material.strip().lower()


def _normalize_method(method: str) -> str:
    key = method.strip().lower()
    if key == "nexafs":
        return "exp"
    return key


def _normalize_product(product: str) -> str:
    return product.strip().lower()


def _resolve_product(method: str, product: str) -> str:
    method_key = _normalize_method(method)
    product_key = _normalize_product(product)
    if product_key == "oc" and method_key in _METHOD_DEFAULT_PRODUCT:
        return _METHOD_DEFAULT_PRODUCT[method_key]
    return product_key


def optical_artifact_relpath(method: str, product: str = "oc") -> str:
    """
    Build the repo-relative CSV path for an optical method and product.

    Parameters
    ----------
    method : str
        Optical pipeline (for example ``"exp"``, ``"dft"``, ``"lr"``, ``"bb"``).
    product : str, optional
        Artifact stem under the method folder. Defaults to ``"oc"``. For ``"exp"``,
        also ``"beta"`` and ``"bkg"``. For ``"bb"``, the default resolves to
        ``"buildingblock"``.

    Returns
    -------
    str
        Path such as ``"exp/oc.csv"`` under ``@models/optical/<material>/``.
    """
    method_key = _normalize_method(method)
    product_key = _resolve_product(method_key, product)
    return f"{method_key}/{product_key}.csv"


def _exp_csv_header_index(lines: list[str]) -> int | None:
    for idx, line in enumerate(lines):
        first = line.split(",", maxsplit=1)[0].strip().lower()
        if first in {"energy", "enegy"}:
            return idx
    return None


def _read_exp_csv(path: Path) -> pd.DataFrame:
    lines = path.read_text().splitlines()
    header_idx = _exp_csv_header_index(lines)
    if header_idx is None:
        frame = pd.read_csv(path)
    else:
        frame = pd.read_csv(path, skiprows=header_idx)
    if "enegy" in frame.columns:
        frame = frame.rename(columns={"enegy": "energy"})
    return frame


def _exp_csv_preamble(path: Path) -> list[str]:
    lines = path.read_text().splitlines()
    header_idx = _exp_csv_header_index(lines)
    if header_idx is None:
        return []
    return lines[:header_idx]


def _exp_csv_header_names(path: Path) -> list[str]:
    lines = path.read_text().splitlines()
    header_idx = _exp_csv_header_index(lines)
    if header_idx is None:
        return pd.read_csv(path, nrows=0).columns.tolist()
    return [part.strip() for part in lines[header_idx].split(",")]


def write_exp_csv(path: Path, frame: pd.DataFrame) -> None:
    """
    Overwrite an experimental optical CSV while preserving any metadata preamble.

    Renames the ``energy`` column back to the on-disk header spelling when the
    source file used the legacy ``enegy`` label.

    Parameters
    ----------
    path : Path
        Destination CSV path.
    frame : pandas.DataFrame
        Table to write starting at the data header row.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist and no preamble can be inferred.
    """
    if not path.exists():
        raise FileNotFoundError(f"Cannot preserve preamble; file not found: {path}")
    preamble = _exp_csv_preamble(path)
    header_names = _exp_csv_header_names(path)
    out = frame.copy()
    if header_names and header_names[0].lower() == "enegy" and "energy" in out.columns:
        out = out.rename(columns={"energy": "enegy"})
    out = out[[col for col in header_names if col in out.columns]]
    body = out.to_csv(index=False, header=False, lineterminator="\n").rstrip("\n")
    lines = preamble + [",".join(out.columns)] + (body.splitlines() if body else [])
    path.write_text("\n".join(lines) + "\n")


def write_optical_csv(path: Path, frame: pd.DataFrame) -> None:
    """
    Write a plain optical-model CSV without experimental metadata preamble.

    Parameters
    ----------
    path : Path
        Destination CSV path.
    frame : pandas.DataFrame
        Table to serialize.
    """
    frame.to_csv(path, index=False)


def read_oc(
    material: str,
    method: str,
    product: str = "oc",
    *,
    source: OpticalSource = "auto",
    config_path: Path = hf_artifacts_config_path,
) -> pd.DataFrame:
    """
    Load an optical-model CSV for a material, method, and product.

    Resolves ``@models/optical/<material>/<method>/<product>.csv`` via
    ``configs/hf-artifacts.toml`` and optional Hugging Face sync.

    Parameters
    ----------
    material : str
        Material slug (for example ``"cu"``, ``"cu2o"``).
    method : str
        Model pipeline: ``"dft"``, ``"exp"`` (experimental), ``"lr"``, or ``"bb"``.
    product : str, optional
        File stem under the method folder. Default ``"oc"`` loads the primary table
        for that method (``exp/oc.csv``, ``dft/oc.csv``, ``bb/buildingblock.csv``).
        For ``"exp"``, also ``"beta"`` and ``"bkg"``.
    source : {"local", "hub", "auto"}, optional
        Hub retrieval policy passed to :func:`resolve_artifact_file`.
    config_path : Path, optional
        HF artifacts config path.

    Returns
    -------
    pandas.DataFrame
        Parsed CSV contents.

    Raises
    ------
    FileNotFoundError
        If the artifact file cannot be resolved locally or on the Hub.
    """
    material_key = _normalize_material(material)
    method_key = _normalize_method(method)
    rel_path = optical_artifact_relpath(method_key, product)
    path = resolve_artifact_file(
        kind="models",
        group=_OPTICAL_MODEL_TYPE,
        material=material_key,
        filename=rel_path,
        source=source,
        config_path=config_path,
    )
    if method_key == "exp":
        return _read_exp_csv(path)
    return pd.read_csv(path)


def read_ooc(
    filename: str | Path | None = None,
    material: str | None = None,
    data_dir: Path | None = None,
    source: OpticalSource = "auto",
) -> pd.DataFrame:
    """
    Load DFT-style optical constants (backward-compatible alias).

    When ``material`` is set, delegates to :func:`read_oc` with ``method="dft"``
    and ``product="oc"``. Otherwise reads ``filename`` from ``data_dir``.

    Parameters
    ----------
    filename : str or Path, optional
        CSV name relative to ``data_dir`` when ``material`` is omitted.
    material : str, optional
        Material slug resolved through Hugging Face mapping.
    data_dir : Path, optional
        Local directory when ``material`` is not provided.
    source : {"local", "hub", "auto"}, optional
        Hub retrieval policy for mapped artifacts.

    Returns
    -------
    pandas.DataFrame
        Parsed CSV contents.

    Raises
    ------
    ValueError
        If neither ``filename`` nor ``material`` is provided.
    FileNotFoundError
        If the resolved path does not exist.
    """
    if material is not None:
        rel_name = "oc" if filename is None else Path(filename).stem
        return read_oc(material, "dft", rel_name, source=source)
    if filename is None:
        raise ValueError("Either filename or material must be provided")
    base = models_optical if data_dir is None else data_dir
    path = Path(filename)
    if not path.is_absolute():
        path = base / path
    if not path.is_file():
        raise FileNotFoundError(f"Optical constants file not found: {path}")
    return pd.read_csv(path)
