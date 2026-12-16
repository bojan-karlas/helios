"""Stage: cohort initialization (``helios prep initialize``).

Creates whatever a cohort root is missing -- slides imported into ``wsi/``,
``metadata/image_metadata.csv`` and, optionally, ``dataset.yaml`` -- and checks
what already exists. It is the first step of bare ``helios prep``. Existing
files are never overwritten, so ``overwrite`` does not apply to this stage.
"""
from __future__ import annotations

import logging
from pathlib import Path

from helios.data.cohort import ResolvedDataset
from helios.data.initialize import initialize_cohort
from helios.progress import DEFAULT_PROGRESS, Progress
from helios.stages._runtime import DatasetArgs, ParallelConfig, StorageDirs, resolve_datasets

# -- configurable defaults (source of truth for configs/default.yaml) ----------
DEFAULT_SYMLINK: bool = False
DEFAULT_PATIENT_ID_REGEX: str | None = None
DEFAULT_CREATE_DATASET_YAML: bool = False


def prep_initialize(
    *,
    datasets: DatasetArgs,
    dirs: StorageDirs | None = None,
    parallel: ParallelConfig | None = None,
    import_from: str | Path | None = None,
    symlink: bool = DEFAULT_SYMLINK,
    patient_id_regex: str | None = DEFAULT_PATIENT_ID_REGEX,
    create_dataset_yaml: bool = DEFAULT_CREATE_DATASET_YAML,
    dataset_id: str | None = None,
    dataset_name: str | None = None,
    overwrite: bool = False,
    progress: Progress = DEFAULT_PROGRESS,
) -> None:
    """Create each dataset root's missing cohort files and validate existing ones.

    GRAIN CONTRACT: one physical dataset root per unit, run serially (file
    system work only). ``import_from``, ``dataset_id`` and ``dataset_name``
    describe a single dataset, so they require exactly one dataset root.
    """
    resolved = resolve_datasets(datasets, dirs=dirs, progress=progress)
    roots: dict[Path, ResolvedDataset] = {}
    for ds in resolved:
        roots.setdefault(ds.root, ds)
    if len(roots) != 1 and any(value is not None for value in (import_from, dataset_id, dataset_name)):
        raise ValueError("Importing slides or naming the dataset requires exactly one dataset root.")
    for root, ds in roots.items():
        result = initialize_cohort(
            root,
            import_from=import_from,
            symlink=symlink,
            patient_id_regex=patient_id_regex,
            create_dataset_yaml=create_dataset_yaml,
            dataset_id=dataset_id,
            dataset_name=dataset_name,
            where=ds.where,
        )
        for message in result.warnings:
            if progress.enabled:
                progress.log(message, level=logging.WARNING)
            else:
                logging.getLogger("helios").warning(message)
        imported = f", imported {result.imported_files} file(s)" if import_from is not None else ""
        progress.log(
            f"initialized dataset={ds.name}: {result.image_count} slide(s), metadata {result.metadata}, "
            f"dataset.yaml {result.descriptor}{imported}"
        )
