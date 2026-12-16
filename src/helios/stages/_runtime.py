"""Shared stage orchestration helpers --- stores, folds, cohort pooling.

Stages (unlike pure components) own all artifact-store I/O and the dataset /
partition / fold loops. These helpers capture the few patterns every stage
repeats so the orchestration shape stays identical across ``prep``/``fit``/
``predict``/``report``:

* :func:`cohort_store` -- route each constituent's artifacts by storage role.
* :func:`resolve_datasets` -- validate constituent and run root settings.
* :func:`folds_of` / :func:`folds_across` --- discover the K cross-validation folds
  from the optional ``splits`` artifact (``[None]`` == trained without CV).
* :func:`train_ids` --- the image ids in a fold's *train* split (the rows a
  per-fold ``fit`` component learns from).

The fold model: ``splits`` is an OPTIONAL tidy CSV (``image_id, fold, split``).
Absent means a single fold-free model; otherwise there is one model per fold.
The ``fold`` key is dropped from paths when ``None`` (see
:data:`helios.data.resolver.OPTIONAL_KEYS`), so the same artifact id addresses
both the per-fold and the reduced instances.
"""
from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from helios.data.catalog import StorageRole
from helios.data.cohort import DatasetArgs, ResolvedDataset
from helios.data.cohort import resolve_datasets as resolve_dataset_args
from helios.data.io import ArtifactStore, read
from helios.data.resolver import Dirs, Resolver, StorageDirs
from helios.progress import DEFAULT_PROGRESS, Progress
from helios.stages._ray import (
    ParallelConfig,
    StageExecutionError,
    WorkContext,
    WorkFailure,
    available_cpu_count,
    available_gpu_count,
    run_cellvit_isolated,
    run_work_units,
)

__all__ = [
    "DatasetArgs",
    "ResolvedDataset",
    "ParallelConfig",
    "StageExecutionError",
    "WorkContext",
    "WorkFailure",
    "available_cpu_count",
    "available_gpu_count",
    "run_cellvit_isolated",
    "run_work_units",
    "resolve_datasets",
    "dataset_name",
    "tag_dataset",
    "drop_provenance",
    "filtered_ids",
    "select_image_ids",
    "cohort_store",
    "StorageDirs",
    "resolve_splits_path",
    "read_splits",
    "folds_of",
    "folds_across",
    "train_ids",
    "heldout_ids",
    "build_cohort_provenance",
    "build_bundle_metadata",
    "model_folds",
]

SPLIT_COLUMN = "split"
FOLD_COLUMN = "fold"
TRAIN_SPLIT = "train"
TEST_SPLIT = "test"
DATASET_COLUMN = "dataset"
IMAGE_ID_COLUMN = "image_id"


def dataset_name(dataset: str | Path) -> str:
    """The cohort's short name (its root directory name), used for provenance."""
    return Path(dataset).name


def tag_dataset(frame: pd.DataFrame, dataset: str | Path) -> pd.DataFrame:
    """Stamp a ``dataset`` provenance column recording the source cohort.

    Result tables are commonly concatenated across cohorts downstream; carrying
    the source cohort name on every row keeps that join lossless. Returns a copy
    with ``dataset`` as the leading column (existing values are overwritten).
    """
    tagged = frame.copy()
    tagged.insert(0, DATASET_COLUMN, dataset_name(dataset))
    return tagged


def filtered_ids(store: ArtifactStore, where: str | None) -> set[str] | None:
    """Image ids selected by a pandas-``query`` ``where`` over ``image_metadata``.

    ``None`` (no filter) returns ``None`` (select everything). Otherwise evaluate
    the expression against the cohort metadata and return the matching ids.
    """
    if not where:
        return None
    meta = store.read("image_metadata")
    return {str(i) for i in meta.query(where)[IMAGE_ID_COLUMN]}


def select_image_ids(
    ds: ResolvedDataset,
    store: ArtifactStore,
    image_ids: list[str] | None,
) -> list[str]:
    """The working image ids for a per-cohort stage on dataset ``ds``.

    Starts from an explicit ``image_ids`` override (else the whole cohort), then
    narrows to the dataset's row filter (``ds.where``) so a cohort definition's
    population is honoured uniformly across ``prep`` / ``predict`` / ``report``.
    """
    base = image_ids if image_ids is not None else ds.dataset().image_ids
    keep = filtered_ids(store, ds.where)
    return base if keep is None else [i for i in base if i in keep]


def drop_provenance(frame: pd.DataFrame) -> pd.DataFrame:
    """Strip the ``dataset`` provenance column before using a table as features.

    Result CSVs carry a ``dataset`` provenance column (:func:`tag_dataset`); when
    such a table is fed back in as *model input* (e.g. the fusion feature join),
    that column is metadata, not a feature, and must be dropped first.
    """
    return frame.drop(columns=[DATASET_COLUMN], errors="ignore")


def resolve_datasets(
    datasets: DatasetArgs,
    *,
    where: str | None = None,
    dirs: StorageDirs | None = None,
    produces: tuple[StorageRole, ...] = (),
    progress: Progress = DEFAULT_PROGRESS,
    parallel: ParallelConfig | None = None,
    shared_outputs: bool = False,
) -> list[ResolvedDataset]:
    """Resolve constituents and reject ambiguous run destinations before I/O."""
    resolved = resolve_dataset_args(datasets, where=where)
    overrides = dirs or StorageDirs()
    if len(resolved) > 1:
        _validate_unique_union_image_ids(resolved)
        if overrides.preprocessing_dir is not None:
            ids: set[str] = set()
            for ds in resolved:
                # Metadata may not exist yet; prep initialize creates it and later stages re-check.
                if not ds.dataset().image_metadata_path.is_file():
                    continue
                selected = select_image_ids(ds, cohort_store(ds), None)
                duplicates = ids.intersection(selected)
                if duplicates:
                    raise ValueError(f"Shared preprocessing has duplicate image_ids: {sorted(duplicates)[:5]}")
                ids.update(selected)
    if overrides.results_dir is not None or overrides.output_dir is not None:
        names = [ds.logical_name for ds in resolved]
        if any(name in {"", ".", ".."} or Path(name).name != name for name in names):
            raise ValueError("A shared results_dir requires single-directory cohort/dataset names.")
        # Distinct physical dirs must either share one named logical cohort or have distinct names.
        by_name: dict[str, set[Path]] = {}
        for ds in resolved:
            if ds.cohort_name is None:
                by_name.setdefault(ds.name, set()).add(ds.root)
        if any(len(paths) > 1 for paths in by_name.values()):
            raise ValueError("A shared results_dir requires distinct, nonempty dataset directory names.")
    for ds in resolved:
        store = cohort_store(ds, overrides)
        for role in produces:
            location = getattr(store.output_resolver.dirs, f"{role}_dir")
            if location is None:
                message = f"{role} outputs will NOT be saved for {ds.logical_name}; no destination supplied."
                if progress.enabled:
                    progress.log(message, level=logging.WARNING)
                else:
                    logging.getLogger("helios").warning(message)
                if shared_outputs and parallel is not None and parallel.enabled:
                    raise ValueError(
                        f"Parallel {role} reduction requires a saved destination; "
                        "select its directory or use serial execution."
                    )
            else:
                progress.log(f"save {role} dataset={ds.logical_name}: {location}")
    return resolved


def _validate_unique_union_image_ids(datasets: Sequence[ResolvedDataset]) -> None:
    """Ensure a named multi-dataset union has no duplicate image_ids across constituents."""
    by_cohort: dict[str, list[ResolvedDataset]] = {}
    for ds in datasets:
        if ds.cohort_name is not None:
            by_cohort.setdefault(ds.cohort_name, []).append(ds)
    for group in by_cohort.values():
        if len(group) <= 1:
            continue
        seen: set[str] = set()
        duplicates: list[str] = []
        for ds in group:
            meta_path = ds.dataset().image_metadata_path
            if not meta_path.is_file():
                continue
            store = cohort_store(ds)
            ids = select_image_ids(ds, store, None)
            for image_id in ids:
                if image_id in seen:
                    duplicates.append(image_id)
                else:
                    seen.add(image_id)
        if duplicates:
            raise ValueError(
                f"Union cohort has duplicate image_ids across constituent datasets: {duplicates[:5]}"
            )


def cohort_store(dataset: str | Path | ResolvedDataset, dirs: StorageDirs | None = None) -> ArtifactStore:
    """Use constituent-local data dirs and shared run model/results overrides."""
    ds = dataset if isinstance(dataset, ResolvedDataset) else ResolvedDataset(Path(dataset))
    overrides = dirs or StorageDirs()
    results_input = Path(overrides.results_dir) / ds.logical_name if overrides.results_dir is not None else None
    inputs = Dirs(
        source_dir=ds.root,
        preprocessing_dir=overrides.preprocessing_dir or ds.preprocessing_dir,
        models_dir=overrides.models_dir,
        results_dir=results_input,
    )
    results_output = overrides.destination("results")
    outputs = Dirs(
        source_dir=ds.root,
        preprocessing_dir=overrides.preprocessing_dir or ds.preprocessing_dir,
        models_dir=overrides.destination("models"),
        results_dir=results_output / ds.logical_name if results_output is not None else None,
    )
    return ArtifactStore(Resolver(inputs), output_resolver=Resolver(outputs))


def resolve_splits_path(
    dataset: ResolvedDataset | ArtifactStore,
    dirs: StorageDirs | None = None,
) -> Path:
    """Resolve the CV splits CSV path for a dataset or cohort."""
    overrides = dirs or StorageDirs()
    if overrides.splits_file is not None:
        return Path(overrides.splits_file)
    elif isinstance(dataset, ResolvedDataset) and dataset.splits_file is not None:
        return dataset.splits_file
    elif isinstance(dataset, ResolvedDataset) and (
        overrides.preprocessing_dir is not None or dataset.preprocessing_dir is not None
    ):
        return cohort_store(dataset, overrides).path("splits")
    elif isinstance(dataset, ResolvedDataset) and dataset.cohort_file is not None:
        return dataset.cohort_file.with_suffix(".splits.csv")
    elif isinstance(dataset, ArtifactStore):
        return dataset.resolver.path("splits")
    else:
        store = cohort_store(dataset, overrides)
        return store.resolver.path("splits")


def expand_fold_assignment(assignment: pd.DataFrame) -> pd.DataFrame:
    """Expand a flat ``(image_id, fold)`` table to the long ``(image_id, fold, split)`` format.

    Each row of a flat table names the one fold in which that image is held out:
    the image is ``test`` in that fold and ``train`` in every other fold. Rows
    with no fold are dropped, so those images are in no fold. An image listed
    under more than one fold is an error, because its test fold would be ambiguous.
    """
    rows = assignment[[IMAGE_ID_COLUMN, FOLD_COLUMN]].dropna(subset=[FOLD_COLUMN])
    repeated = rows.loc[rows[IMAGE_ID_COLUMN].duplicated(), IMAGE_ID_COLUMN].astype(str).unique().tolist()
    if repeated:
        raise ValueError(
            f"Fold assignment lists {len(repeated)} image(s) more than once, "
            f"so their test fold is ambiguous: {repeated[:5]}"
        )
    test_fold = rows[FOLD_COLUMN].astype(int)
    folds = pd.DataFrame({FOLD_COLUMN: sorted(test_fold.unique().tolist())})
    expanded = rows[[IMAGE_ID_COLUMN]].assign(_test_fold=test_fold).merge(folds, how="cross")
    is_test = expanded[FOLD_COLUMN] == expanded["_test_fold"]
    expanded[SPLIT_COLUMN] = is_test.map({True: TEST_SPLIT, False: TRAIN_SPLIT})
    return expanded[[IMAGE_ID_COLUMN, FOLD_COLUMN, SPLIT_COLUMN]]


def read_splits(
    store_or_ds: ArtifactStore | ResolvedDataset,
    dirs: StorageDirs | None = None,
    *,
    progress: Progress = DEFAULT_PROGRESS,
) -> pd.DataFrame | None:
    """Read the selected file; only an absent implicit default permits no CV.

    The file is either the long ``(image_id, fold, split)`` format or a flat
    ``(image_id, fold)`` assignment, see :func:`expand_fold_assignment`.
    """
    path = resolve_splits_path(store_or_ds, dirs)
    explicit = (
        (dirs is not None and dirs.splits_file is not None)
        or (isinstance(store_or_ds, ResolvedDataset) and store_or_ds.splits_file is not None)
    )
    if not path.exists() and not explicit:
        progress.log(f"No splits at {path}; using the entire selected cohort.")
        return None
    if not path.is_file():
        raise FileNotFoundError(f"Selected splits file does not exist or is not a file: {path}")
    progress.log(f"Loaded splits from {path}")
    splits = read(path, "csv")
    if {IMAGE_ID_COLUMN, FOLD_COLUMN} <= set(splits.columns) and SPLIT_COLUMN not in splits:
        return expand_fold_assignment(splits)
    return splits


def folds_of(
    store_or_ds: ArtifactStore | ResolvedDataset,
    dirs: StorageDirs | None = None,
) -> list[int | None]:
    """Folds defined by a cohort's ``splits`` (``[None]`` if trained without CV)."""
    splits = read_splits(store_or_ds, dirs)
    if splits is None or FOLD_COLUMN not in splits:
        return [None]
    folds: list[int | None] = [int(f) for f in sorted(splits[FOLD_COLUMN].dropna().unique())]
    return folds or [None]


def folds_across(
    stores_or_datasets: Sequence[ArtifactStore | ResolvedDataset],
    dirs: StorageDirs | None = None,
) -> list[int | None]:
    """Union of folds across pooled training cohorts.

    Used by ``fit`` stages that pool several ``--dataset`` cohorts: if any cohort
    defines folds, train per fold; if none do, train a single fold-free model.
    """
    seen: set[int] = set()
    for item in stores_or_datasets:
        for fold in folds_of(item, dirs):
            if fold is not None:
                seen.add(fold)
    result: list[int | None] = [f for f in sorted(seen)]
    return result or [None]


def train_ids(
    store_or_ds: ArtifactStore | ResolvedDataset,
    fold: int | None,
    *,
    where: str | None = None,
    dirs: StorageDirs | None = None,
) -> list[str]:
    """Image ids in ``fold``'s train split (all images when there is no CV).

    With no ``splits`` (or ``fold is None``) every image is a training row.
    With splits, return the ids whose ``split == train`` for that fold. An
    optional ``where`` pandas-``query`` further restricts the rows to a metadata
    subpopulation (e.g. ``"path_stage in ['I', 'II']"``), composed *after* the
    fold's train split so filtering never leaks test images into training.
    """
    store = cohort_store(store_or_ds, dirs) if isinstance(store_or_ds, ResolvedDataset) else store_or_ds
    effective_where = where if where is not None else (
        store_or_ds.where if isinstance(store_or_ds, ResolvedDataset) else None
    )
    splits = read_splits(store_or_ds, dirs)
    all_ids = [str(i) for i in store.read("image_metadata")[IMAGE_ID_COLUMN]]
    if splits is None or fold is None or FOLD_COLUMN not in splits:
        ids = all_ids
    else:
        rows = splits[splits[FOLD_COLUMN] == fold]
        if SPLIT_COLUMN in rows:
            rows = rows[rows[SPLIT_COLUMN] == TRAIN_SPLIT]
        split_ids = {str(i) for i in rows[IMAGE_ID_COLUMN]}
        ids = [i for i in all_ids if i in split_ids]
    keep = filtered_ids(store, effective_where)
    return ids if keep is None else [i for i in ids if i in keep]


def heldout_ids(
    store_or_ds: ArtifactStore | ResolvedDataset,
    fold: int | None,
    *,
    where: str | None = None,
    dirs: StorageDirs | None = None,
) -> list[str]:
    """Image ids in ``fold``'s test split (none when there is no CV).

    The counterpart of :func:`train_ids`, with the same ``where`` handling.
    """
    store = cohort_store(store_or_ds, dirs) if isinstance(store_or_ds, ResolvedDataset) else store_or_ds
    effective_where = where if where is not None else (
        store_or_ds.where if isinstance(store_or_ds, ResolvedDataset) else None
    )
    splits = read_splits(store_or_ds, dirs)
    if splits is None or fold is None or SPLIT_COLUMN not in splits:
        return []
    rows = splits[(splits[FOLD_COLUMN] == fold) & (splits[SPLIT_COLUMN] == TEST_SPLIT)]
    split_ids = {str(i) for i in rows[IMAGE_ID_COLUMN]}
    ids = [str(i) for i in store.read("image_metadata")[IMAGE_ID_COLUMN] if str(i) in split_ids]
    keep = filtered_ids(store, effective_where)
    return ids if keep is None else [i for i in ids if i in keep]


def build_cohort_provenance(
    datasets: Sequence[ResolvedDataset],
    dirs: StorageDirs | None = None,
) -> dict[str, object]:
    """Serialize resolved cohort constituents into a re-runnable ``cohort.yaml`` mapping."""
    lead = datasets[0]
    entries: list[dict[str, object]] = []
    for ds in datasets:
        entry: dict[str, object] = {"source_dir": str(ds.root.absolute())}
        pre = (dirs.preprocessing_dir if dirs else None) or ds.preprocessing_dir
        if pre is not None:
            entry["preprocessing_dir"] = str(Path(pre).absolute())
        if ds.augmentations:
            entry["augmentations"] = [str(a.absolute()) for a in ds.augmentations]
        entries.append(entry)
    doc: dict[str, object] = {
        "name": lead.logical_name,
        "datasets": entries,
    }
    if lead.where:
        doc["filter"] = lead.where
    splits_path = resolve_splits_path(lead, dirs)
    if splits_path.is_file():
        doc["splits"] = str(splits_path.absolute())
    return doc


def build_bundle_metadata(
    noun: str,
    params: dict[str, object],
    datasets: Sequence[ResolvedDataset],
    dirs: StorageDirs | None = None,
    *,
    fold: int | None = None,
    run_id: str | None = None,
) -> dict[str, object]:
    """Build re-runnable ``config.yaml`` + ``cohort.yaml`` metadata for a model bundle.

    The manifest provenance also records the ``run_id`` whose logs hold the training record
    (``None`` when logs were not saved) and the code version that trained the model.
    """
    from helios.utils.provenance import CODE_VERSION

    return {
        "config": {"fit": {noun: params}},
        "cohort": build_cohort_provenance(datasets, dirs),
        "stage": f"fit.{noun}",
        "fold": fold,
        "cohort_name": datasets[0].logical_name,
        "run_id": run_id,
        "code": CODE_VERSION,
    }


def model_folds(store: ArtifactStore, model_id: str) -> list[int | None]:
    """Folds an inference stage should score with, enumerated from saved models.

    Inference enumerates folds from the *model* (not ``splits``): a single
    fold-free bundle ⇒ ``[None]`` (deploy / no-CV); otherwise every fold whose
    per-fold bundle actually exists on disk. Folds are discovered by scanning
    the model's own directory (``fold=N`` entries) rather than the scoring
    cohort's ``splits`` --- a deploy cohort scored with per-fold models
    trained elsewhere has no ``splits`` of its own, so that would find
    nothing even though the fold bundles are right there. Returns ``[]`` when
    no model has been fit yet.
    """
    if store.exists(model_id, fold=None):
        return [None]
    root = store.path(model_id, fold=0).parent
    if not root.is_dir():
        return []
    folds: list[int] = []
    for entry in sorted(root.iterdir()):
        name = entry.name
        if name.startswith(f"{FOLD_COLUMN}="):
            try:
                fold = int(name[len(FOLD_COLUMN) + 1 :])
            except ValueError:
                continue
            if store.exists(model_id, fold=fold):
                folds.append(fold)
    return sorted(folds)
