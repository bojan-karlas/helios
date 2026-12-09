"""Stages: patch morphology analysis (``helios fit/predict morphology``).

``fit morphology`` clusters tiles from the MIL aligned patch embeddings and
attention, then fits one cluster-presence risk model per fold. With
``cluster_fit_mode="pooled"`` one clustering is fit over the training cohort's
filtered slides from all fold models' embeddings concatenated, and shared by
every fold; with ``"foldwise"`` each fold fits its own clustering from its own
embeddings and training slides. ``predict morphology`` assigns clusters, scores
cluster presence, and produces the morphology risk score, reducing the fold
models internally.
"""
from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import yaml

from helios.components.morphology import (
    MorphologyClustering,
    MorphologyEstimator,
    fit_clustering,
    infer_morphology,
    mean_attention,
    train_morphology,
    train_risk_model,
)
from helios.data.bundle import load_bundle
from helios.data.cohort import ResolvedDataset
from helios.data.io import ArtifactStore
from helios.progress import DEFAULT_PROGRESS, Progress
from helios.stages._ray import gpu_reservation
from helios.stages._runtime import (
    DatasetArgs,
    ParallelConfig,
    StorageDirs,
    WorkContext,
    build_bundle_metadata,
    cohort_store,
    folds_across,
    model_folds,
    read_splits,
    resolve_datasets,
    run_work_units,
    select_image_ids,
    tag_dataset,
    train_ids,
)

# -- configurable defaults (source of truth for configs/default.yaml) ----------
ClusterFitMode = Literal["pooled", "foldwise"]
DEFAULT_CLUSTER_FIT_MODE: str = "pooled"
DEFAULT_TARGET: str = "disease_pfs_recurred_5yfu"
DEFAULT_ATTENTION_CUTOFF: float = 0.8
DEFAULT_N_PCA: int = 256
DEFAULT_PCA_FIT_SAMPLE: int = 200_000
DEFAULT_K_MICRO: int = 3000
DEFAULT_KMEANS_NITER: int = 25
DEFAULT_K_NEIGHBORS: int = 20
DEFAULT_RESOLUTION: float = 2.0
DEFAULT_SIGNIFICANCE_ALPHA: float = 0.05
DEFAULT_ESTIMATOR: str = "random_forest"
DEFAULT_SEED: int = 42
DEFAULT_KMEANS_THREADS: int = 24
DEFAULT_DEVICE: str = "cuda"

#: Settings that define a clustering; ``filter`` is the cohort filter (``--filter``).
CLUSTERING_KEYS: tuple[str, ...] = (
    "cluster_fit_mode", "filter", "attention_cutoff", "n_pca", "pca_fit_sample", "k_micro", "kmeans_niter",
    "k_neighbors", "resolution", "seed", "kmeans_threads", "device",
)
#: Settings that define a per-fold risk model (on top of its clustering).
RISK_KEYS: tuple[str, ...] = ("target", "significance_alpha", "estimator", "seed")


def fit_morphology(
    *,
    datasets: DatasetArgs,
    dirs: StorageDirs | None = None,
    parallel: ParallelConfig | None = None,
    cluster_fit_mode: ClusterFitMode = DEFAULT_CLUSTER_FIT_MODE,  # type: ignore[assignment]
    target: str = DEFAULT_TARGET,
    attention_cutoff: float = DEFAULT_ATTENTION_CUTOFF,
    n_pca: int = DEFAULT_N_PCA,
    pca_fit_sample: int = DEFAULT_PCA_FIT_SAMPLE,
    k_micro: int = DEFAULT_K_MICRO,
    kmeans_niter: int = DEFAULT_KMEANS_NITER,
    k_neighbors: int = DEFAULT_K_NEIGHBORS,
    resolution: float = DEFAULT_RESOLUTION,
    significance_alpha: float = DEFAULT_SIGNIFICANCE_ALPHA,
    estimator: MorphologyEstimator = DEFAULT_ESTIMATOR,  # type: ignore[assignment]
    seed: int = DEFAULT_SEED,
    kmeans_threads: int = DEFAULT_KMEANS_THREADS,
    device: str = DEFAULT_DEVICE,
    overwrite: bool = False,
    progress: Progress = DEFAULT_PROGRESS,
) -> None:
    """Fit the tile clustering(s) and one cluster-presence risk model per fold.

    GRAIN CONTRACT: one fold per work unit (plus one unit for the pooled
    clustering, before the folds). Requires per-fold ``aligned_patch_embeddings``
    + ``patch_attention`` (from ``predict mil``). Writes
    ``model_morphology_clustering`` (pooled) and ``model_morphology`` keyed by
    fold. The cohort filter (``--filter``) selects the slides that define the
    clustering and train the risk models.

    Saved models whose settings match are skipped; a mismatch is an error
    unless ``overwrite``, which refits the risk models and refits a clustering
    only when its own settings changed.
    """
    if cluster_fit_mode not in ("pooled", "foldwise"):
        raise ValueError(f"cluster_fit_mode must be 'pooled' or 'foldwise', got {cluster_fit_mode!r}.")
    params: dict[str, Any] = {
        "cluster_fit_mode": cluster_fit_mode,
        "target": target,
        "attention_cutoff": attention_cutoff,
        "n_pca": n_pca,
        "pca_fit_sample": pca_fit_sample,
        "k_micro": k_micro,
        "kmeans_niter": kmeans_niter,
        "k_neighbors": k_neighbors,
        "resolution": resolution,
        "significance_alpha": significance_alpha,
        "estimator": estimator,
        "seed": seed,
        "kmeans_threads": kmeans_threads,
        "device": device,
    }
    resolved = resolve_datasets(datasets, dirs=dirs, produces=("models",), progress=progress)
    folds = folds_across(resolved, dirs)
    pooled = cluster_fit_mode == "pooled"
    if pooled:
        run_work_units(
            ["clustering"],
            partial(
                _fit_pooled_clustering, resolved=resolved, dirs=dirs, folds=folds, params=params,
                overwrite=overwrite,
            ),
            stage="fit morphology clustering",
            progress=progress,
            parallel=parallel,
            num_cpus=1.0,
            num_gpus=gpu_reservation(device, parallel),
        )
    run_work_units(
        folds,
        partial(_fit_morphology_fold, resolved=resolved, dirs=dirs, params=params, overwrite=overwrite),
        stage="fit morphology",
        unit_id=lambda fold: f"fold={fold}",
        progress=progress,
        parallel=parallel,
        num_cpus=1.0,
        num_gpus=0.0 if pooled else gpu_reservation(device, parallel),
    )


def _fit_pooled_clustering(
    _unit: str,
    ctx: WorkContext,
    *,
    resolved: list[ResolvedDataset],
    dirs: StorageDirs | None,
    folds: list[int | None],
    params: dict[str, Any],
    overwrite: bool,
) -> str:
    """Fit (or reuse) the one clustering shared by every fold."""
    out = cohort_store(resolved[0], dirs)
    changed = _changed_settings(out, "model_morphology_clustering", None, params, resolved, CLUSTERING_KEYS)
    if changed == []:
        ctx.progress.log("reusing model_morphology_clustering (exists with the same settings)")
        return "skipped"
    if changed and not overwrite:
        raise ValueError(_mismatch_message("model_morphology_clustering", changed))

    paths: dict[str, list[Path]] = {}
    attention: dict[int | None, list[pd.DataFrame]] = {fold: [] for fold in folds}
    for ds in resolved:
        store = cohort_store(ds, dirs)
        ids = sorted({i for fold in folds for i in train_ids(ds, fold, where=ds.where, dirs=dirs)})
        for image_id in ctx.progress.timed(ids, f"reading attention {ds.name} folds={len(folds)}"):
            paths[image_id] = [_embedding_path(store, ds, fold, image_id) for fold in folds]
            for fold in folds:
                attention[fold].append(store.read("patch_attention", fold=fold, image_id=image_id).assign(
                    image_id=image_id))
    ctx.progress.log(f"fitting pooled clustering slides={len(paths)} folds={folds}")
    clustering = fit_clustering(
        paths, mean_attention([pd.concat(attention[fold], ignore_index=True) for fold in folds]),
        **_clustering_kwargs(params), progress=ctx.progress,
    )
    clustering.embedding_folds = list(folds)
    meta = build_bundle_metadata(
        "morphology", {k: params[k] for k in CLUSTERING_KEYS if k != "filter"}, resolved, dirs, run_id=ctx.run_id,
    )
    out.write("model_morphology_clustering", clustering, metadata=meta)
    ctx.progress.log(f"computed model_morphology_clustering clusters={int(clustering.valid_clusters.sum())}")
    return "completed"


def _fit_morphology_fold(
    fold: int | None,
    ctx: WorkContext,
    *,
    resolved: list[ResolvedDataset],
    dirs: StorageDirs | None,
    params: dict[str, Any],
    overwrite: bool,
) -> str:
    """Fit and persist one fold's risk model (and, foldwise, its clustering)."""
    stores = [cohort_store(ds, dirs) for ds in resolved]
    out = stores[0]
    changed = _changed_settings(out, "model_morphology", fold, params, resolved, CLUSTERING_KEYS + RISK_KEYS)
    if changed == [] and not overwrite:
        ctx.progress.log(f"skip model_morphology fold={fold} (exists with the same settings)")
        return "skipped"
    if changed and not overwrite:
        raise ValueError(_mismatch_message(f"model_morphology fold={fold}", changed))

    paths: dict[str, Path] = {}
    attention: list[pd.DataFrame] = []
    labels: list[pd.DataFrame] = []
    pooled = params["cluster_fit_mode"] == "pooled"
    for ds, store in zip(resolved, stores, strict=True):
        meta = ds.dataset().image_metadata.set_index("image_id")
        ids = train_ids(ds, fold, where=ds.where, dirs=dirs)
        missing_meta = [i for i in ids if i not in meta.index]
        if missing_meta:
            raise ValueError(f"Missing image_metadata rows for training slides in {ds.name}: {missing_meta[:5]}")
        labels.append(meta.loc[ids].reset_index())
        if not pooled:
            for image_id in ctx.progress.timed(ids, f"reading attention {ds.name} fold={fold}"):
                paths[image_id] = _embedding_path(store, ds, fold, image_id)
                attention.append(store.read("patch_attention", fold=fold, image_id=image_id).assign(
                    image_id=image_id))
    label_table = pd.concat(labels, ignore_index=True)
    risk_kwargs = {
        "target": params["target"], "significance_alpha": params["significance_alpha"],
        "estimator": params["estimator"], "seed": params["seed"],
    }

    if pooled:
        clustering = _read_saved(out, "model_morphology_clustering", None)
        missing = set(label_table["image_id"]) - set(clustering.presence["image_id"])
        if missing:
            raise ValueError(f"Pooled clustering lacks {len(missing)} training slides of fold={fold}; refit it.")
        bundle = train_risk_model(clustering.presence, label_table, **risk_kwargs)
    elif changed is not None and not set(changed) & set(CLUSTERING_KEYS):
        ctx.progress.log(f"reusing the fold={fold} clustering; refitting its risk model")
        clustering = _read_saved(out, "model_morphology", fold).clustering
        bundle = train_risk_model(clustering.presence, label_table, clustering=clustering, **risk_kwargs)
    else:
        bundle = train_morphology(
            paths, pd.concat(attention, ignore_index=True) if attention else pd.DataFrame(), label_table,
            **{**_clustering_kwargs(params), **risk_kwargs}, progress=ctx.progress,
        )
    meta_out = build_bundle_metadata("morphology", dict(params), resolved, dirs, fold=fold, run_id=ctx.run_id)
    out.write("model_morphology", bundle, metadata=meta_out, fold=fold)
    ctx.progress.log(f"computed model_morphology fold={fold}")
    return "completed"


def predict_morphology(
    *,
    datasets: DatasetArgs,
    dirs: StorageDirs | None = None,
    parallel: ParallelConfig | None = None,
    image_ids: list[str] | None = None,
    attention_cutoff: float | None = None,
    device: str = DEFAULT_DEVICE,
    overwrite: bool = False,
    progress: Progress = DEFAULT_PROGRESS,
) -> None:
    """Cluster, score presence, and produce morphology risk per cohort.

    GRAIN CONTRACT: one cohort per call of the inference component (a cohort's
    constituents share one results folder, so they are scored together); the
    component consumes all fold models and reduces OOF/ensemble. Writes
    ``tile_clusters`` (per image), ``patch_morphology_presence`` and
    ``patch_morphology_risk_score``. ``attention_cutoff`` overrides the training
    cutoff for presence; the fit mode comes from the saved models.
    """
    resolved = resolve_datasets(datasets, dirs=dirs, produces=("results",), progress=progress)
    groups: dict[tuple[str, Path | None], list[ResolvedDataset]] = {}
    for ds in resolved:
        groups.setdefault((ds.logical_name, cohort_store(ds, dirs).output_path("patch_morphology_risk_score")),
                          []).append(ds)

    for constituents in groups.values():
        name = constituents[0].logical_name
        store = cohort_store(constituents[0], dirs)
        folds = model_folds(store, "model_morphology")
        if not folds:
            raise FileNotFoundError(f"No model_morphology bundle found under {name}.")
        if not overwrite and store.output_exists("patch_morphology_risk_score"):
            progress.log(f"skip morphology predictions {name} (exists)")
            continue
        ids_by_dataset = {ds.name: select_image_ids(ds, cohort_store(ds, dirs), image_ids) for ds in constituents}
        ids = [i for group in ids_by_dataset.values() for i in group]

        models = {fold: store.read("model_morphology", fold=fold) for fold in folds}
        pooled = [m.clustering is None for m in models.values()]
        if any(pooled) and not all(pooled):
            raise ValueError(f"{name}: model_morphology folds mix pooled and foldwise fits; refit with --overwrite.")
        clustering: MorphologyClustering | None = store.read("model_morphology_clustering") if all(pooled) else None
        embedding_folds = (
            clustering.embedding_folds if clustering is not None and clustering.embedding_folds is not None else folds
        )
        paths = {
            fold: {i: store.path("aligned_patch_embeddings", fold=fold, image_id=i) for i in ids}
            for fold in embedding_folds
        }
        attention = {fold: _stack_attention(store, fold, ids, progress) for fold in embedding_folds}
        clusters, presence, risk_score = infer_morphology(
            models, paths, attention, read_splits(constituents[0], dirs, progress=progress),
            clustering=clustering, attention_cutoff=attention_cutoff, device=device, progress=progress,
        )
        for image_id, group in clusters.groupby("image_id"):
            store.write("tile_clusters", group, image_id=str(image_id))
        store.write("patch_morphology_presence", _tag_constituents(presence, ids_by_dataset))
        store.write("patch_morphology_risk_score", _tag_constituents(risk_score, ids_by_dataset))
        progress.log(f"computed morphology predictions {name} slides={len(ids)}")


def _tag_constituents(frame: pd.DataFrame, ids_by_dataset: dict[str, list[str]]) -> pd.DataFrame:
    return pd.concat(
        [tag_dataset(frame[frame["image_id"].isin(ids)], name) for name, ids in ids_by_dataset.items()],
        ignore_index=True,
    )


def _clustering_kwargs(params: dict[str, Any]) -> dict[str, Any]:
    return {k: params[k] for k in CLUSTERING_KEYS if k not in ("cluster_fit_mode", "filter")}


def _embedding_path(store: ArtifactStore, ds: ResolvedDataset, fold: int | None, image_id: str) -> Path:
    path = store.path("aligned_patch_embeddings", fold=fold, image_id=image_id)
    if not path.exists():
        raise FileNotFoundError(f"Missing aligned_patch_embeddings for slide {image_id!r} (fold={fold}) in {ds.name}")
    if not store.exists("patch_attention", fold=fold, image_id=image_id):
        raise FileNotFoundError(f"Missing patch_attention for slide {image_id!r} (fold={fold}) in {ds.name}")
    return path


def _changed_settings(
    store: ArtifactStore,
    artifact: str,
    fold: int | None,
    params: dict[str, Any],
    resolved: Sequence[ResolvedDataset],
    keys: Sequence[str],
) -> list[str] | None:
    """``None`` when no saved model exists, else the settings in ``keys`` that differ from the saved ones."""
    if not store.output_exists(artifact, fold=fold):
        return None
    path = store.output_path(artifact, fold=fold)
    assert path is not None
    saved = (yaml.safe_load((path / "config.yaml").read_text()) or {}).get("fit", {}).get("morphology", {})
    cohort = yaml.safe_load((path / "cohort.yaml").read_text()) or {}
    saved = {**saved, "filter": cohort.get("filter")}
    requested = {**params, "filter": resolved[0].where}
    return [k for k in dict.fromkeys(keys) if saved.get(k) != requested.get(k)]


def _read_saved(store: ArtifactStore, artifact: str, fold: int | None) -> Any:
    """Load a bundle from where this run saves models (it may not be a configured input)."""
    path = store.output_path(artifact, fold=fold)
    assert path is not None
    return load_bundle(path)


def _mismatch_message(what: str, changed: list[str]) -> str:
    return (
        f"Saved {what} was fit with different settings ({', '.join(changed)}). "
        "Pass --overwrite to refit, or use another output directory."
    )


def _stack_attention(store: ArtifactStore, fold: int | None, ids: list[str], progress: Progress) -> pd.DataFrame:
    frames = [
        store.read("patch_attention", fold=fold, image_id=i).assign(image_id=i)
        for i in progress.timed(ids, f"reading attention fold={fold}")
    ]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
