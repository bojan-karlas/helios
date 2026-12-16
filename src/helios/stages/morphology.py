"""Stages: patch morphology analysis (``helios fit/predict morphology``).

``fit morphology`` clusters tiles from the MIL aligned patch embeddings and
attention, then fits one cluster-presence risk model per fold. With
``cluster_fit_mode="pooled"`` one clustering is fit over the training cohort's
filtered slides from all fold models' embeddings concatenated, and shared by
every fold; with ``"foldwise"`` each fold fits its own clustering from its own
embeddings and training slides. With ``"consensus"`` each fold model's
embeddings are clustered separately over the same slides and selected tiles as
the pooled fit (checkpointed under the shared clustering), and the fold
clusterings are combined into one shared consensus clustering.
``predict morphology`` assigns clusters, scores cluster presence, and produces
the morphology risk score, reducing the fold models internally.
"""
from __future__ import annotations

import hashlib
import json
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
    selected_tiles,
    train_morphology,
    train_risk_model,
)
from helios.components.morphology_consensus import (
    CONSENSUS_METHODS,
    TILE_KEY,
    ConsensusMethod,
    FoldClusteringCheckpoint,
    MorphologyConsensusClustering,
    assign_fold_clusters,
    fit_consensus_clustering,
)
from helios.data.bundle import MANIFEST_NAME, MODEL_NAME, load_bundle
from helios.data.cohort import ResolvedDataset
from helios.data.io import ArtifactStore, write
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
from helios.utils.digests import sha256_file

# -- configurable defaults (source of truth for configs/default.yaml) ----------
ClusterFitMode = Literal["pooled", "foldwise", "consensus"]
CLUSTER_FIT_MODES: tuple[str, ...] = ("pooled", "foldwise", "consensus")
DEFAULT_CLUSTER_FIT_MODE: str = "pooled"
DEFAULT_CONSENSUS_METHOD: str = "kmeans"
#: ``0`` takes the median cluster count of the fold clusterings.
DEFAULT_CONSENSUS_KMEANS_K: int = 0
DEFAULT_CONSENSUS_KMEANS_N_INIT: int = 10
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
#: Settings that define one fold's clustering in consensus mode.
FOLD_CLUSTERING_KEYS: tuple[str, ...] = tuple(k for k in CLUSTERING_KEYS if k != "cluster_fit_mode")
#: Settings that, in consensus mode only, also define the shared clustering.
CONSENSUS_KEYS: tuple[str, ...] = ("consensus_method", "consensus_kmeans_k", "consensus_kmeans_n_init")
#: Settings that define a per-fold risk model (on top of its clustering).
RISK_KEYS: tuple[str, ...] = ("target", "significance_alpha", "estimator", "seed")
#: Manifest provenance keys recording which saved bundles a model was fit from.
FOLD_CLUSTERINGS_PROVENANCE = "fold_clusterings"
CLUSTERING_PROVENANCE = "clustering"
EMBEDDINGS_PROVENANCE = "embedding_inputs"


def fit_morphology(
    *,
    datasets: DatasetArgs,
    dirs: StorageDirs | None = None,
    parallel: ParallelConfig | None = None,
    cluster_fit_mode: ClusterFitMode = DEFAULT_CLUSTER_FIT_MODE,  # type: ignore[assignment]
    consensus_method: ConsensusMethod = DEFAULT_CONSENSUS_METHOD,  # type: ignore[assignment]
    consensus_kmeans_k: int = DEFAULT_CONSENSUS_KMEANS_K,
    consensus_kmeans_n_init: int = DEFAULT_CONSENSUS_KMEANS_N_INIT,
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

    GRAIN CONTRACT: one fold per work unit (plus one unit for the shared
    clustering, before the folds; consensus first fits one fold clustering per
    unit). Requires per-fold ``aligned_patch_embeddings`` + ``patch_attention``
    (from ``predict mil``). Writes ``model_morphology_clustering`` (pooled and
    consensus), ``model_morphology_base_clustering`` (consensus) and
    ``model_morphology``, keyed by fold. The cohort filter (``--filter``) selects
    the slides that define the clustering and train the risk models. The
    ``consensus_*`` settings apply to consensus mode only; ``consensus_kmeans_k``
    is the number of consensus clusters, or ``0`` for the median of the fold
    clusterings' cluster counts.

    Saved models whose settings match are skipped; a mismatch is an error
    unless ``overwrite``, which refits the risk models and refits a clustering
    only when its own settings or embedding inputs changed. A saved fold
    clustering whose labelled tiles differ from the current selection is
    reassigned, not refit. Risk models whose recorded inputs changed are refit.
    """
    if cluster_fit_mode not in CLUSTER_FIT_MODES:
        raise ValueError(f"cluster_fit_mode must be one of {list(CLUSTER_FIT_MODES)}, got {cluster_fit_mode!r}.")
    if consensus_method not in CONSENSUS_METHODS:
        raise ValueError(f"consensus_method must be one of {list(CONSENSUS_METHODS)}, got {consensus_method!r}.")
    if consensus_kmeans_k < 0 or consensus_kmeans_k == 1:
        raise ValueError(f"consensus_kmeans_k must be 0 (automatic) or at least 2, got {consensus_kmeans_k}.")
    if consensus_kmeans_n_init < 1:
        raise ValueError(f"consensus_kmeans_n_init must be positive, got {consensus_kmeans_n_init}.")
    params: dict[str, Any] = {
        "cluster_fit_mode": cluster_fit_mode,
        "consensus_method": consensus_method,
        "consensus_kmeans_k": consensus_kmeans_k,
        "consensus_kmeans_n_init": consensus_kmeans_n_init,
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
    shared = cluster_fit_mode != "foldwise"
    if cluster_fit_mode == "consensus":
        if None in folds or len(folds) < 2:
            raise ValueError("cluster_fit_mode='consensus' needs at least two CV folds of MIL models.")
        run_work_units(
            folds,
            partial(
                _fit_fold_clustering, resolved=resolved, dirs=dirs, folds=folds, params=params,
                overwrite=overwrite,
            ),
            stage="fit morphology fold clustering",
            unit_id=lambda fold: f"fold={fold}",
            progress=progress,
            parallel=parallel,
            num_cpus=1.0,
            num_gpus=gpu_reservation(device, parallel),
        )
    if shared:
        run_work_units(
            ["clustering"],
            partial(
                _fit_consensus_clustering if cluster_fit_mode == "consensus" else _fit_pooled_clustering,
                resolved=resolved, dirs=dirs, folds=folds, params=params, overwrite=overwrite,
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
        num_gpus=0.0 if shared else gpu_reservation(device, parallel),
    )


def _discovery_inputs(
    resolved: list[ResolvedDataset], dirs: StorageDirs | None, folds: list[int | None], progress: Progress,
) -> tuple[dict[str, list[Path]], pd.DataFrame]:
    """Every fold's embedding path per shared-clustering slide, and the fold models' mean attention."""
    paths: dict[str, list[Path]] = {}
    attention: dict[int | None, list[pd.DataFrame]] = {fold: [] for fold in folds}
    for ds in resolved:
        store = cohort_store(ds, dirs)
        ids = sorted({i for fold in folds for i in train_ids(ds, fold, where=ds.where, dirs=dirs)})
        for image_id in progress.timed(ids, f"reading attention {ds.name} folds={len(folds)}"):
            paths[image_id] = [_embedding_path(store, ds, fold, image_id) for fold in folds]
            for fold in folds:
                attention[fold].append(store.read("patch_attention", fold=fold, image_id=image_id).assign(
                    image_id=image_id))
    return paths, mean_attention([pd.concat(attention[fold], ignore_index=True) for fold in folds])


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

    paths, attention = _discovery_inputs(resolved, dirs, folds, ctx.progress)
    ctx.progress.log(f"fitting pooled clustering slides={len(paths)} folds={folds}")
    clustering = fit_clustering(paths, attention, **_clustering_kwargs(params), progress=ctx.progress)
    clustering.embedding_folds = list(folds)
    meta = build_bundle_metadata(
        "morphology", {k: params[k] for k in CLUSTERING_KEYS if k != "filter"}, resolved, dirs, run_id=ctx.run_id,
    )
    out.write("model_morphology_clustering", clustering, metadata=meta)
    ctx.progress.log(f"computed model_morphology_clustering clusters={int(clustering.valid_clusters.sum())}")
    return "completed"


def _fit_fold_clustering(
    fold: int | None,
    ctx: WorkContext,
    *,
    resolved: list[ResolvedDataset],
    dirs: StorageDirs | None,
    folds: list[int | None],
    params: dict[str, Any],
    overwrite: bool,
) -> str:
    """Fit (or reuse) one fold model's clustering of the shared selected tiles, for consensus."""
    artifact = "model_morphology_base_clustering"
    out = cohort_store(resolved[0], dirs)
    changed = _changed_settings(out, artifact, fold, params, resolved, FOLD_CLUSTERING_KEYS)
    if changed and not overwrite:
        raise ValueError(_mismatch_message(f"{artifact} fold={fold}", changed))

    paths, attention = _discovery_inputs(resolved, dirs, folds, ctx.progress)
    fold_paths = {image_id: blocks[folds.index(fold)] for image_id, blocks in paths.items()}
    embedding_digest = _input_digest(fold_paths)
    if changed == []:
        saved: FoldClusteringCheckpoint = _read_saved(out, artifact, fold)
        recorded = _recorded_input(out, artifact, fold, EMBEDDINGS_PROVENANCE)
        if recorded is None:
            path = out.output_path(artifact, fold=fold)
            assert path is not None
            manifest = _manifest(path)
            if not manifest.get("provenance", {}).get("adopted_from"):
                if not overwrite:
                    raise ValueError(f"{artifact} fold={fold} lacks embedding provenance; refit it with --overwrite.")
                changed = ["embedding provenance"]
            else:
                ctx.progress.log(
                    f"fold={fold}: recording the current embeddings for the adopted historical checkpoint; "
                    "changes before adoption cannot be verified."
                )
                manifest["provenance"][EMBEDDINGS_PROVENANCE] = embedding_digest
                manifest["provenance"]["embedding_provenance_origin"] = "adopted_current_inputs"
                write(manifest, path / MANIFEST_NAME, "json")
        elif recorded != embedding_digest:
            if not overwrite:
                raise ValueError(
                    f"{artifact} fold={fold} embedding inputs changed; pass --overwrite to refit the clustering."
                )
            changed = ["embedding inputs"]
    if changed == []:
        expected = selected_tiles(list(paths), attention, params["attention_cutoff"])
        if _same_tiles(saved.assignments, expected):
            ctx.progress.log(f"reusing {artifact} fold={fold} (exists with the same settings and tiles)")
            return "skipped"
        ctx.progress.log(f"reusing the fold={fold} clustering; reassigning its {len(expected):,} selected tiles")
        clustering = saved.clustering
    else:
        ctx.progress.log(f"fitting fold={fold} clustering slides={len(fold_paths)}")
        clustering = fit_clustering(
            {image_id: [path] for image_id, path in fold_paths.items()}, attention,
            **_clustering_kwargs(params), progress=ctx.progress,
        )
        clustering.embedding_folds = [fold]
    assignments = assign_fold_clusters(
        clustering, fold_paths, attention, attention_cutoff=params["attention_cutoff"], device=params["device"],
        progress=ctx.progress,
    )
    meta = build_bundle_metadata(
        "morphology", {k: params[k] for k in FOLD_CLUSTERING_KEYS if k != "filter"}, resolved, dirs, fold=fold,
        run_id=ctx.run_id,
    )
    meta[EMBEDDINGS_PROVENANCE] = embedding_digest
    out.write(artifact, FoldClusteringCheckpoint(clustering=clustering, assignments=assignments), metadata=meta,
              fold=fold)
    ctx.progress.log(f"computed {artifact} fold={fold} clusters={int(clustering.valid_clusters.sum())}")
    return "completed"


def _fit_consensus_clustering(
    _unit: str,
    ctx: WorkContext,
    *,
    resolved: list[ResolvedDataset],
    dirs: StorageDirs | None,
    folds: list[int | None],
    params: dict[str, Any],
    overwrite: bool,
) -> str:
    """Fit (or reuse) the consensus of the saved fold clusterings, shared by every fold."""
    artifact = "model_morphology_clustering"
    out = cohort_store(resolved[0], dirs)
    inputs = {str(fold): _bundle_digest(out, "model_morphology_base_clustering", fold) for fold in folds}
    changed = _changed_settings(out, artifact, None, params, resolved, CLUSTERING_KEYS + CONSENSUS_KEYS)
    if changed == [] and _recorded_input(out, artifact, None, FOLD_CLUSTERINGS_PROVENANCE) == inputs:
        ctx.progress.log(f"reusing {artifact} (exists with the same settings and fold clusterings)")
        return "skipped"
    if changed and not overwrite:
        raise ValueError(_mismatch_message(artifact, changed))

    checkpoints = [_read_saved(out, "model_morphology_base_clustering", fold) for fold in folds]
    paths, attention = _discovery_inputs(resolved, dirs, folds, ctx.progress)
    ctx.progress.log(f"fitting consensus clustering slides={len(paths)} folds={folds}")
    clustering, k = fit_consensus_clustering(
        checkpoints, paths, attention, embedding_folds=list(folds),
        attention_cutoff=params["attention_cutoff"], n_pca=params["n_pca"], pca_fit_sample=params["pca_fit_sample"],
        consensus_method=params["consensus_method"], consensus_kmeans_k=params["consensus_kmeans_k"],
        consensus_kmeans_n_init=params["consensus_kmeans_n_init"], seed=params["seed"], device=params["device"],
        progress=ctx.progress,
    )
    meta = build_bundle_metadata(
        "morphology", {k: params[k] for k in CLUSTERING_KEYS + CONSENSUS_KEYS if k != "filter"}, resolved, dirs,
        run_id=ctx.run_id,
    )
    meta[FOLD_CLUSTERINGS_PROVENANCE] = inputs
    meta["fold_cluster_counts"] = {
        str(fold): int(c.assignments["cluster"].nunique()) for fold, c in zip(folds, checkpoints, strict=True)
    }
    meta["consensus_clusters"] = k
    out.write(artifact, clustering, metadata=meta)
    ctx.progress.log(f"computed {artifact} consensus clusters={k} valid={int(clustering.valid_clusters.sum())}")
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
    mode = params["cluster_fit_mode"]
    shared = mode != "foldwise"
    keys = CLUSTERING_KEYS + (CONSENSUS_KEYS if mode == "consensus" else ()) + RISK_KEYS
    changed = _changed_settings(out, "model_morphology", fold, params, resolved, keys)
    clustering_digest = _bundle_digest(out, "model_morphology_clustering", None) if shared else None
    if changed and not overwrite:
        raise ValueError(_mismatch_message(f"model_morphology fold={fold}", changed))

    paths: dict[str, Path] = {}
    attention: list[pd.DataFrame] = []
    labels: list[pd.DataFrame] = []
    for ds in resolved:
        meta = ds.dataset().image_metadata.set_index("image_id")
        ids = train_ids(ds, fold, where=ds.where, dirs=dirs)
        missing_meta = [i for i in ids if i not in meta.index]
        if missing_meta:
            raise ValueError(f"Missing image_metadata rows for training slides in {ds.name}: {missing_meta[:5]}")
        labels.append(meta.loc[ids].reset_index())
    label_table = pd.concat(labels, ignore_index=True)
    risk_inputs = hashlib.sha256(
        label_table[["image_id", params["target"]]].to_json(orient="split", index=False).encode("utf-8")
    ).hexdigest()
    if changed == [] and not overwrite:
        recorded = _recorded_input(out, "model_morphology", fold, CLUSTERING_PROVENANCE)
        recorded_labels = _recorded_input(out, "model_morphology", fold, "risk_inputs")
        same_clustering = recorded == clustering_digest or (recorded is None and mode != "consensus")
        same_labels = recorded_labels == risk_inputs or (recorded_labels is None and mode != "consensus")
        if same_clustering and same_labels:
            ctx.progress.log(f"skip model_morphology fold={fold} (exists with the same settings and inputs)")
            return "skipped"
        ctx.progress.log(f"the risk model inputs changed; refitting model_morphology fold={fold}")
    if not shared:
        for ds, store in zip(resolved, stores, strict=True):
            ids = train_ids(ds, fold, where=ds.where, dirs=dirs)
            for image_id in ctx.progress.timed(ids, f"reading attention {ds.name} fold={fold}"):
                paths[image_id] = _embedding_path(store, ds, fold, image_id)
                attention.append(store.read("patch_attention", fold=fold, image_id=image_id).assign(
                    image_id=image_id))
    risk_kwargs = {
        "target": params["target"], "significance_alpha": params["significance_alpha"],
        "estimator": params["estimator"], "seed": params["seed"],
    }

    if shared:
        clustering = _read_saved(out, "model_morphology_clustering", None)
        missing = set(label_table["image_id"]) - set(clustering.presence["image_id"])
        if missing:
            raise ValueError(f"Shared clustering lacks {len(missing)} training slides of fold={fold}; refit it.")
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
    if clustering_digest is not None:
        meta_out[CLUSTERING_PROVENANCE] = clustering_digest
    meta_out["risk_inputs"] = risk_inputs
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
        ids_by_dataset = {ds.name: select_image_ids(ds, cohort_store(ds, dirs), image_ids) for ds in constituents}
        ids = [i for group in ids_by_dataset.values() for i in group]

        models = {fold: store.read("model_morphology", fold=fold) for fold in folds}
        pooled = [m.clustering is None for m in models.values()]
        if any(pooled) and not all(pooled):
            raise ValueError(f"{name}: model_morphology folds mix shared and foldwise fits; refit with --overwrite.")
        clustering: MorphologyClustering | MorphologyConsensusClustering | None = None
        if all(pooled):
            clustering = store.read("model_morphology_clustering")
            digest = _manifest(store.path("model_morphology_clustering"))["files"][MODEL_NAME]["sha256"]
            stale = []
            for fold in folds:
                recorded = _manifest(store.path("model_morphology", fold=fold)).get("provenance", {}).get(
                    CLUSTERING_PROVENANCE
                )
                if recorded != digest and (
                    recorded is not None or isinstance(clustering, MorphologyConsensusClustering)
                ):
                    stale.append(fold)
            if stale:
                raise ValueError(
                    f"{name}: model_morphology folds {stale} were fit on another shared clustering; refit them."
                )
        embedding_folds = (
            clustering.embedding_folds if clustering is not None and clustering.embedding_folds is not None else folds
        )
        paths = {
            fold: {i: store.path("aligned_patch_embeddings", fold=fold, image_id=i) for i in ids}
            for fold in embedding_folds
        }
        split_table = read_splits(constituents[0], dirs, progress=progress)
        dependencies = {
            "models": {str(fold): sha256_file(store.path("model_morphology", fold=fold) / MODEL_NAME)
                       for fold in folds},
            "clustering": (
                sha256_file(store.path("model_morphology_clustering") / MODEL_NAME) if clustering is not None else None
            ),
            "embeddings": {str(fold): _input_digest(paths[fold]) for fold in embedding_folds},
            "attention": {
                str(fold): _input_digest({
                    image_id: store.path("patch_attention", fold=fold, image_id=image_id) for image_id in ids
                })
                for fold in embedding_folds
            },
            "image_ids": ids_by_dataset,
            "splits": None if split_table is None else split_table.to_json(orient="split", index=False),
            "attention_cutoff": attention_cutoff,
        }
        risk_path = store.output_path("patch_morphology_risk_score")
        provenance_path = risk_path.parent / "prediction-provenance.json" if risk_path is not None else None
        if not overwrite and store.output_exists("patch_morphology_risk_score"):
            if provenance_path is None or not provenance_path.exists():
                raise ValueError(f"{name}: existing morphology predictions lack provenance; use --overwrite.")
            if json.loads(provenance_path.read_text()) != dependencies:
                raise ValueError(f"{name}: morphology prediction dependencies changed; use --overwrite.")
            if not store.output_exists("patch_morphology_presence") or any(
                not store.output_exists("tile_clusters", image_id=image_id) for image_id in ids
            ):
                raise ValueError(f"{name}: morphology prediction outputs are incomplete; use --overwrite.")
            progress.log(f"skip morphology predictions {name} (dependencies match)")
            continue
        if provenance_path is not None:
            provenance_path.unlink(missing_ok=True)
        attention = {fold: _stack_attention(store, fold, ids, progress) for fold in embedding_folds}
        clusters, presence, risk_score = infer_morphology(
            models, paths, attention, split_table,
            clustering=clustering, attention_cutoff=attention_cutoff, device=device, progress=progress,
        )
        for image_id, group in clusters.groupby("image_id"):
            store.write("tile_clusters", group, image_id=str(image_id))
        store.write("patch_morphology_presence", _tag_constituents(presence, ids_by_dataset))
        store.write("patch_morphology_risk_score", _tag_constituents(risk_score, ids_by_dataset))
        if provenance_path is not None:
            write(dependencies, provenance_path, "json")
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


def _same_tiles(left: pd.DataFrame, right: pd.DataFrame) -> bool:
    """Whether two tables hold the same ``(image_id, tile_id)`` set, in any order."""
    if len(left) != len(right):
        return False
    a = left[TILE_KEY].astype({"image_id": str, "tile_id": "int64"}).sort_values(TILE_KEY, ignore_index=True)
    b = right[TILE_KEY].astype({"image_id": str, "tile_id": "int64"}).sort_values(TILE_KEY, ignore_index=True)
    return a.equals(b)


def _input_digest(paths: dict[str, Path]) -> str:
    """Content identity for image-keyed input files, independent of their locations."""
    digest = hashlib.sha256()
    for image_id, path in sorted(paths.items()):
        before = path.stat()
        content = sha256_file(path)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError(f"Input changed while hashing: {path}")
        digest.update(json.dumps([image_id, content], ensure_ascii=True).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _manifest(bundle_dir: Path) -> dict[str, Any]:
    return json.loads((bundle_dir / MANIFEST_NAME).read_text())


def _bundle_digest(store: ArtifactStore, artifact: str, fold: int | None) -> str:
    """Model digest of a bundle this run saved (or will read back)."""
    path = store.output_path(artifact, fold=fold)
    assert path is not None
    return _manifest(path)["files"][MODEL_NAME]["sha256"]


def _recorded_input(store: ArtifactStore, artifact: str, fold: int | None, key: str) -> Any:
    """The input-bundle record ``key`` in a saved bundle's provenance (``None`` when absent)."""
    if not store.output_exists(artifact, fold=fold):
        return None
    path = store.output_path(artifact, fold=fold)
    assert path is not None
    return _manifest(path).get("provenance", {}).get(key)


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
