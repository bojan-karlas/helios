"""Components: patch morphology analysis.

* :func:`fit_clustering` -- attention-cutoff tile filter, PCA, FAISS k-means
  over-clustering, then Leiden on the micro-centroid kNN graph. Also returns
  the training slides' cluster presence.
* :func:`train_risk_model` -- cluster exclusion (significance test) and the
  cluster-presence risk model, fit on precomputed presence.
* :func:`train_morphology` -- both of the above on one embedding per slide.
* :func:`infer_morphology` -- assign tiles to clusters, score cluster presence,
  and produce the patch-morphology risk score.

A slide's tile embedding can be one model's embedding or several models'
embeddings concatenated (one *block* per model, each L2-normalised separately
so no model dominates). Patch embeddings are per-tile (large), so they are
passed as resolved paths and streamed lazily; attention tables are small and
passed loaded. The owning stages live in :mod:`helios.stages.morphology`.

Ported from the tile-clustering notebooks (``utility.py`` and
``tile_clustering_pipeline.ipynb``), with these choices:

* **Attention filter**: keep the smallest set of tiles whose attention mass
  reaches ``attention_cutoff`` of the slide's total.
* **Resolution**: one Leiden resolution per fit (the notebook swept six).
* **PCA**: exact covariance eigendecomposition (the notebook's cuML PCA
  computes the same) in torch, on CPU or GPU; components are sign-normalised
  so each one's largest-magnitude entry is positive.
* **k-means**: CPU FAISS with a fixed thread count, because the centroids
  depend on the number of threads.
* **Cluster-presence feature**: the plain cosine-weighted, per-slide
  L1-normalised ``presence`` (not the notebook's ``_abovemed``/``_abovep25``
  variants).
* **Risk estimator**: configurable (``estimator``), default ``random_forest``.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import faiss
import h5py
import igraph as ig
import leidenalg as la
import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from scipy.stats import mannwhitneyu
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

from helios.models.base import Model, register_model
from helios.progress import DEFAULT_PROGRESS, Progress

if TYPE_CHECKING:
    from helios.components.morphology_consensus import MorphologyConsensusClustering

#: Outcome column used for cluster-significance testing + the risk model,
#: matching helios.stages.mil's DEFAULT_TARGET.
DEFAULT_TARGET: str = "disease_pfs_recurred_5yfu"

#: Risk estimators available for the cluster-presence model.
MorphologyEstimator = Literal["random_forest", "logreg_l2", "logreg_l1", "elasticnet", "gradient_boosting"]
MORPHOLOGY_ESTIMATORS: tuple[str, ...] = (
    "random_forest",
    "logreg_l2",
    "logreg_l1",
    "elasticnet",
    "gradient_boosting",
)

#: Cap on how many attention-filtered tiles the PCA *fit* sees. The full pooled
#: tile matrix (millions of tiles, up to 12800-dim) is never materialised.
DEFAULT_MAX_PCA_FIT_SAMPLE: int = 200_000


# =================================================================
# Fitted objects
# =================================================================
class MorphologyClustering:
    """One fitted tile clustering, plus the cluster presence of the slides it was fit on."""

    def __init__(
        self,
        *,
        n_blocks: int,
        pca_mean: NDArray[np.float32],
        pca_components: NDArray[np.float32],
        micro_centroids: NDArray[np.float32],
        micro_to_community: NDArray[np.int32],
        cluster_centroids: NDArray[np.float32],
        valid_clusters: NDArray[np.bool_],
        attention_cutoff: float,
        presence: pd.DataFrame,
        embedding_folds: list[int | None] | None = None,
    ) -> None:
        self.n_blocks = n_blocks
        self.pca_mean = pca_mean
        self.pca_components = pca_components
        self.micro_centroids = micro_centroids
        self.micro_to_community = micro_to_community
        self.cluster_centroids = cluster_centroids
        self.valid_clusters = valid_clusters
        self.attention_cutoff = attention_cutoff
        self.presence = presence
        #: Which fold models' embeddings form the blocks, in order (set by the stage).
        self.embedding_folds = embedding_folds

    def assign(
        self,
        embedding_paths: Sequence[Path],
        slide_attention: pd.DataFrame,
        *,
        attention_cutoff: float | None = None,
        device: str = "cpu",
    ) -> tuple[pd.DataFrame, dict[int, float]]:
        """Cluster ONE slide: ``(tile_clusters for all tiles, {cluster: presence})``.

        Presence uses only the attention-cutoff-filtered tiles (``attention_cutoff``
        defaults to the training cutoff).
        """
        cutoff = self.attention_cutoff if attention_cutoff is None else attention_cutoff
        reps = _read_slide(embedding_paths, self.n_blocks)
        slide_attention = slide_attention.sort_values("tile_id")
        if len(slide_attention) != len(reps):
            raise ValueError(f"{embedding_paths[0]}: {len(reps)} embeddings but {len(slide_attention)} attention rows.")
        z = _project(reps, self.pca_mean, self.pca_components, self.n_blocks, device)
        community = self.micro_to_community[_nearest(z, self.micro_centroids)]
        tile_clusters = pd.DataFrame({"tile_id": slide_attention["tile_id"].to_numpy(), "cluster": community})

        keep = _cumulative_attention_mask(slide_attention["attention"].to_numpy(), cutoff=cutoff)
        presence = slide_presence(z[keep], community[keep], self.cluster_centroids, self.valid_clusters)
        return tile_clusters, presence


@register_model("morphology_cluster_presence")
class MorphologyModel(Model):
    """Fitted cluster-presence risk model; ``clustering`` is ``None`` when it is shared and stored separately."""

    def __init__(
        self,
        *,
        feature_cluster_ids: list[int],
        estimator_name: str,
        estimator: Any,
        scaler: StandardScaler | None,
        clustering: MorphologyClustering | None = None,
    ) -> None:
        self.feature_cluster_ids = feature_cluster_ids
        self.estimator_name = estimator_name
        self.estimator = estimator
        self.scaler = scaler
        self.clustering = clustering

    def fit(self, inputs: Any, **params: Any) -> MorphologyModel:
        raise NotImplementedError("Use train_risk_model or train_morphology to construct a fitted MorphologyModel.")

    def predict(self, inputs: Mapping[int, float]) -> float:
        """Risk score from one slide's ``{cluster: presence}``."""
        if not self.feature_cluster_ids:
            return 0.5
        x = np.array([[inputs.get(c, 0.0) for c in self.feature_cluster_ids]], dtype=np.float64)
        if self.scaler is not None:
            x = self.scaler.transform(x)
        return float(self.estimator.predict_proba(x)[0, 1])


# =================================================================
# Fitting
# =================================================================
def fit_clustering(
    embedding_paths: Mapping[str, Sequence[Path]],
    attention: pd.DataFrame,
    *,
    attention_cutoff: float = 0.8,
    n_pca: int = 256,
    pca_fit_sample: int = DEFAULT_MAX_PCA_FIT_SAMPLE,
    k_micro: int = 3000,
    kmeans_niter: int = 25,
    k_neighbors: int = 20,
    resolution: float = 2.0,
    seed: int = 42,
    kmeans_threads: int = 24,
    device: str = "cpu",
    progress: Progress = DEFAULT_PROGRESS,
) -> MorphologyClustering:
    """Fit one clustering over the given slides.

    ``embedding_paths`` maps ``image_id`` to one path per embedding block (the
    same number for every slide). ``attention`` has one row per
    ``(image_id, tile_id)``; it drives the cumulative-attention tile filter.
    """
    blocks, pca_mean, pca_components, reps_pca, tile_meta = fit_projection(
        embedding_paths, attention, attention_cutoff=attention_cutoff, n_pca=n_pca,
        pca_fit_sample=pca_fit_sample, seed=seed, device=device, progress=progress,
    )
    k_eff = max(1, min(k_micro, reps_pca.shape[0]))
    with progress.step(
        f"k-means tiles={len(reps_pca):,} k={k_eff} iterations={kmeans_niter} threads={kmeans_threads}"
    ):
        micro_labels, micro_centroids = _faiss_kmeans_overcluster(
            reps_pca, k=k_eff, seed=seed, niter=kmeans_niter, threads=kmeans_threads
        )
    with progress.step(f"Leiden centroids={k_eff} neighbors={k_neighbors} resolution={resolution}"):
        micro_to_community = _leiden_communities(
            micro_centroids, k_neighbors=k_neighbors, resolution=resolution, seed=seed
        )
    n_clusters = int(micro_to_community.max()) + 1 if len(micro_to_community) else 0
    labels = micro_to_community[micro_labels]
    cluster_centroids, valid = _compute_cluster_centroids(reps_pca, labels, n_clusters)
    tile_meta["cluster"] = labels
    tile_meta["cos_weight"] = _cosine_weight(reps_pca, labels, cluster_centroids, valid)

    return MorphologyClustering(
        n_blocks=blocks,
        pca_mean=pca_mean,
        pca_components=pca_components,
        micro_centroids=micro_centroids,
        micro_to_community=micro_to_community,
        cluster_centroids=cluster_centroids,
        valid_clusters=valid,
        attention_cutoff=attention_cutoff,
        presence=_build_presence_table(tile_meta, n_clusters, valid),
    )


def fit_projection(
    embedding_paths: Mapping[str, Sequence[Path]],
    attention: pd.DataFrame,
    *,
    attention_cutoff: float,
    n_pca: int,
    pca_fit_sample: int,
    seed: int,
    device: str,
    progress: Progress = DEFAULT_PROGRESS,
    precise: bool = False,
) -> tuple[int, NDArray[np.float32], NDArray[np.float32], NDArray[np.float32], pd.DataFrame]:
    """Fit PCA and project the attention-selected tiles, without clustering them.

    Returns ``(n_blocks, pca_mean, pca_components, projected tiles, tile keys)``;
    the tile keys (``image_id``, ``tile_id``) are in the projected rows' order.
    ``precise`` projects with :func:`project_and_assign` instead of float32.
    """
    n_blocks = {len(paths) for paths in embedding_paths.values()}
    if len(n_blocks) != 1:
        raise ValueError(f"Every slide needs the same number of embedding blocks; found {sorted(n_blocks)}.")
    blocks = n_blocks.pop()
    by_image, keep_masks = _selection_masks(list(embedding_paths), attention, attention_cutoff)
    total_kept = sum(int(k.sum()) for k in keep_masks.values())
    if total_kept == 0:
        raise ValueError("No tiles survived the attention-cutoff filter across all slides.")

    # PCA fit on a seeded sample of kept tiles, read slide by slide.
    rng = np.random.default_rng(seed)
    sample = np.sort(rng.choice(total_kept, size=min(pca_fit_sample, total_kept), replace=False))
    progress.log(f"kept tiles={total_kept:,} of slides={len(keep_masks)}; PCA sample={len(sample):,}")
    rows: list[NDArray[np.float32]] = []
    cursor = 0
    for image_id in progress.timed(list(keep_masks), "reading the PCA sample"):
        keep = keep_masks[image_id]
        n = int(keep.sum())
        local = sample[(sample >= cursor) & (sample < cursor + n)] - cursor
        if len(local):
            rows.append(_read_slide(embedding_paths[image_id], blocks)[keep][local])
        cursor += n
    with progress.step(f"PCA fit tiles={len(sample):,} -> {n_pca} dims device={device}"):
        fit_rows = _l2_normalize_blocks(np.concatenate(rows, axis=0), blocks)
        del rows
        pca_mean, pca_components = _fit_pca(fit_rows, n_components=n_pca, device=device)
    del fit_rows

    # Project every kept tile; only the n_pca-dim result is held.
    projected: list[NDArray[np.float32]] = []
    meta: list[pd.DataFrame] = []
    for image_id in progress.timed(list(keep_masks), "projecting kept tiles"):
        keep = keep_masks[image_id]
        reps = _read_slide(embedding_paths[image_id], blocks)[keep]
        if precise:
            projected.append(project_and_assign(reps, pca_mean, pca_components, blocks, device=device)[0])
        else:
            projected.append(_project(reps, pca_mean, pca_components, blocks, device))
        meta.append(pd.DataFrame({"image_id": image_id, "tile_id": by_image[image_id]["tile_id"].to_numpy()[keep]}))
    reps_pca = np.concatenate(projected, axis=0)
    tile_meta = pd.concat(meta, ignore_index=True)

    return blocks, pca_mean, pca_components, reps_pca, tile_meta


def train_risk_model(
    presence: pd.DataFrame,
    labels: pd.DataFrame,
    *,
    target: str = DEFAULT_TARGET,
    significance_alpha: float = 0.05,
    estimator: MorphologyEstimator = "random_forest",
    seed: int = 42,
    clustering: MorphologyClustering | None = None,
) -> MorphologyModel:
    """Fit cluster exclusion + the presence risk model on the slides in ``labels``.

    ``presence`` has one row per image (``cluster_<c>_presence`` columns);
    ``labels`` holds ``image_id`` and ``target`` for the training slides.
    """
    if estimator not in MORPHOLOGY_ESTIMATORS:
        raise ValueError(f"Unknown estimator {estimator!r}. Available: {list(MORPHOLOGY_ESTIMATORS)}.")
    y_by_image = labels.set_index("image_id")[target]
    table = presence[presence["image_id"].isin(y_by_image.index)].copy()
    table[target] = table["image_id"].map(y_by_image)
    table = table.dropna(subset=[target])
    table[target] = table[target].astype(int)

    cluster_ids = sorted(int(col.split("_")[1]) for col in table.columns if col.endswith("_presence"))
    valid = np.zeros(max(cluster_ids, default=-1) + 1, dtype=bool)
    valid[cluster_ids] = True
    feature_cluster_ids = sorted(_significant_clusters(table, valid, target=target, alpha=significance_alpha))

    est, needs_scaling = _make_estimator(estimator, seed=seed)
    scaler: StandardScaler | None = None
    x = table[[f"cluster_{c}_presence" for c in feature_cluster_ids]].to_numpy(dtype=np.float64)
    y = table[target].to_numpy(dtype=int)
    if needs_scaling:
        scaler = StandardScaler().fit(x)
        x = scaler.transform(x)
    est.fit(x, y)
    return MorphologyModel(
        feature_cluster_ids=feature_cluster_ids, estimator_name=estimator, estimator=est, scaler=scaler,
        clustering=clustering,
    )


def train_morphology(
    patch_embedding_paths: dict[str, Path],
    attention: pd.DataFrame,
    labels: pd.DataFrame,
    *,
    target: str = DEFAULT_TARGET,
    attention_cutoff: float = 0.8,
    n_pca: int = 256,
    pca_fit_sample: int = DEFAULT_MAX_PCA_FIT_SAMPLE,
    k_micro: int = 3000,
    kmeans_niter: int = 25,
    k_neighbors: int = 20,
    resolution: float = 2.0,
    significance_alpha: float = 0.05,
    estimator: MorphologyEstimator = "random_forest",
    seed: int = 42,
    kmeans_threads: int = 24,
    device: str = "cpu",
    progress: Progress = DEFAULT_PROGRESS,
) -> MorphologyModel:
    """Fit a clustering and its risk model on one embedding per slide (one fold)."""
    clustering = fit_clustering(
        {image_id: [path] for image_id, path in patch_embedding_paths.items()}, attention,
        attention_cutoff=attention_cutoff, n_pca=n_pca, pca_fit_sample=pca_fit_sample, k_micro=k_micro,
        kmeans_niter=kmeans_niter, k_neighbors=k_neighbors, resolution=resolution, seed=seed,
        kmeans_threads=kmeans_threads, device=device, progress=progress,
    )
    return train_risk_model(
        clustering.presence, labels, target=target, significance_alpha=significance_alpha, estimator=estimator,
        seed=seed, clustering=clustering,
    )


# =================================================================
# Inference
# =================================================================
def infer_morphology(
    models: dict[int | None, Model],
    patch_embedding_paths: dict[int | None, dict[str, Path]],
    attention: dict[int | None, pd.DataFrame],
    splits: pd.DataFrame | None,
    *,
    clustering: MorphologyClustering | MorphologyConsensusClustering | None = None,
    attention_cutoff: float | None = None,
    device: str = "cpu",
    progress: Progress = DEFAULT_PROGRESS,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Assign clusters, score cluster presence, and produce morphology risk.

    Inputs are keyed by fold (each fold's risk model, that fold's per-image
    patch-embedding paths and attention). ``attention_cutoff`` overrides the
    training cutoff for presence.

    * With a shared ``clustering`` (pooled or consensus), each slide is clustered once from
      the concatenated ``clustering.embedding_folds`` embeddings and the fold
      models' mean attention, so ``tile_clusters`` and presence are fold-free
      and comparable across slides; each fold model scores that presence.
    * Without one (foldwise), every fold model uses its own clustering, and
      ``tile_clusters`` / presence take the image's test-fold assignment on a
      CV cohort (the first fold's on deploy).

    The risk score takes the test-fold score on a CV cohort and the fold mean
    on deploy, with a ``fold`` provenance column.
    """
    folds = sorted(models.keys(), key=lambda f: (f is None, f))
    if not folds:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(columns=["image_id", "risk_score", "fold"])
    image_ids = sorted(next(iter(patch_embedding_paths.values())).keys())
    risk_rows: list[dict[str, object]] = []

    if clustering is not None:
        block_folds = clustering.embedding_folds if clustering.embedding_folds is not None else folds
        slide_attention = _attention_by_image(mean_attention([attention[f] for f in block_folds]))
        clusters, presence_rows = [], []
        for image_id in progress.timed(image_ids, "clustering slides"):
            paths = [patch_embedding_paths[f][image_id] for f in block_folds]
            tile_clusters, presence = clustering.assign(
                paths, slide_attention[image_id], attention_cutoff=attention_cutoff, device=device
            )
            clusters.append(tile_clusters.assign(image_id=image_id))
            presence_rows.append({"image_id": image_id, **_presence_columns(presence)})
            risk_rows.extend(
                {"image_id": image_id, "risk_score": models[f].predict(presence), "fold": f} for f in folds
            )
        tile_clusters_out = pd.concat(clusters, ignore_index=True) if clusters else pd.DataFrame()
        return tile_clusters_out, pd.DataFrame(presence_rows), _reduce_risk(pd.DataFrame(risk_rows), splits)

    clusters_per_fold: dict[int | None, pd.DataFrame] = {}
    presence_per_fold: dict[int | None, pd.DataFrame] = {}
    for fold in folds:
        model = models[fold]
        assert isinstance(model, MorphologyModel) and model.clustering is not None
        by_image = _attention_by_image(attention[fold])
        fold_clusters, fold_presence = [], []
        for image_id in progress.timed(image_ids, f"clustering slides fold={fold}"):
            path = patch_embedding_paths[fold].get(image_id)
            if path is None:
                continue
            tile_clusters, presence = model.clustering.assign(
                [path], by_image[image_id], attention_cutoff=attention_cutoff, device=device
            )
            fold_clusters.append(tile_clusters.assign(image_id=image_id))
            fold_presence.append({"image_id": image_id, **_presence_columns(presence)})
            risk_rows.append({"image_id": image_id, "risk_score": model.predict(presence), "fold": fold})
        clusters_per_fold[fold] = pd.concat(fold_clusters, ignore_index=True) if fold_clusters else pd.DataFrame()
        presence_per_fold[fold] = pd.DataFrame(fold_presence)

    canonical_fold = _oof_fold_map(image_ids, splits) if splits is not None else None
    tile_clusters_out = _select_canonical(clusters_per_fold, image_ids, canonical_fold, id_col="image_id")
    presence_out = _select_canonical(presence_per_fold, image_ids, canonical_fold, id_col="image_id")
    return tile_clusters_out, presence_out, _reduce_risk(pd.DataFrame(risk_rows), splits)


# =================================================================
# Internal helpers
# =================================================================
def selected_tiles(image_ids: Sequence[str], attention: pd.DataFrame, cutoff: float) -> pd.DataFrame:
    """``(image_id, tile_id)`` of the attention-selected tiles, in fitting order."""
    by_image, keep_masks = _selection_masks(image_ids, attention, cutoff)
    frames = [
        pd.DataFrame({"image_id": image_id, "tile_id": by_image[image_id]["tile_id"].to_numpy()[keep]})
        for image_id, keep in keep_masks.items()
    ]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["image_id", "tile_id"])


def _selection_masks(
    image_ids: Sequence[str], attention: pd.DataFrame, cutoff: float
) -> tuple[dict[str, pd.DataFrame], dict[str, NDArray[np.bool_]]]:
    """Per-image attention tables and the cumulative-attention masks of images with selected tiles."""
    by_image = _attention_by_image(attention)
    keep_masks: dict[str, NDArray[np.bool_]] = {}
    for image_id in image_ids:
        slide = by_image.get(image_id)
        if slide is None or slide.empty:
            continue
        keep = _cumulative_attention_mask(slide["attention"].to_numpy(), cutoff=cutoff)
        if keep.any():
            keep_masks[image_id] = keep
    return by_image, keep_masks


def slide_presence(
    z: NDArray[np.float32],
    clusters: NDArray[np.int32],
    cluster_centroids: NDArray[np.float32],
    valid: NDArray[np.bool_],
) -> dict[int, float]:
    """One slide's ``{cluster: presence}`` from its selected tiles' projections and clusters."""
    cos_weight = _cosine_weight(z, clusters, cluster_centroids, valid)
    tile_meta = pd.DataFrame({"image_id": "_single", "cluster": clusters, "cos_weight": cos_weight})
    presence_df = _build_presence_table(tile_meta, len(valid), valid)
    return {
        int(c): float(presence_df.loc[0, f"cluster_{c}_presence"]) if len(presence_df) else 0.0
        for c in np.where(valid)[0]
    }


def _presence_columns(presence: Mapping[int, float]) -> dict[str, float]:
    return {f"cluster_{c}_presence": v for c, v in presence.items()}


def _attention_by_image(attention: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """One tile_id-sorted attention table per image (grouped once, not filtered per slide)."""
    if attention.empty:
        return {}
    return {str(i): g.sort_values("tile_id") for i, g in attention.groupby("image_id", sort=False)}


def mean_attention(tables: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """Per-tile attention averaged over fold models; every model must cover the same tiles."""
    stacked = pd.concat(tables, ignore_index=True)
    counts = stacked.groupby(["image_id", "tile_id"]).size()
    if (counts != len(tables)).any():
        raise ValueError("Fold models' attention tables cover different tiles.")
    return stacked.groupby(["image_id", "tile_id"], as_index=False, sort=False)["attention"].mean()


def _read_patch_embeddings(path: Path) -> NDArray[np.float32]:
    with h5py.File(path, "r") as h:
        return np.asarray(h["embeddings"][()], dtype=np.float32)


def _read_slide(paths: Sequence[Path], n_blocks: int) -> NDArray[np.float32]:
    """One slide's tile embedding: the blocks side by side, in ``paths`` order."""
    if len(paths) != n_blocks:
        raise ValueError(f"Expected {n_blocks} embedding blocks, got {len(paths)}.")
    blocks = [_read_patch_embeddings(p) for p in paths]
    if len({len(b) for b in blocks}) != 1:
        raise ValueError(f"Embedding blocks have different tile counts: {[str(p) for p in paths]}.")
    return blocks[0] if n_blocks == 1 else np.concatenate(blocks, axis=1)


def _cumulative_attention_mask(attention: NDArray[np.float64], cutoff: float) -> NDArray[np.bool_]:
    """Keep the smallest set of tiles whose attention mass reaches ``cutoff``."""
    total = attention.sum()
    if total <= 0:
        return np.ones(len(attention), dtype=bool)
    order = np.argsort(attention)[::-1]
    cumulative = np.cumsum(attention[order]) / total
    n_keep = min(int(np.searchsorted(cumulative, cutoff)) + 1, len(attention))
    mask = np.zeros(len(attention), dtype=bool)
    mask[order[:n_keep]] = True
    return mask


def _l2_normalize(x: NDArray[np.float32], eps: float = 1e-12) -> NDArray[np.float32]:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, eps)


def _l2_normalize_blocks(x: NDArray[np.float32], n_blocks: int) -> NDArray[np.float32]:
    """L2-normalise each of the ``n_blocks`` equal-width column blocks separately."""
    n, d = x.shape
    blocks = x.reshape(n, n_blocks, d // n_blocks)
    norms = np.linalg.norm(blocks, axis=2, keepdims=True)
    return (blocks / np.maximum(norms, 1e-12)).reshape(n, d).astype(np.float32)


def _resolve_device(device: str) -> torch.device:
    if device.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device)


def _fit_pca(
    x: NDArray[np.float32], *, n_components: int, device: str
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Exact PCA by covariance eigendecomposition (float64): ``(mean, components [k, d])``."""
    k = min(n_components, x.shape[0], x.shape[1])
    t = torch.from_numpy(x).to(_resolve_device(device), torch.float64)
    mean = t.mean(dim=0)
    t -= mean
    cov = t.T @ t / max(t.shape[0] - 1, 1)
    del t
    _, vectors = torch.linalg.eigh(cov)
    components = vectors[:, -k:].flip(1).T
    # Deterministic sign: each component's largest-magnitude entry is positive.
    pivot = components.abs().argmax(dim=1)
    components *= torch.sign(components[torch.arange(k, device=components.device), pivot]).unsqueeze(1)
    return mean.float().cpu().numpy(), components.float().cpu().numpy()


def _project(
    reps: NDArray[np.float32],
    pca_mean: NDArray[np.float32],
    pca_components: NDArray[np.float32],
    n_blocks: int,
    device: str,
) -> NDArray[np.float32]:
    """Block-normalise, project to PCA space, and L2-normalise (dot product = cosine)."""
    dev = _resolve_device(device)
    x = torch.from_numpy(np.ascontiguousarray(reps, dtype=np.float32)).to(dev)
    n, d = x.shape
    x = torch.nn.functional.normalize(x.reshape(n, n_blocks, d // n_blocks), dim=2, eps=1e-12).reshape(n, d)
    mean = torch.from_numpy(pca_mean).to(dev)
    components = torch.from_numpy(pca_components).to(dev)
    z = torch.nn.functional.normalize((x - mean) @ components.T, dim=1, eps=1e-12)
    return z.cpu().numpy()


def project_and_assign(
    reps: NDArray[np.float32],
    pca_mean: NDArray[np.float32],
    pca_components: NDArray[np.float32],
    n_blocks: int,
    centroids: NDArray[np.float32] | None = None,
    *,
    device: str = "cpu",
    batch_size: int = 2048,
) -> tuple[NDArray[np.float32], NDArray[np.int32] | None]:
    """Float64 :func:`_project` plus an exhaustive nearest-centroid search.

    Unlike float32 FAISS, the winner does not depend on batch size, tile order,
    or thread count: scores within a conservative float64 dot-product roundoff
    bound of the best are ties, and ties go to the smallest centroid ID. Returns
    ``(float32 projections, labels or None when no centroids are given)``.
    """
    if reps.ndim != 2 or reps.shape[1] % n_blocks:
        raise ValueError(f"Embedding shape {reps.shape} does not split into {n_blocks} blocks.")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    if not np.isfinite(reps).all():
        raise ValueError("Embeddings contain non-finite values.")
    dev = _resolve_device(device)
    mean = torch.as_tensor(np.ascontiguousarray(pca_mean), dtype=torch.float64, device=dev)
    components = torch.as_tensor(np.ascontiguousarray(pca_components), dtype=torch.float64, device=dev)
    if mean.shape != (reps.shape[1],) or components.shape[1] != reps.shape[1]:
        raise ValueError("Embedding and fitted projection dimensions differ.")
    centers = None
    if centroids is not None:
        centers = torch.as_tensor(np.ascontiguousarray(centroids), dtype=torch.float64, device=dev)
        if centers.shape[1] != components.shape[0] or not torch.isfinite(centers).all():
            raise ValueError("Centroids are non-finite or do not match the projection dimension.")
        scale = float(torch.linalg.vector_norm(centers, dim=1).max())
        tie_bound = 8 * centers.shape[1] * float(np.finfo(np.float64).eps) * scale
    projected = np.empty((len(reps), components.shape[0]), dtype=np.float32)
    labels = np.empty(len(reps), dtype=np.int32) if centers is not None else None
    for start in range(0, len(reps), batch_size):
        stop = min(start + batch_size, len(reps))
        x = torch.as_tensor(np.ascontiguousarray(reps[start:stop]), dtype=torch.float64, device=dev)
        x = torch.nn.functional.normalize(x.reshape(len(x), n_blocks, -1), dim=2, eps=1e-12).reshape(len(x), -1)
        z = torch.nn.functional.normalize((x - mean) @ components.T, dim=1, eps=1e-12)
        if centers is not None and labels is not None:
            scores = z @ centers.T
            tied = scores >= scores.max(dim=1, keepdim=True).values - tie_bound
            labels[start:stop] = tied.to(torch.int32).argmax(dim=1).cpu().numpy()
        projected[start:stop] = z.cpu().numpy()
    return projected, labels


def _nearest(z: NDArray[np.float32], centroids: NDArray[np.float32]) -> NDArray[np.int32]:
    index = faiss.IndexFlatIP(centroids.shape[1])
    index.add(np.ascontiguousarray(centroids, dtype=np.float32))
    _, idx = index.search(np.ascontiguousarray(z), 1)
    return idx[:, 0].astype(np.int32)


def _faiss_kmeans_overcluster(
    reps_pca: NDArray[np.float32], *, k: int, seed: int, niter: int = 25, threads: int = 24
) -> tuple[NDArray[np.int32], NDArray[np.float32]]:
    previous = faiss.omp_get_max_threads()
    faiss.omp_set_num_threads(threads)
    try:
        kmeans = faiss.Kmeans(
            d=reps_pca.shape[1], k=k, niter=niter, seed=seed, gpu=False, spherical=True, verbose=False
        )
        kmeans.train(np.ascontiguousarray(reps_pca))
        centroids = _l2_normalize(kmeans.centroids.astype(np.float32))
        return _nearest(reps_pca, centroids), centroids
    finally:
        faiss.omp_set_num_threads(previous)


def _build_knn_graph(centroids: NDArray[np.float32], *, k_neighbors: int) -> ig.Graph:
    n, d = centroids.shape
    k = max(1, min(k_neighbors, n - 1))
    index = faiss.IndexFlatIP(d)
    index.add(np.ascontiguousarray(centroids))
    sims, nbrs = index.search(np.ascontiguousarray(centroids), k + 1)
    sims, nbrs = sims[:, 1:], nbrs[:, 1:]  # drop self-loop

    edges, weights, seen = [], [], set()
    for i in range(n):
        for j, s in zip(nbrs[i], sims[i], strict=True):
            if j < 0 or j == i:
                continue
            a, b = (i, int(j)) if i < j else (int(j), i)
            if (a, b) in seen:
                continue
            seen.add((a, b))
            edges.append((a, b))
            weights.append(float(max(s, 1e-6)))

    graph = ig.Graph(n=n, edges=edges, directed=False)
    graph.es["weight"] = weights
    return graph


def _leiden_communities(
    centroids: NDArray[np.float32], *, k_neighbors: int, resolution: float, seed: int
) -> NDArray[np.int32]:
    n = centroids.shape[0]
    if n <= 1:
        return np.zeros(n, dtype=np.int32)
    graph = _build_knn_graph(centroids, k_neighbors=k_neighbors)
    partition = la.find_partition(
        graph, la.RBConfigurationVertexPartition, weights=graph.es["weight"], resolution_parameter=resolution, seed=seed
    )
    return np.array(partition.membership, dtype=np.int32)


def _compute_cluster_centroids(
    reps_pca: NDArray[np.float32], cluster_labels: NDArray[np.int32], n_clusters: int
) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
    d = reps_pca.shape[1] if reps_pca.ndim == 2 else 0
    centroids = np.zeros((n_clusters, d), dtype=np.float32)
    valid = np.zeros(n_clusters, dtype=bool)
    for c in range(n_clusters):
        mask = cluster_labels == c
        if not mask.any():
            continue
        mean_vec = reps_pca[mask].mean(axis=0)
        norm = float(np.linalg.norm(mean_vec))
        if norm > 1e-12:
            centroids[c] = mean_vec / norm
            valid[c] = True
    return centroids, valid


def _cosine_weight(
    reps_pca: NDArray[np.float32],
    cluster_labels: NDArray[np.int32],
    cluster_centroids: NDArray[np.float32],
    valid: NDArray[np.bool_],
) -> NDArray[np.float32]:
    """Per-tile cosine similarity to its OWN cluster's centroid, rescaled to [0, 1]."""
    n = len(cluster_labels)
    weight = np.zeros(n, dtype=np.float32)
    valid_tile = (cluster_labels >= 0) & valid[np.clip(cluster_labels, 0, None)]
    idx = np.where(valid_tile)[0]
    if len(idx) == 0:
        return weight
    cos = np.einsum(
        "ij,ij->i", reps_pca[idx].astype(np.float64), cluster_centroids[cluster_labels[idx]].astype(np.float64)
    )
    weight[idx] = ((cos + 1.0) / 2.0).astype(np.float32)
    return weight


def _build_presence_table(tile_meta: pd.DataFrame, n_clusters: int, valid: NDArray[np.bool_]) -> pd.DataFrame:
    """Per-slide, cosine-weighted, L1-normalized cluster presence (one row per image_id)."""
    slide_ids = tile_meta["image_id"].unique()
    s_row = {s: i for i, s in enumerate(slide_ids)}
    row_per_tile = tile_meta["image_id"].map(s_row).to_numpy()
    n_slides = len(slide_ids)

    clusters = tile_meta["cluster"].to_numpy()
    weights = tile_meta["cos_weight"].to_numpy()
    w = np.zeros((n_slides, max(n_clusters, 1)), dtype=np.float64)
    m = clusters >= 0
    if m.any():
        np.add.at(w, (row_per_tile[m], clusters[m]), weights[m])

    row_denom = np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
    w_norm = w / row_denom

    out = pd.DataFrame({"image_id": slide_ids})
    for c in range(n_clusters):
        if valid[c]:
            out[f"cluster_{c}_presence"] = w_norm[:, c]
    return out


def _significant_clusters(presence: pd.DataFrame, valid: NDArray[np.bool_], *, target: str, alpha: float) -> set[int]:
    """Mann-Whitney U per cluster (target=1 vs target=0), BH-corrected."""
    neg = presence[presence[target] == 0]
    pos = presence[presence[target] == 1]
    if len(neg) == 0 or len(pos) == 0:
        return set(np.where(valid)[0].tolist())

    cluster_ids, p_values = [], []
    for c in np.where(valid)[0]:
        col = f"cluster_{c}_presence"
        if col not in presence.columns:
            continue
        x0, x1 = neg[col].to_numpy(), pos[col].to_numpy()
        if x0.std() == 0 and x1.std() == 0:
            continue
        _, p = mannwhitneyu(x1, x0, alternative="two-sided")
        cluster_ids.append(int(c))
        p_values.append(float(p))

    if not p_values:
        return set(np.where(valid)[0].tolist())

    _, p_adj, _, _ = multipletests(p_values, method="fdr_bh")
    significant = {c for c, p in zip(cluster_ids, p_adj, strict=True) if p < alpha}
    return significant if significant else set(np.where(valid)[0].tolist())


def _make_estimator(name: str, *, seed: int) -> tuple[Any, bool]:
    """Return ``(estimator, needs_scaling)``."""
    if name == "logreg_l2":
        return (
            LogisticRegression(penalty="l2", solver="lbfgs", max_iter=5000, class_weight="balanced", random_state=seed),
            True,
        )
    if name == "logreg_l1":
        return (
            LogisticRegression(
                penalty="l1", solver="liblinear", max_iter=5000, class_weight="balanced", random_state=seed
            ),
            True,
        )
    if name == "elasticnet":
        return (
            LogisticRegression(
                penalty="elasticnet",
                l1_ratio=0.5,
                solver="saga",
                max_iter=10000,
                class_weight="balanced",
                random_state=seed,
            ),
            True,
        )
    if name == "random_forest":
        return (
            RandomForestClassifier(
                n_estimators=500,
                min_samples_leaf=5,
                max_features="sqrt",
                class_weight="balanced",
                n_jobs=-1,
                random_state=seed,
            ),
            False,
        )
    if name == "gradient_boosting":
        return (
            GradientBoostingClassifier(
                n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=seed
            ),
            False,
        )
    raise ValueError(f"Unknown estimator {name!r}. Available: {list(MORPHOLOGY_ESTIMATORS)}.")


def _reduce_risk(risk_df: pd.DataFrame, splits: pd.DataFrame | None) -> pd.DataFrame:
    if risk_df.empty:
        return pd.DataFrame(columns=["image_id", "risk_score", "fold"])
    if splits is None:
        reduced = risk_df.groupby("image_id", as_index=False)["risk_score"].mean()
        reduced["fold"] = None
        return reduced
    test_rows = splits.loc[splits["split"] == "test", ["image_id", "fold"]]
    reduced = test_rows.merge(risk_df, on=["image_id", "fold"], how="left")
    return reduced[["image_id", "risk_score", "fold"]]


def _oof_fold_map(image_ids: list[str], splits: pd.DataFrame) -> dict[str, int]:
    test_rows = splits.loc[splits["split"] == "test", ["image_id", "fold"]]
    return dict(zip(test_rows["image_id"], test_rows["fold"], strict=False))


def _select_canonical(
    per_fold: dict[int | None, pd.DataFrame],
    image_ids: list[str],
    canonical_fold: dict[str, int] | None,
    *,
    id_col: str,
) -> pd.DataFrame:
    """Pick one fold's rows per image: OOF test-fold (CV) / first fold (deploy)."""
    if not per_fold:
        return pd.DataFrame()
    first_fold = next(iter(per_fold))
    if canonical_fold is None:
        return per_fold[first_fold]

    parts = []
    for image_id in image_ids:
        fold = canonical_fold.get(image_id, first_fold)
        frame = per_fold.get(fold, per_fold[first_fold])
        parts.append(frame[frame[id_col] == image_id])
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
