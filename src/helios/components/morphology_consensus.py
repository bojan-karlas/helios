"""Components: consensus tile clustering over fold-specific clusterings.

Each embedding fold is clustered on its own (PCA, FAISS k-means, Leiden, as in
:func:`helios.components.morphology.fit_clustering`) over one shared set of
attention-selected tiles, so every tile has one cluster label per fold. The
labels are one-hot encoded per fold and combined by frequency-weighted
Euclidean k-means over the distinct label patterns. Presence weights use the
cosine similarity to each consensus cluster's centroid in a PCA space fit on
the fold embeddings concatenated, as for the pooled clustering.

Fold and pooled assignments use :func:`~helios.components.morphology.project_and_assign`,
so a tile gets the same labels at fit and inference time regardless of which
other tiles are assigned with it.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy import sparse
from sklearn.cluster import KMeans

from helios.components.morphology import (
    MorphologyClustering,
    _build_presence_table,
    _compute_cluster_centroids,
    _cosine_weight,
    _cumulative_attention_mask,
    _read_patch_embeddings,
    _read_slide,
    _selection_masks,
    fit_projection,
    project_and_assign,
    slide_presence,
)
from helios.progress import DEFAULT_PROGRESS, Progress

ConsensusMethod = Literal["kmeans"]
CONSENSUS_METHODS: tuple[str, ...] = ("kmeans",)
TILE_KEY: list[str] = ["image_id", "tile_id"]


class FoldClusteringCheckpoint:
    """One embedding fold's clustering plus its labels for the shared selected training tiles."""

    def __init__(self, *, clustering: MorphologyClustering, assignments: pd.DataFrame) -> None:
        self.clustering = clustering
        #: ``image_id``, ``tile_id``, ``micro`` and ``cluster``, sorted by tile.
        self.assignments = assignments


class ConsensusKMeans:
    """Weighted k-means over per-fold one-hot cluster memberships."""

    def __init__(self, *, n_communities: list[int], kmeans: KMeans) -> None:
        #: Communities per fold clustering; every one gets a membership column, seen in training or not.
        self.n_communities = n_communities
        self.kmeans = kmeans

    def predict(self, labels: NDArray[np.int32]) -> NDArray[np.int32]:
        """Consensus cluster per row of ``labels`` (one column of cluster IDs per fold)."""
        return self.kmeans.predict(_membership(labels, self.n_communities)).astype(np.int32)


class MorphologyConsensusClustering:
    """Fitted consensus clustering, with the same ``assign`` contract as :class:`MorphologyClustering`."""

    def __init__(
        self,
        *,
        fold_clusterings: list[MorphologyClustering],
        consensus: ConsensusKMeans,
        method: str,
        pca_mean: NDArray[np.float32],
        pca_components: NDArray[np.float32],
        cluster_centroids: NDArray[np.float32],
        valid_clusters: NDArray[np.bool_],
        attention_cutoff: float,
        presence: pd.DataFrame,
        embedding_folds: list[int | None],
    ) -> None:
        self.fold_clusterings = fold_clusterings
        self.consensus = consensus
        self.method = method
        self.n_blocks = len(fold_clusterings)
        self.pca_mean = pca_mean
        self.pca_components = pca_components
        self.cluster_centroids = cluster_centroids
        self.valid_clusters = valid_clusters
        self.attention_cutoff = attention_cutoff
        self.presence = presence
        self.embedding_folds = embedding_folds

    def assign(
        self,
        embedding_paths: Sequence[Path],
        slide_attention: pd.DataFrame,
        *,
        attention_cutoff: float | None = None,
        device: str = "cpu",
    ) -> tuple[pd.DataFrame, dict[int, float]]:
        """Cluster ONE slide: ``(consensus tile_clusters for all tiles, {cluster: presence})``.

        ``embedding_paths`` holds one path per entry of ``embedding_folds``, in order.
        """
        cutoff = self.attention_cutoff if attention_cutoff is None else attention_cutoff
        reps = _read_slide(embedding_paths, self.n_blocks)
        slide_attention = slide_attention.sort_values("tile_id")
        if len(slide_attention) != len(reps):
            raise ValueError(f"{embedding_paths[0]}: {len(reps)} embeddings but {len(slide_attention)} attention rows.")
        z, _ = project_and_assign(reps, self.pca_mean, self.pca_components, self.n_blocks, device=device)
        width = reps.shape[1] // self.n_blocks
        fold_labels = np.column_stack([
            fold_cluster_labels(model, reps[:, index * width:(index + 1) * width], device=device)[1]
            for index, model in enumerate(self.fold_clusterings)
        ])
        community = self.consensus.predict(fold_labels)
        tile_clusters = pd.DataFrame({"tile_id": slide_attention["tile_id"].to_numpy(), "cluster": community})
        keep = _cumulative_attention_mask(slide_attention["attention"].to_numpy(), cutoff=cutoff)
        presence = slide_presence(z[keep], community[keep], self.cluster_centroids, self.valid_clusters)
        return tile_clusters, presence


def fold_cluster_labels(
    model: MorphologyClustering, reps: NDArray[np.float32], *, device: str = "cpu"
) -> tuple[NDArray[np.int32], NDArray[np.int32]]:
    """``(micro-cluster, community)`` labels of one fold clustering for one-block embeddings."""
    if model.n_blocks != 1:
        raise ValueError(f"Fold clusterings must have one embedding block, got {model.n_blocks}.")
    _, micro = project_and_assign(
        reps, model.pca_mean, model.pca_components, 1, model.micro_centroids, device=device
    )
    assert micro is not None
    return micro, model.micro_to_community[micro].astype(np.int32)


def assign_fold_clusters(
    model: MorphologyClustering,
    embedding_paths: Mapping[str, Path],
    attention: pd.DataFrame,
    *,
    attention_cutoff: float,
    device: str = "cpu",
    progress: Progress = DEFAULT_PROGRESS,
) -> pd.DataFrame:
    """Labels of one fold clustering for the attention-selected tiles, sorted by tile."""
    by_image, keep_masks = _selection_masks(list(embedding_paths), attention, attention_cutoff)
    frames = []
    for image_id in progress.timed(list(keep_masks), "assigning selected tiles"):
        keep = keep_masks[image_id]
        reps = _read_patch_embeddings(embedding_paths[image_id])
        if len(reps) != len(keep):
            raise ValueError(f"{embedding_paths[image_id]}: {len(reps)} embeddings but {len(keep)} attention rows.")
        micro, cluster = fold_cluster_labels(model, reps[keep], device=device)
        frames.append(pd.DataFrame({
            "image_id": image_id, "tile_id": by_image[image_id]["tile_id"].to_numpy()[keep],
            "micro": micro, "cluster": cluster,
        }))
    if not frames:
        raise ValueError("No tiles survived the attention-cutoff filter across all slides.")
    return pd.concat(frames, ignore_index=True).sort_values(TILE_KEY, ignore_index=True)


def resolve_consensus_k(requested: int, labels: NDArray[np.int32]) -> int:
    """``requested`` when positive; for ``0``, the median of the folds' nonempty cluster counts.

    A fractional median (an even number of folds) rounds half up.
    """
    if requested < 0:
        raise ValueError(f"consensus_kmeans_k must be 0 (automatic) or positive, got {requested}.")
    if requested > 0:
        return requested
    counts = [len(np.unique(labels[:, fold])) for fold in range(labels.shape[1])]
    return int(np.floor(np.median(counts) + 0.5))


def fit_consensus_kmeans(
    labels: NDArray[np.int32], n_communities: list[int], *, k: int, n_init: int, seed: int
) -> ConsensusKMeans:
    """Fit k-means on the distinct label patterns of ``labels``, weighted by their tile counts."""
    if labels.ndim != 2 or not len(labels):
        raise ValueError("Expected a nonempty tile-by-fold label matrix.")
    patterns, counts = np.unique(labels, axis=0, return_counts=True)
    if not 2 <= k <= len(patterns):
        raise ValueError(f"Consensus cluster count {k} must be between 2 and the {len(patterns)} label patterns.")
    kmeans = KMeans(n_clusters=k, random_state=seed, n_init=n_init)
    kmeans.fit(_membership(patterns, n_communities), sample_weight=counts)
    return ConsensusKMeans(n_communities=list(n_communities), kmeans=kmeans)


def fit_consensus_clustering(
    fold_checkpoints: Sequence[FoldClusteringCheckpoint],
    embedding_paths: Mapping[str, Sequence[Path]],
    attention: pd.DataFrame,
    *,
    embedding_folds: list[int | None],
    attention_cutoff: float = 0.8,
    n_pca: int = 256,
    pca_fit_sample: int = 200_000,
    consensus_method: ConsensusMethod = "kmeans",
    consensus_kmeans_k: int = 0,
    consensus_kmeans_n_init: int = 10,
    seed: int = 42,
    device: str = "cpu",
    progress: Progress = DEFAULT_PROGRESS,
) -> tuple[MorphologyConsensusClustering, int]:
    """Combine fitted fold clusterings into one consensus clustering of the same tiles.

    ``embedding_paths`` maps ``image_id`` to one path per ``embedding_folds``
    entry; ``fold_checkpoints`` follow the same order and must label exactly the
    tiles that ``attention`` selects. Returns ``(clustering, resolved cluster count)``.
    """
    if consensus_method not in CONSENSUS_METHODS:
        raise ValueError(f"Unknown consensus method {consensus_method!r}. Available: {list(CONSENSUS_METHODS)}.")
    if len(fold_checkpoints) != len(embedding_folds) or len(embedding_folds) < 2:
        raise ValueError("Consensus needs one fold clustering per embedding fold, and at least two folds.")
    blocks, pca_mean, pca_components, z, tile_meta = fit_projection(
        embedding_paths, attention, attention_cutoff=attention_cutoff, n_pca=n_pca,
        pca_fit_sample=pca_fit_sample, seed=seed, device=device, progress=progress, precise=True,
    )
    if blocks != len(embedding_folds):
        raise ValueError(f"Expected {len(embedding_folds)} embedding blocks per slide, got {blocks}.")
    order = pd.MultiIndex.from_frame(tile_meta[TILE_KEY])
    columns = []
    for fold, checkpoint in zip(embedding_folds, fold_checkpoints, strict=True):
        table = checkpoint.assignments.set_index(TILE_KEY)
        if len(table) != len(order) or not table.index.is_unique:
            raise ValueError(f"Fold {fold} clustering labels {len(table)} tiles; the selection has {len(order)}.")
        aligned = table["cluster"].reindex(order)
        if aligned.isna().any():
            raise ValueError(f"Fold {fold} clustering labels differ from the selected tiles; reassign them.")
        columns.append(aligned.to_numpy(dtype=np.int32))
    labels = np.column_stack(columns)
    n_communities = [int(c.clustering.micro_to_community.max()) + 1 for c in fold_checkpoints]
    k = resolve_consensus_k(consensus_kmeans_k, labels)
    with progress.step(f"consensus k-means tiles={len(labels):,} k={k} n_init={consensus_kmeans_n_init}"):
        consensus = fit_consensus_kmeans(labels, n_communities, k=k, n_init=consensus_kmeans_n_init, seed=seed)
        clusters = consensus.predict(labels)
    cluster_centroids, valid = _compute_cluster_centroids(z, clusters, k)
    tile_meta["cluster"] = clusters
    tile_meta["cos_weight"] = _cosine_weight(z, clusters, cluster_centroids, valid)
    clustering = MorphologyConsensusClustering(
        fold_clusterings=[c.clustering for c in fold_checkpoints],
        consensus=consensus,
        method=consensus_method,
        pca_mean=pca_mean,
        pca_components=pca_components,
        cluster_centroids=cluster_centroids,
        valid_clusters=valid,
        attention_cutoff=attention_cutoff,
        presence=_build_presence_table(tile_meta, k, valid),
        embedding_folds=list(embedding_folds),
    )
    return clustering, k


def _membership(labels: NDArray[np.int32], n_communities: Sequence[int]) -> sparse.csr_matrix:
    """One-hot ``(fold, cluster)`` membership rows; cluster IDs are never used as numbers."""
    labels = np.asarray(labels)
    if labels.ndim != 2 or labels.shape[1] != len(n_communities):
        raise ValueError(f"Expected one label column per fold ({len(n_communities)}), got shape {labels.shape}.")
    sizes = np.asarray(n_communities, dtype=np.int64)
    if np.any(labels < 0) or np.any(labels >= sizes[None, :]):
        raise ValueError("Fold cluster labels are outside the fitted fold clusterings.")
    offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    columns = (labels.astype(np.int64) + offsets[None, :]).ravel()
    rows = np.repeat(np.arange(len(labels)), labels.shape[1])
    return sparse.csr_matrix(
        (np.ones(columns.size, dtype=np.float64), (rows, columns)), shape=(len(labels), int(sizes.sum()))
    )
