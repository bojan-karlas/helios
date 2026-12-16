"""Component-level tests for helios.components.morphology (real clustering, no mocks).

Builds tiny synthetic aligned-patch-embedding hdf5 files + attention tables
(the shapes written by helios.stages.mil's predict_mil: an hdf5 "embeddings"
dataset and a patch_attention table with tile_id/attention/image_id columns)
and exercises train_morphology/infer_morphology end to end on CPU.
"""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

from helios.components.morphology import (
    MorphologyModel,
    _cumulative_attention_mask,
    infer_morphology,
    train_morphology,
)

D = 16  # tiny embedding dim for fast tests
N_TILES = 40
N_SLIDES = 12


def _write_embeddings(path: Path, embeddings: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as h:
        h.create_dataset("embeddings", data=embeddings.astype(np.float32))


@pytest.fixture()
def cohort(tmp_path: Path) -> dict:
    """N_SLIDES slides; each has two tile populations (cluster A / cluster B).

    A slide's label is 1 iff cluster A dominates its tiles, so cluster
    presence is genuinely associated with the outcome (not just noise).
    """
    rng = np.random.default_rng(0)
    paths: dict[str, Path] = {}
    attention_frames = []
    label_rows = []

    for i in range(N_SLIDES):
        image_id = f"S{i:02d}"
        frac_a = 0.8 if i % 2 == 0 else 0.2
        is_a = rng.random(N_TILES) < frac_a
        embeddings = np.where(
            is_a[:, None],
            rng.normal(loc=1.0, scale=0.05, size=(N_TILES, D)),
            rng.normal(loc=-1.0, scale=0.05, size=(N_TILES, D)),
        ).astype(np.float32)

        path = tmp_path / f"{image_id}.hdf5"
        _write_embeddings(path, embeddings)
        paths[image_id] = path

        attn = rng.uniform(0.1, 1.0, size=N_TILES)
        attention_frames.append(
            pd.DataFrame({"tile_id": np.arange(N_TILES), "attention": attn, "image_id": image_id})
        )
        label_rows.append({"image_id": image_id, "disease_pfs_recurred_5yfu": int(i % 2 == 0)})

    attention = pd.concat(attention_frames, ignore_index=True)
    labels = pd.DataFrame(label_rows)
    return {"paths": paths, "attention": attention, "labels": labels}


def test_cumulative_attention_mask_keeps_top_mass() -> None:
    attn = np.array([0.4, 0.3, 0.2, 0.1])
    mask = _cumulative_attention_mask(attn, cutoff=0.6)
    # Smallest set whose mass >= 60%: just the top tile (0.4) is 40%, need two: 0.4+0.3=70%>=60%.
    assert mask.tolist() == [True, True, False, False]


def test_cumulative_attention_mask_all_zero_keeps_everything() -> None:
    mask = _cumulative_attention_mask(np.zeros(5), cutoff=0.8)
    assert mask.all()


def test_train_morphology_roundtrip(cohort: dict) -> None:
    model = train_morphology(
        cohort["paths"],
        cohort["attention"],
        cohort["labels"],
        attention_cutoff=0.8,
        n_pca=8,
        k_micro=6,
        k_neighbors=3,
        resolution=1.0,
        estimator="random_forest",
        seed=0,
    )
    assert isinstance(model, MorphologyModel)
    assert model.clustering is not None
    assert model.clustering.cluster_centroids.shape[1] == 8  # n_pca
    assert len(model.feature_cluster_ids) >= 1


@pytest.mark.parametrize("estimator", ["random_forest", "logreg_l2", "logreg_l1", "elasticnet", "gradient_boosting"])
def test_train_morphology_supports_all_estimators(cohort: dict, estimator: str) -> None:
    model = train_morphology(
        cohort["paths"],
        cohort["attention"],
        cohort["labels"],
        n_pca=8,
        k_micro=6,
        k_neighbors=3,
        estimator=estimator,
        seed=0,
    )
    assert model.estimator_name == estimator


def test_infer_morphology_deploy_ensembles_across_folds(cohort: dict) -> None:
    model = train_morphology(
        cohort["paths"], cohort["attention"], cohort["labels"], n_pca=8, k_micro=6, k_neighbors=3, seed=0
    )
    models = {0: model, 1: model}
    paths = {0: cohort["paths"], 1: cohort["paths"]}
    attention = {0: cohort["attention"], 1: cohort["attention"]}

    tile_clusters, presence, risk = infer_morphology(models, paths, attention, splits=None)

    assert set(risk["image_id"]) == set(cohort["paths"].keys())
    assert risk["fold"].isna().all()
    assert risk["risk_score"].between(0.0, 1.0).all()
    assert set(tile_clusters["image_id"]) == set(cohort["paths"].keys())
    assert not presence.empty


def test_infer_morphology_cv_selects_test_fold(cohort: dict) -> None:
    model = train_morphology(
        cohort["paths"], cohort["attention"], cohort["labels"], n_pca=8, k_micro=6, k_neighbors=3, seed=0
    )
    image_ids = list(cohort["paths"].keys())
    half = len(image_ids) // 2
    splits = pd.DataFrame(
        [{"image_id": i, "fold": 0, "split": "test" if idx < half else "train"} for idx, i in enumerate(image_ids)]
        + [{"image_id": i, "fold": 1, "split": "test" if idx >= half else "train"} for idx, i in enumerate(image_ids)]
    )
    models = {0: model, 1: model}
    paths = {0: cohort["paths"], 1: cohort["paths"]}
    attention = {0: cohort["attention"], 1: cohort["attention"]}

    _tile_clusters, _presence, risk = infer_morphology(models, paths, attention, splits=splits)

    risk = risk.set_index("image_id")
    for idx, image_id in enumerate(image_ids):
        expected_fold = 0 if idx < half else 1
        assert risk.loc[image_id, "fold"] == expected_fold


def test_pca_matches_sklearn_exact_pca() -> None:
    from sklearn.decomposition import PCA

    from helios.components.morphology import _fit_pca

    x = (np.random.default_rng(0).normal(size=(300, 20)) * np.linspace(5, 1, 20)).astype(np.float32)
    mean, components = _fit_pca(x, n_components=5, device="cpu")
    reference = PCA(n_components=5, svd_solver="covariance_eigh").fit(x)
    np.testing.assert_allclose(mean, reference.mean_, atol=1e-5)
    np.testing.assert_allclose(np.abs(np.sum(components * reference.components_, axis=1)), 1.0, atol=1e-5)


def test_pooled_prediction_reproduces_training_presence(cohort: dict, tmp_path: Path) -> None:
    from helios.components.morphology import fit_clustering, train_risk_model

    second = {}
    for image_id, path in cohort["paths"].items():
        with h5py.File(path, "r") as h:
            embeddings = h["embeddings"][()]
        second[image_id] = tmp_path / "block2" / f"{image_id}.hdf5"
        _write_embeddings(second[image_id], -embeddings + np.random.default_rng(1).normal(0, 0.01, embeddings.shape))
    clustering = fit_clustering(
        {i: [p, second[i]] for i, p in cohort["paths"].items()}, cohort["attention"],
        n_pca=8, k_micro=6, k_neighbors=3, kmeans_threads=1, seed=0,
    )
    clustering.embedding_folds = [0, 1]
    model = train_risk_model(clustering.presence, cohort["labels"], seed=0)

    tile_clusters, presence, risk = infer_morphology(
        {0: model, 1: model}, {0: cohort["paths"], 1: second}, {0: cohort["attention"], 1: cohort["attention"]},
        splits=None, clustering=clustering,
    )

    assert len(tile_clusters) == N_SLIDES * N_TILES
    expected = clustering.presence.set_index("image_id").sort_index()
    pd.testing.assert_frame_equal(presence.set_index("image_id").sort_index()[expected.columns], expected)
    assert risk["risk_score"].between(0.0, 1.0).all()


def test_precise_assignment_ignores_batching_order_and_breaks_ties_low() -> None:
    from helios.components.morphology import project_and_assign

    rng = np.random.default_rng(0)
    reps = rng.normal(size=(300, 6)).astype(np.float32)
    mean = reps.mean(axis=0)
    components = np.linalg.svd(reps - mean, full_matrices=False)[2][:3].astype(np.float32)
    centroids = rng.normal(size=(5, 3)).astype(np.float32)
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
    centroids = np.concatenate([centroids, centroids[[2]]])  # centroid 5 duplicates centroid 2

    z, labels = project_and_assign(reps, mean, components, 2, centroids, batch_size=64)
    z_rev, labels_rev = project_and_assign(np.asfortranarray(reps[::-1]), mean, components, 2, centroids, batch_size=7)

    np.testing.assert_array_equal(labels, labels_rev[::-1])
    np.testing.assert_allclose(z, z_rev[::-1], atol=1e-7, rtol=0)
    assert 2 in labels and 5 not in labels


def test_consensus_kmeans_ignores_fold_cluster_numbering() -> None:
    from sklearn.metrics import adjusted_rand_score

    from helios.components.morphology_consensus import fit_consensus_kmeans

    rng = np.random.default_rng(0)
    truth = rng.integers(0, 3, size=500)
    labels = np.column_stack([np.where(rng.random(500) < 0.9, truth, rng.integers(0, 3, 500)) for _ in range(3)])
    renamed = labels.copy()
    renamed[:, 1] = np.array([2, 0, 1])[labels[:, 1]]
    renamed[:, 2] = renamed[:, 2] + 1  # an unused community 0 in the last fold

    first = fit_consensus_kmeans(labels.astype(np.int32), [3, 3, 3], k=3, n_init=10, seed=0)
    second = fit_consensus_kmeans(renamed.astype(np.int32), [3, 3, 4], k=3, n_init=10, seed=0)

    assert adjusted_rand_score(first.predict(labels), second.predict(renamed)) == 1.0
    with pytest.raises(ValueError, match="outside"):
        second.predict(np.array([[0, 0, 4]], dtype=np.int32))


@pytest.mark.parametrize(("counts", "expected"), [([3, 4, 6], 4), ([3, 4], 4)])
def test_automatic_consensus_k_takes_the_median_fold_cluster_count(counts: list[int], expected: int) -> None:
    from helios.components.morphology_consensus import resolve_consensus_k

    labels = np.column_stack([np.arange(12) % count for count in counts]).astype(np.int32)
    assert resolve_consensus_k(0, labels) == expected
    assert resolve_consensus_k(7, labels) == 7


def test_consensus_prediction_reproduces_training_labels_and_presence(cohort: dict, tmp_path: Path) -> None:
    from helios.components.morphology import fit_clustering, train_risk_model
    from helios.components.morphology_consensus import (
        FoldClusteringCheckpoint,
        assign_fold_clusters,
        fit_consensus_clustering,
    )
    from helios.data.bundle import load_bundle, save_bundle

    second = {}
    for image_id, path in cohort["paths"].items():
        with h5py.File(path, "r") as h:
            embeddings = h["embeddings"][()]
        second[image_id] = tmp_path / "block2" / f"{image_id}.hdf5"
        _write_embeddings(second[image_id], -embeddings + np.random.default_rng(1).normal(0, 0.05, embeddings.shape))
    blocks = [cohort["paths"], second]
    checkpoints = []
    for fold, paths in enumerate(blocks):
        model = fit_clustering(
            {i: [p] for i, p in paths.items()}, cohort["attention"], n_pca=8, k_micro=6, k_neighbors=3,
            kmeans_threads=1, seed=fold,
        )
        checkpoints.append(FoldClusteringCheckpoint(
            clustering=model,
            assignments=assign_fold_clusters(model, paths, cohort["attention"], attention_cutoff=0.8),
        ))
    clustering, k = fit_consensus_clustering(
        checkpoints, {i: [p, second[i]] for i, p in cohort["paths"].items()}, cohort["attention"],
        embedding_folds=[0, 1], n_pca=8, consensus_kmeans_k=0, seed=0,
    )
    clustering = load_bundle(save_bundle(clustering, tmp_path / "bundle"))
    model = train_risk_model(clustering.presence, cohort["labels"], seed=0)

    tile_clusters, presence, _risk = infer_morphology(
        {0: model, 1: model}, {0: cohort["paths"], 1: second}, {0: cohort["attention"], 1: cohort["attention"]},
        splits=None, clustering=clustering,
    )

    assert len(tile_clusters) == N_SLIDES * N_TILES and tile_clusters["cluster"].between(0, k - 1).all()
    expected = clustering.presence.set_index("image_id").sort_index()
    pd.testing.assert_frame_equal(presence.set_index("image_id").sort_index()[expected.columns], expected)
