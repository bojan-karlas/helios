"""Fold scheduler wiring for concept, morphology, and risk fitting."""
from __future__ import annotations

from functools import partial
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

from helios.data.cohort import ResolvedDataset
from helios.stages import concept, morphology, risk
from helios.stages._runtime import ParallelConfig, run_work_units
from tests.fixtures import make_cohort, prepared_store, storage_dirs


@pytest.mark.parametrize(
    ("module", "fit_name", "worker_name", "stage", "fit_options"),
    [
        (concept, "fit_concept", "_fit_concept_fold", "fit concept", {}),
        (morphology, "fit_morphology", "_fit_morphology_fold", "fit morphology", {}),
        (risk, "fit_risk", "_fit_risk_fold", "fit risk clinical", {"risk": ["clinical"]}),
    ],
)
@pytest.mark.parametrize("parallel", [None, ParallelConfig(max_cpus=2)])
def test_fit_stages_submit_fold_units(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    module: ModuleType,
    fit_name: str,
    worker_name: str,
    stage: str,
    fit_options: dict[str, object],
    parallel: ParallelConfig | None,
) -> None:
    resolved = [ResolvedDataset(tmp_path / "synthetic-set")]
    monkeypatch.setattr(module, "resolve_datasets", lambda *args, **kwargs: resolved)
    monkeypatch.setattr(module, "folds_across", lambda *args, **kwargs: [0, 1])
    submitted: dict[str, object] = {}

    def capture(units, fn, **kwargs):
        submitted.update(units=list(units), fn=fn, **kwargs)

    monkeypatch.setattr(module, "run_work_units", capture)
    getattr(module, fit_name)(
        datasets=[resolved[0].root], dirs=storage_dirs(resolved[0].root),
        parallel=parallel,
        **fit_options,
    )

    assert submitted["units"] == [0, 1]
    assert isinstance(submitted["fn"], partial)
    assert submitted["fn"].func is getattr(module, worker_name)
    assert submitted["stage"] == stage
    assert submitted["parallel"] == parallel
    assert submitted["num_cpus"] >= 1
    # One failure rule for every stage and mode: finish the other folds, then aggregate.
    assert "continue_on_error" not in submitted
    assert "progress" in submitted


def test_serial_fold_failures_aggregate_like_parallel_ones() -> None:
    from helios.stages._ray import StageExecutionError

    seen: list[int] = []

    def fit(fold, _ctx):
        seen.append(fold)
        if fold == 0:
            raise ValueError("synthetic failure")
        return "completed"

    with pytest.raises(StageExecutionError) as exc_info:
        run_work_units([0, 1], fit, stage="fit synthetic", parallel=ParallelConfig())
    assert seen == [0, 1]
    assert [f.work_id for f in exc_info.value.failures] == ["0"]
    assert "ValueError: synthetic failure" in exc_info.value.failures[0].error


def test_fail_fast_remains_available_to_callers() -> None:
    class FitFailure(ValueError):
        pass

    def fail(_fold, _ctx):
        raise FitFailure("synthetic failure")

    with pytest.raises(FitFailure):
        run_work_units([0, 1], fail, stage="fit synthetic", parallel=ParallelConfig(), continue_on_error=False)


def test_morphology_serial_fold_loads_inputs_and_writes_bundle(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    root = make_cohort(tmp_path / "synthetic-set", n_images=2, n_patients=2)
    store = prepared_store(root)
    image_ids = store.read("image_metadata")["image_id"].tolist()
    for image_id in image_ids:
        store.write(
            "aligned_patch_embeddings",
            {"embeddings": np.ones((2, 3), dtype=np.float32)},
            image_id=image_id,
        )
        store.write(
            "patch_attention",
            pd.DataFrame({"tile_id": [0, 1], "attention": [0.4, 0.6]}),
            image_id=image_id,
        )
    captured: dict[str, object] = {}

    def fake_train(paths, attention, labels, **kwargs):
        captured.update(paths=paths, attention=attention, labels=labels, kwargs=kwargs)
        return {"trained": True}

    monkeypatch.setattr(morphology, "train_morphology", fake_train)
    morphology.fit_morphology(
        datasets=[root], dirs=storage_dirs(root), parallel=ParallelConfig(), cluster_fit_mode="foldwise",
    )

    assert store.exists("model_morphology", fold=None)
    assert set(captured["paths"]) == set(image_ids)
    assert set(captured["attention"]["image_id"]) == set(image_ids)
    assert set(captured["labels"]["image_id"]) == set(image_ids)


def _cv_morphology_cohort(tmp_path: Path):
    """8 slides, 2 folds, per-fold embeddings + attention whose tile mix follows the label."""
    from dataclasses import replace

    root = make_cohort(tmp_path / "synthetic-set", n_images=8, n_patients=8)
    store = prepared_store(root)
    meta = store.read("image_metadata")
    splits = tmp_path / "splits.csv"
    pd.DataFrame({"image_id": meta["image_id"], "fold": [(i // 2) % 2 for i in range(len(meta))]}).to_csv(
        splits, index=False)
    rng = np.random.default_rng(0)
    for image_id, label in zip(meta["image_id"], meta["disease_pfs_recurred_5yfu"], strict=True):
        is_a = rng.random(20) < (0.8 if label else 0.2)
        for fold in (0, 1):
            embeddings = np.where(is_a[:, None], 1.0, -1.0) + rng.normal(0, 0.05, (20, 4))
            store.write("aligned_patch_embeddings", {"embeddings": embeddings.astype(np.float32)},
                        fold=fold, image_id=image_id)
            store.write("patch_attention", pd.DataFrame({"tile_id": np.arange(20), "attention": rng.random(20)}),
                        fold=fold, image_id=image_id)
    return root, replace(storage_dirs(root), splits_file=splits), store


MORPHOLOGY_TEST_SETTINGS = {"n_pca": 2, "k_micro": 4, "k_neighbors": 2, "kmeans_threads": 1, "device": "cpu"}


def test_pooled_morphology_shares_one_clustering(tmp_path: Path) -> None:
    root, dirs, store = _cv_morphology_cohort(tmp_path)
    morphology.fit_morphology(datasets=[root], dirs=dirs, **MORPHOLOGY_TEST_SETTINGS)

    clustering = store.read("model_morphology_clustering")
    assert clustering.embedding_folds == [0, 1]
    assert all(store.read("model_morphology", fold=fold).clustering is None for fold in (0, 1))

    morphology.predict_morphology(datasets=[root], dirs=dirs, device="cpu")
    risk = store.read("patch_morphology_risk_score")
    assert len(risk) == 8 and risk["risk_score"].notna().all()


def test_morphology_settings_mismatch_requires_overwrite(tmp_path: Path) -> None:
    root, dirs, _store = _cv_morphology_cohort(tmp_path)
    morphology.fit_morphology(datasets=[root], dirs=dirs, **MORPHOLOGY_TEST_SETTINGS)
    with pytest.raises(Exception, match="resolution"):
        morphology.fit_morphology(datasets=[root], dirs=dirs, resolution=0.5, **MORPHOLOGY_TEST_SETTINGS)


@pytest.mark.parametrize("mode", ["pooled", "foldwise", "consensus"])
def test_morphology_estimator_overwrite_keeps_clustering(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode: str
) -> None:
    from dataclasses import replace

    from helios.data.bundle import load_bundle

    root, dirs, _store = _cv_morphology_cohort(tmp_path)
    # Save-only output dir, no --models-dir: the run must read back what it saved.
    dirs = replace(dirs, models_dir=None, output_dir=tmp_path / "out")
    morphology.fit_morphology(datasets=[root], dirs=dirs, cluster_fit_mode=mode, **MORPHOLOGY_TEST_SETTINGS)

    def no_reclustering(*args, **kwargs):
        raise AssertionError("the clustering was refit")

    monkeypatch.setattr(morphology, "fit_clustering", no_reclustering)
    monkeypatch.setattr(morphology, "train_morphology", no_reclustering)
    monkeypatch.setattr(morphology, "assign_fold_clusters", no_reclustering)
    monkeypatch.setattr(morphology, "fit_consensus_clustering", no_reclustering)
    morphology.fit_morphology(
        datasets=[root], dirs=dirs, cluster_fit_mode=mode, estimator="logreg_l2", overwrite=True,
        **MORPHOLOGY_TEST_SETTINGS,
    )
    saved = [load_bundle(tmp_path / "out" / "models" / "morphology" / f"fold={fold}") for fold in (0, 1)]
    assert {model.estimator_name for model in saved} == {"logreg_l2"}


def test_consensus_morphology_checkpoints_fold_clusterings_and_predicts(tmp_path: Path) -> None:
    root, dirs, store = _cv_morphology_cohort(tmp_path)
    morphology.fit_morphology(datasets=[root], dirs=dirs, cluster_fit_mode="consensus", **MORPHOLOGY_TEST_SETTINGS)

    clustering = store.read("model_morphology_clustering")
    base = [store.read("model_morphology_base_clustering", fold=fold) for fold in (0, 1)]
    assert store.path("model_morphology_base_clustering", fold=0).parent.parent == store.path(
        "model_morphology_clustering")
    assert [b.clustering.embedding_folds for b in base] == [[0], [1]]
    assert clustering.embedding_folds == [0, 1]
    assert all(store.read("model_morphology", fold=fold).clustering is None for fold in (0, 1))

    morphology.predict_morphology(datasets=[root], dirs=dirs, device="cpu")
    risk = store.read("patch_morphology_risk_score")
    assert len(risk) == 8 and risk["risk_score"].notna().all()
    tiles = store.read("tile_clusters", image_id=risk["image_id"].iloc[0])
    assert len(tiles) == 20 and tiles["cluster"].between(0, len(clustering.valid_clusters) - 1).all()


def test_consensus_settings_change_reuses_fold_clusterings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    root, dirs, store = _cv_morphology_cohort(tmp_path)
    morphology.fit_morphology(datasets=[root], dirs=dirs, cluster_fit_mode="consensus", **MORPHOLOGY_TEST_SETTINGS)
    with pytest.raises(Exception, match="consensus_kmeans_k"):
        morphology.fit_morphology(
            datasets=[root], dirs=dirs, cluster_fit_mode="consensus", consensus_kmeans_k=2, **MORPHOLOGY_TEST_SETTINGS,
        )

    def no_refit(*args, **kwargs):
        raise AssertionError("a fold clustering was refit or reassigned")

    monkeypatch.setattr(morphology, "fit_clustering", no_refit)
    monkeypatch.setattr(morphology, "assign_fold_clusters", no_refit)
    morphology.fit_morphology(
        datasets=[root], dirs=dirs, cluster_fit_mode="consensus", consensus_kmeans_k=2, overwrite=True,
        **MORPHOLOGY_TEST_SETTINGS,
    )
    assert len(store.read("model_morphology_clustering").valid_clusters) == 2


def test_consensus_reassigns_fold_clusterings_when_selection_changes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root, dirs, store = _cv_morphology_cohort(tmp_path)
    morphology.fit_morphology(datasets=[root], dirs=dirs, cluster_fit_mode="consensus", **MORPHOLOGY_TEST_SETTINGS)
    before = store.read("model_morphology_clustering")
    image_id = store.read("image_metadata")["image_id"].iloc[0]
    for fold in (0, 1):
        attention = store.read("patch_attention", fold=fold, image_id=image_id)
        store.write("patch_attention", attention.assign(attention=attention["attention"].to_numpy()[::-1]),
                    fold=fold, image_id=image_id)

    def no_refit(*args, **kwargs):
        raise AssertionError("a fold clustering was refit")

    monkeypatch.setattr(morphology, "fit_clustering", no_refit)
    morphology.fit_morphology(datasets=[root], dirs=dirs, cluster_fit_mode="consensus", **MORPHOLOGY_TEST_SETTINGS)

    after = store.read("model_morphology_clustering")
    assert not after.presence.equals(before.presence)
    expected = after.presence.set_index("image_id")
    for fold in (0, 1):
        assert set(store.read("model_morphology_base_clustering", fold=fold).assignments["image_id"]) == set(
            expected.index)
    morphology.predict_morphology(datasets=[root], dirs=dirs, device="cpu")


def test_consensus_rejects_changed_embedding_with_same_tile_keys(tmp_path: Path) -> None:
    root, dirs, store = _cv_morphology_cohort(tmp_path)
    morphology.fit_morphology(datasets=[root], dirs=dirs, cluster_fit_mode="consensus", **MORPHOLOGY_TEST_SETTINGS)
    image_id = store.read("image_metadata")["image_id"].iloc[0]
    embeddings = store.read("aligned_patch_embeddings", fold=0, image_id=image_id)["embeddings"]
    store.write("aligned_patch_embeddings", {"embeddings": embeddings + 0.1}, fold=0, image_id=image_id)

    with pytest.raises(Exception, match="embedding inputs changed"):
        morphology.fit_morphology(datasets=[root], dirs=dirs, cluster_fit_mode="consensus", **MORPHOLOGY_TEST_SETTINGS)


def test_morphology_prediction_skip_checks_dependencies(tmp_path: Path) -> None:
    root, dirs, store = _cv_morphology_cohort(tmp_path)
    morphology.fit_morphology(datasets=[root], dirs=dirs, cluster_fit_mode="consensus", **MORPHOLOGY_TEST_SETTINGS)
    morphology.predict_morphology(datasets=[root], dirs=dirs, device="cpu")
    morphology.predict_morphology(datasets=[root], dirs=dirs, device="cpu")

    with pytest.raises(ValueError, match="dependencies changed"):
        morphology.predict_morphology(datasets=[root], dirs=dirs, device="cpu", attention_cutoff=0.5)

    image_id = store.read("image_metadata")["image_id"].iloc[0]
    attention = store.read("patch_attention", fold=0, image_id=image_id)
    attention["attention"] *= 2
    store.write("patch_attention", attention, fold=0, image_id=image_id)
    with pytest.raises(ValueError, match="dependencies changed"):
        morphology.predict_morphology(datasets=[root], dirs=dirs, device="cpu")


def test_morphology_prediction_rejects_changed_risk_model(tmp_path: Path) -> None:
    root, dirs, _store = _cv_morphology_cohort(tmp_path)
    morphology.fit_morphology(datasets=[root], dirs=dirs, cluster_fit_mode="consensus", **MORPHOLOGY_TEST_SETTINGS)
    morphology.predict_morphology(datasets=[root], dirs=dirs, device="cpu")
    morphology.fit_morphology(
        datasets=[root], dirs=dirs, cluster_fit_mode="consensus", estimator="logreg_l2", overwrite=True,
        **MORPHOLOGY_TEST_SETTINGS,
    )
    with pytest.raises(ValueError, match="dependencies changed"):
        morphology.predict_morphology(datasets=[root], dirs=dirs, device="cpu")


def test_morphology_prediction_rejects_stale_risk_even_with_existing_results(tmp_path: Path) -> None:
    from helios.data.bundle import save_bundle

    root, dirs, store = _cv_morphology_cohort(tmp_path)
    morphology.fit_morphology(datasets=[root], dirs=dirs, cluster_fit_mode="consensus", **MORPHOLOGY_TEST_SETTINGS)
    morphology.predict_morphology(datasets=[root], dirs=dirs, device="cpu")
    path = store.path("model_morphology_clustering")
    clustering = store.read("model_morphology_clustering")
    clustering.attention_cutoff = 0.7
    save_bundle(clustering, path)

    with pytest.raises(ValueError, match="another shared clustering"):
        morphology.predict_morphology(datasets=[root], dirs=dirs, device="cpu")


def test_adopted_checkpoint_records_input_baseline_without_reclustering(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import json

    root, dirs, store = _cv_morphology_cohort(tmp_path)
    morphology.fit_morphology(datasets=[root], dirs=dirs, cluster_fit_mode="consensus", **MORPHOLOGY_TEST_SETTINGS)
    manifest_path = store.path("model_morphology_base_clustering", fold=0) / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    del manifest["provenance"]["embedding_inputs"]
    manifest["provenance"]["adopted_from"] = "historical checkpoint"
    manifest_path.write_text(json.dumps(manifest))

    def no_refit(*args, **kwargs):
        raise AssertionError("the clustering was refit")

    monkeypatch.setattr(morphology, "fit_clustering", no_refit)
    monkeypatch.setattr(morphology, "assign_fold_clusters", no_refit)
    morphology.fit_morphology(datasets=[root], dirs=dirs, cluster_fit_mode="consensus", **MORPHOLOGY_TEST_SETTINGS)
    provenance = json.loads(manifest_path.read_text())["provenance"]
    assert provenance["embedding_inputs"]
    assert provenance["embedding_provenance_origin"] == "adopted_current_inputs"


def test_consensus_refits_risk_when_training_labels_change(tmp_path: Path) -> None:
    import json

    root, dirs, store = _cv_morphology_cohort(tmp_path)
    morphology.fit_morphology(datasets=[root], dirs=dirs, cluster_fit_mode="consensus", **MORPHOLOGY_TEST_SETTINGS)
    path = store.path("model_morphology", fold=0) / "manifest.json"
    before = json.loads(path.read_text())["provenance"]["risk_inputs"]
    meta = store.read("image_metadata")
    meta["disease_pfs_recurred_5yfu"] = ~meta["disease_pfs_recurred_5yfu"].astype(bool)
    meta.to_csv(store.path("image_metadata"), index=False)
    morphology.fit_morphology(datasets=[root], dirs=dirs, cluster_fit_mode="consensus", **MORPHOLOGY_TEST_SETTINGS)
    assert json.loads(path.read_text())["provenance"]["risk_inputs"] != before
