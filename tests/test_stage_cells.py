"""Segmentation stage independence and invalidation of dependent artifacts."""
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from helios.cli.main import app
from helios.stages import STAGES, cells
from tests.fixtures import make_cohort, prepared_store, storage_dirs


def _setup(tmp_path, monkeypatch):
    root = make_cohort(tmp_path, n_images=1)
    store = prepared_store(root)
    metadata = pd.read_csv(root / "metadata/image_metadata.csv")
    image_id = metadata.image_id.iloc[0]
    frame = pd.DataFrame({"cell_id": [7], "x": [100.0], "y": [100.0], "cell_type": ["Neoplastic"]})
    store.write("cells", frame, image_id=image_id)
    segment = MagicMock(return_value=frame)
    filtering = MagicMock(return_value=frame)
    monkeypatch.setattr(cells, "run_cellvit_isolated", segment)
    monkeypatch.setattr(cells, "cluster_based_filtering", filtering)
    args = {
        "store": store,
        "slides": {image_id: root / "wsi" / f"{image_id}.svs"},
        "image_metadata": metadata,
        "device": "cpu",
        "cpus": 4,
        "overwrite": False,
    }
    return image_id, args, segment, filtering


def test_cells_skip_independently_of_missing_mitosis_outputs(tmp_path, monkeypatch):
    image_id, args, segment, filtering = _setup(tmp_path, monkeypatch)
    before = args["store"].path("cells", image_id=image_id).read_bytes()
    assert cells._cells(image_id, MagicMock(), **args) == "skipped"
    assert args["store"].path("cells", image_id=image_id).read_bytes() == before
    segment.assert_not_called()
    filtering.assert_not_called()


def test_recomputed_cells_invalidate_old_patches_and_predictions(tmp_path, monkeypatch):
    image_id, args, segment, filtering = _setup(tmp_path, monkeypatch)
    args["store"].write("tumor_cell_patches", {"patches": np.zeros((1, 64, 64, 3), np.uint8)}, image_id=image_id)
    args["store"].write("mitotic_cells", segment.return_value, image_id=image_id)
    args["overwrite"] = True
    assert cells._cells(image_id, MagicMock(), **args) == "completed"
    segment.assert_called_once()
    filtering.assert_called_once()
    assert args["store"].exists("cells", image_id=image_id)
    assert not args["store"].exists("tumor_cell_patches", image_id=image_id)
    assert not args["store"].exists("mitotic_cells", image_id=image_id)


def test_failed_segmentation_preserves_previous_outputs(tmp_path, monkeypatch):
    image_id, args, segment, _ = _setup(tmp_path, monkeypatch)
    args["store"].write("mitotic_cells", segment.return_value, image_id=image_id)
    segment.side_effect = RuntimeError("segmentation failed")
    args["overwrite"] = True
    with pytest.raises(RuntimeError, match="segmentation failed"):
        cells._cells(image_id, MagicMock(), **args)
    assert args["store"].exists("cells", image_id=image_id)
    assert args["store"].exists("mitotic_cells", image_id=image_id)


def test_cells_stage_dispatch_has_only_segmentation_parameters(tmp_path, monkeypatch):
    root = make_cohort(tmp_path, n_images=1)
    dispatch = MagicMock()
    monkeypatch.setattr(cells, "run_work_units", dispatch)
    cells.prep_cells(datasets=[root], dirs=storage_dirs(root), device="cpu")
    worker = dispatch.call_args.args[1]
    assert {"patch_px", "target_mpp", "mitosis_only"}.isdisjoint(worker.keywords)


def test_bare_prep_runs_cells_then_mitoses_then_cell_features(tmp_path, monkeypatch):
    root = make_cohort(tmp_path, n_images=1)
    calls = []
    for noun in STAGES["prep"]:
        def run(*, _noun=noun, **kwargs):
            calls.append(_noun)
        monkeypatch.setitem(STAGES["prep"], noun, run)
    monkeypatch.setattr("helios.config.stage_config.load_stage_params", lambda *args, **kwargs: {})
    result = CliRunner().invoke(app, [
        "prep", "--dataset", str(root), "--preprocessing-dir", str(tmp_path / "run/preprocessing"),
    ])
    assert result.exit_code == 0, result.output
    assert calls[-3:] == ["cells", "mitoses", "cell-features"]
