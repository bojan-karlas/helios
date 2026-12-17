"""Independent mitosis processing, legacy preservation and configuration."""
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from helios.cli.main import app
from helios.stages import cells, mitoses
from tests.fixtures import make_cohort, prepared_store, storage_dirs


def _setup(tmp_path, monkeypatch):
    root = make_cohort(tmp_path, n_images=1)
    store = prepared_store(root)
    image_id = pd.read_csv(root / "metadata/image_metadata.csv").image_id.iloc[0]
    frame = pd.DataFrame({"cell_id": [7], "x": [100.0], "y": [100.0], "cell_type": ["Neoplastic"]})
    store.write("cells", frame, image_id=image_id)
    store.write("tumor_cell_patches", {"patches": np.zeros((1, 64, 64, 3), np.uint8)}, image_id=image_id)
    store.write("mitotic_cells", frame, image_id=image_id)
    index = frame.copy()
    index.attrs["source_mpp"] = (0.125, 0.125)
    extract = MagicMock(return_value=(index, np.zeros((1, 64, 64, 3), np.uint8)))
    classify = MagicMock(return_value=frame.assign(is_mitotic=True))
    segment = MagicMock()
    monkeypatch.setattr(mitoses, "extract_tumor_patches", extract)
    monkeypatch.setattr(mitoses, "classify_mitoses", classify)
    monkeypatch.setattr(cells, "run_cellvit_isolated", segment)
    args = {
        "store": store,
        "slides": {image_id: root / "wsi" / f"{image_id}.svs"},
        "image_metadata": pd.DataFrame({"image_id": [image_id], "image_mpp": [0.125]}),
        "patch_px": 64,
        "target_mpp": 0.25,
        "device": "cpu",
        "overwrite": False,
    }
    return image_id, args, extract, classify, segment


def test_complete_legacy_outputs_are_preserved(tmp_path, monkeypatch):
    image_id, args, extract, classify, segment = _setup(tmp_path, monkeypatch)
    before = {
        artifact: args["store"].path(artifact, image_id=image_id).read_bytes()
        for artifact in ("cells", "tumor_cell_patches", "mitotic_cells")
    }
    ctx = MagicMock()
    assert mitoses._mitoses(image_id, ctx, **args) == "skipped"
    extract.assert_not_called()
    classify.assert_not_called()
    segment.assert_not_called()
    assert "existing outputs retained" in ctx.progress.log.call_args.args[0]
    for artifact, content in before.items():
        assert args["store"].path(artifact, image_id=image_id).read_bytes() == content


def test_explicit_mitosis_overwrite_normalizes_patches_without_changing_cells(tmp_path, monkeypatch):
    image_id, args, extract, classify, segment = _setup(tmp_path, monkeypatch)
    before = args["store"].path("cells", image_id=image_id).read_bytes()
    ctx = MagicMock()

    args["overwrite"] = True
    assert mitoses._mitoses(image_id, ctx, **args) == "completed"

    segment.assert_not_called()
    assert extract.call_args.kwargs == {"patch_px": 64, "target_mpp": 0.25, "image_mpp": 0.125}
    classify.assert_called_once()
    assert args["store"].path("cells", image_id=image_id).read_bytes() == before
    output = args["store"].read("tumor_cell_patches", image_id=image_id)
    np.testing.assert_array_equal(output["source_mpp"], [0.125, 0.125])
    assert args["store"].read("mitotic_cells", image_id=image_id).is_mitotic.tolist() == [True]

    args["overwrite"] = False
    assert mitoses._mitoses(image_id, ctx, **args) == "skipped"
    assert extract.call_count == 1
    args["target_mpp"] = 0.23
    assert mitoses._mitoses(image_id, ctx, **args) == "skipped"
    assert extract.call_count == 1
    args["overwrite"] = True
    assert mitoses._mitoses(image_id, ctx, **args) == "completed"
    assert extract.call_count == 2
    segment.assert_not_called()


def test_mitoses_requires_existing_cells_before_clearing_predictions(tmp_path, monkeypatch):
    image_id, args, extract, _, segment = _setup(tmp_path, monkeypatch)
    args["store"].remove("cells", image_id=image_id)
    with pytest.raises(ValueError, match="requires existing cells"):
        mitoses._mitoses(image_id, MagicMock(), **args)
    assert args["store"].exists("mitotic_cells", image_id=image_id)
    extract.assert_not_called()
    segment.assert_not_called()


def test_failed_mitosis_recompute_preserves_cells_and_clears_completion_marker(tmp_path, monkeypatch):
    image_id, args, extract, classify, _ = _setup(tmp_path, monkeypatch)
    args["overwrite"] = True
    extract.side_effect = ValueError("invalid source MPP")
    before = args["store"].path("cells", image_id=image_id).read_bytes()
    with pytest.raises(ValueError, match="source MPP"):
        mitoses._mitoses(image_id, MagicMock(), **args)
    assert args["store"].path("cells", image_id=image_id).read_bytes() == before
    assert not args["store"].exists("mitotic_cells", image_id=image_id)
    classify.assert_not_called()


def test_missing_predictions_do_not_trigger_segmentation(tmp_path, monkeypatch):
    image_id, args, extract, classify, segment = _setup(tmp_path, monkeypatch)
    args["store"].remove("mitotic_cells", image_id=image_id)
    assert mitoses._mitoses(image_id, MagicMock(), **args) == "completed"
    extract.assert_called_once()
    classify.assert_called_once()
    segment.assert_not_called()


def test_cli_passes_mitosis_options_to_the_new_stage(tmp_path, monkeypatch):
    root = make_cohort(tmp_path, n_images=1)
    prepare = MagicMock()
    monkeypatch.setattr(mitoses, "prep_mitoses", prepare)
    result = CliRunner().invoke(app, [
        "prep", "mitoses", "--dataset", str(root),
        "--output-dir", str(tmp_path / "run"),
        "--target-mpp", "0.23", "--device", "cpu", "--overwrite",
    ])
    assert result.exit_code == 0, result.output
    assert prepare.call_args.kwargs["target_mpp"] == 0.23
    assert prepare.call_args.kwargs["overwrite"] is True
    assert "mitosis_only" not in prepare.call_args.kwargs


def test_mitosis_stage_dispatch_passes_scale(tmp_path, monkeypatch):
    root = make_cohort(tmp_path, n_images=1)
    dispatch = MagicMock()
    monkeypatch.setattr(mitoses, "run_work_units", dispatch)
    mitoses.prep_mitoses(
        datasets=[root], dirs=storage_dirs(root), target_mpp=0.23, device="cpu",
    )
    worker = dispatch.call_args.args[1]
    assert worker.keywords["target_mpp"] == 0.23
    assert "mitosis_only" not in worker.keywords
