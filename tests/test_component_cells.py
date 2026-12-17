"""Physical-scale cell patch extraction without model inference."""
import json
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from helios.components.cells import extract_tumor_patches, segment_cells


def _slide(monkeypatch, properties, image=None):
    if image is None:
        image = np.full((256, 256, 3), 150, dtype=np.uint8)
    slide = MagicMock()
    slide.properties = properties
    slide.level_dimensions = [(image.shape[1], image.shape[0])]
    slide.__enter__.return_value = slide

    def read_region(location, level, size):
        assert level == 0
        x, y = location
        w, h = size
        return Image.fromarray(image[y:y + h, x:x + w])

    slide.read_region.side_effect = read_region
    monkeypatch.setattr("helios.components.cells.openslide.OpenSlide", lambda path: slide)
    return slide


def _cells(x=128.4, y=127.6):
    return pd.DataFrame({
        "cell_id": [7, 3, 9],
        "x": [x, x, x],
        "y": [y, y, y],
        "cell_type": ["Neoplastic", "Inflammatory", "Neoplastic"],
    })


@pytest.mark.parametrize(("mpp_x", "mpp_y", "width", "height"), [
    (0.25, 0.25, 64, 64),
    (0.125, 0.125, 128, 128),
    (0.137, 0.137, 117, 117),
    (0.44, 0.44, 36, 36),
    (0.125, 0.5, 128, 32),
])
def test_cell_patches_normalize_physical_field_and_preserve_rows(monkeypatch, mpp_x, mpp_y, width, height):
    slide = _slide(monkeypatch, {"openslide.mpp-x": str(mpp_x), "openslide.mpp-y": str(mpp_y)})
    cells = _cells()
    original = cells.copy()

    index, patches = extract_tumor_patches("slide.svs", cells)

    assert slide.read_region.call_args.args == ((128 - width // 2, 128 - height // 2), 0, (width, height))
    assert abs(width * mpp_x - 16) <= mpp_x / 2
    assert abs(height * mpp_y - 16) <= mpp_y / 2
    assert patches.shape == (2, 64, 64, 3)
    assert patches.dtype == np.uint8
    np.testing.assert_array_equal(patches, 150)
    assert index.cell_id.tolist() == [7, 9]
    pd.testing.assert_frame_equal(index, cells.iloc[[0, 2]].reset_index(drop=True))
    pd.testing.assert_frame_equal(cells, original)


def test_cell_patch_reads_surrounding_tissue_before_resizing(monkeypatch):
    image = np.zeros((256, 256, 3), dtype=np.uint8)
    image[64:192, 64:192] = 200
    image[96:160, 96:160] = 10
    _slide(monkeypatch, {"openslide.mpp-x": "0.125", "openslide.mpp-y": "0.125"}, image)

    _, patches = extract_tumor_patches("slide.svs", _cells())

    expected = Image.fromarray(image[64:192, 64:192]).resize((64, 64), Image.Resampling.BILINEAR)
    np.testing.assert_array_equal(patches[0], np.asarray(expected))
    assert patches[0, 0, 0, 0] == 200
    assert patches[0, 32, 32, 0] == 10


def test_normalized_patch_pads_source_crop_before_resizing(monkeypatch):
    image = np.full((10, 10, 3), 200, dtype=np.uint8)
    slide = _slide(monkeypatch, {}, image)

    _, patches = extract_tumor_patches("slide.svs", _cells(0, 0), patch_px=4, image_mpp=0.125)

    assert slide.read_region.call_args.args == ((0, 0), 0, (4, 4))
    native = np.zeros((8, 8, 3), dtype=np.uint8)
    native[4:, 4:] = 200
    expected = Image.fromarray(native).resize((4, 4), Image.Resampling.BILINEAR)
    np.testing.assert_array_equal(patches[0], np.asarray(expected))


@pytest.mark.parametrize("mpp", [None, "0", "-1", "nan", "inf"])
def test_normalized_patches_require_valid_source_mpp(monkeypatch, mpp):
    properties = {} if mpp is None else {"openslide.mpp-x": mpp, "openslide.mpp-y": mpp}
    slide = _slide(monkeypatch, properties)
    with pytest.raises(ValueError, match="source MPP"):
        extract_tumor_patches("slide.svs", _cells())
    slide.read_region.assert_not_called()


@pytest.mark.parametrize("mpp", [0, -1, float("nan"), float("inf")])
def test_normalized_patches_reject_invalid_cohort_mpp(monkeypatch, mpp):
    _slide(monkeypatch, {"openslide.mpp-x": "0.25", "openslide.mpp-y": "0.25"})
    with pytest.raises(ValueError, match="source MPP"):
        extract_tumor_patches("slide.svs", _cells(), image_mpp=mpp)


def test_cohort_mpp_takes_precedence_over_slide_metadata(monkeypatch, caplog):
    slide = _slide(monkeypatch, {"openslide.mpp-x": "1000", "openslide.mpp-y": "1000"})
    index, _ = extract_tumor_patches("slide.svs", _cells(), image_mpp=0.125)
    assert slide.read_region.call_args.args[2] == (128, 128)
    assert index.attrs["source_mpp"] == (0.125, 0.125)
    assert not caplog.records


def test_missing_cohort_mpp_warns_and_uses_slide_axes(monkeypatch, caplog):
    slide = _slide(monkeypatch, {"openslide.mpp-x": "0.125", "openslide.mpp-y": "0.5"})
    index, _ = extract_tumor_patches("slide.svs", _cells())
    assert slide.read_region.call_args.args[2] == (128, 32)
    assert index.attrs["source_mpp"] == (0.125, 0.5)
    assert "cohort image_mpp is missing" in caplog.text


def test_target_resolution_and_legacy_native_mode(monkeypatch):
    image = np.arange(256 * 256 * 3, dtype=np.uint8).reshape(256, 256, 3)
    slide = _slide(monkeypatch, {}, image)
    _, legacy = extract_tumor_patches("slide.svs", _cells(), target_mpp=None)
    assert slide.read_region.call_args.args[2] == (64, 64)
    assert legacy.shape == (2, 64, 64, 3)
    np.testing.assert_array_equal(legacy[0], image[96:160, 96:160])

    _, normalized = extract_tumor_patches("slide.svs", _cells(), image_mpp=0.25)
    np.testing.assert_array_equal(normalized, legacy)

    extract_tumor_patches("slide.svs", _cells(), target_mpp=0.23, image_mpp=0.25)
    assert slide.read_region.call_args.args[2] == (59, 59)


@pytest.mark.parametrize("target", [0, -1, float("nan"), float("inf")])
def test_invalid_target_resolution_is_rejected(target):
    with pytest.raises(ValueError, match="target_mpp"):
        extract_tumor_patches("slide.svs", _cells(), target_mpp=target)


def test_normalized_extraction_requires_level_zero():
    with pytest.raises(ValueError, match="level=0"):
        extract_tumor_patches("slide.svs", _cells(), level=1)


def test_empty_tumor_input_preserves_output_contract(monkeypatch):
    open_slide = MagicMock()
    monkeypatch.setattr("helios.components.cells.openslide.OpenSlide", open_slide)
    index, patches = extract_tumor_patches("slide.svs", _cells().iloc[[1]])
    assert index.columns.tolist() == ["cell_id", "x", "y", "cell_type"]
    assert patches.shape == (0, 64, 64, 3)
    open_slide.assert_not_called()


@pytest.mark.parametrize("include_background", [False, True])
def test_segmentation_can_process_background_without_changing_default(tmp_path, monkeypatch, include_background):
    detector = MagicMock()
    def process_wsi(**kwargs):
        detection = [{
            "type": "Feature",
            "properties": {"classification": {"name": "Neoplastic"}},
            "geometry": {"type": "MultiPoint", "coordinates": [[10, 20]]},
        }]
        (tmp_path / "cell_detection.geojson").write_text(json.dumps(detection))
    detector.process_wsi.side_effect = process_wsi
    monkeypatch.setattr("helios.components.cells.CellViTInference", lambda **kwargs: detector)
    monkeypatch.setattr("helios.components.cells.SystemConfiguration", MagicMock())
    monkeypatch.setattr("helios.components.cells.ray.shutdown", MagicMock())

    cells = segment_cells("slide.tif", outdir=str(tmp_path), include_background=include_background)

    assert cells[["x", "y"]].values.tolist() == [[10.0, 20.0]]
    args = detector.process_wsi.call_args.kwargs
    if include_background:
        assert args["min_intersection_ratio"] == 0.0
    else:
        assert "min_intersection_ratio" not in args
