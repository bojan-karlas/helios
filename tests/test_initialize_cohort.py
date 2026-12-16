from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

from helios.data.initialize import initialize_cohort
from tests.fixtures import make_cohort

PATIENT_REGEX = r"(?P<patient_id>\d+)(?=[ .-])"


class FakeSlide:
    dimensions = (120, 80)
    properties = {"openslide.mpp-x": "0.25", "openslide.objective-power": "40"}

    def __init__(self, path: str) -> None:
        self.path = path

    def __enter__(self) -> FakeSlide:
        return self

    def __exit__(self, *args: object) -> None:
        return None


@pytest.fixture
def readable_slides(monkeypatch: pytest.MonkeyPatch) -> None:
    import openslide

    monkeypatch.setattr(openslide, "OpenSlide", FakeSlide)


def _raw_folder(path: Path, names: list[str]) -> Path:
    path.mkdir(parents=True)
    for name in names:
        (path / name).parent.mkdir(parents=True, exist_ok=True)
        (path / name).write_bytes(b"slide " + name.encode())
    return path


def test_import_raw_folder_copies_tree_and_generates_metadata(tmp_path: Path, readable_slides: None) -> None:
    raw = _raw_folder(tmp_path / "raw slides", ["batch 1/case 001 slide.svs", "batch 1/case.002-slide.svs"])
    (raw / "batch 1" / "notes.txt").write_text("companion")
    root = tmp_path / "cohort"

    result = initialize_cohort(root, import_from=raw, patient_id_regex=PATIENT_REGEX, create_dataset_yaml=True)

    assert (result.metadata, result.descriptor, result.imported_files) == ("created", "created", 3)
    assert (root / "wsi" / "batch 1" / "case 001 slide.svs").read_bytes() == b"slide batch 1/case 001 slide.svs"
    assert (root / "wsi" / "batch 1" / "notes.txt").is_file()
    assert (raw / "batch 1" / "case 001 slide.svs").is_file()
    metadata = pd.read_csv(root / "metadata" / "image_metadata.csv", dtype=str)
    assert metadata.to_dict("list") == {
        "image_id": ["case 001 slide", "case.002-slide"],
        "image_mpp": ["0.25", "0.25"],
        "image_width": ["120", "120"],
        "image_height": ["80", "80"],
        "image_magnification": ["40", "40"],
        "patient_id": ["001", "002"],
    }
    assert yaml.safe_load((root / "dataset.yaml").read_text()) == {"id": "cohort", "name": "cohort"}


def test_import_from_cohort_copies_metadata_and_descriptor_without_reading_slides(tmp_path: Path) -> None:
    source = make_cohort(tmp_path / "source", n_images=2)
    root = tmp_path / "copy"

    result = initialize_cohort(root, import_from=source)

    assert (result.metadata, result.descriptor) == ("copied", "copied")
    for name in ("metadata/image_metadata.csv", "dataset.yaml"):
        assert (root / name).read_bytes() == (source / name).read_bytes()


def test_symlink_import_resumes_without_recopying(tmp_path: Path, readable_slides: None) -> None:
    raw = _raw_folder(tmp_path / "raw", ["case-001.svs", "case-002.svs"])
    root = tmp_path / "cohort"
    initialize_cohort(root, import_from=raw, symlink=True)
    assert (root / "wsi" / "case-001.svs").resolve() == (raw / "case-001.svs").resolve()

    (root / "wsi" / "case-002.svs").unlink()
    result = initialize_cohort(root, import_from=raw, symlink=True)

    assert (result.imported_files, result.metadata) == (1, "existing")
    assert (root / "wsi" / "case-002.svs").is_symlink()
    assert not list(root.rglob("*.helios-tmp"))


def test_import_never_overwrites_a_differing_file(tmp_path: Path, readable_slides: None) -> None:
    raw = _raw_folder(tmp_path / "raw", ["case-001.svs"])
    root = tmp_path / "cohort"
    (root / "wsi").mkdir(parents=True)
    (root / "wsi" / "case-001.svs").write_bytes(b"other")

    with pytest.raises(ValueError, match="differ from the import source"):
        initialize_cohort(root, import_from=raw)

    assert (root / "wsi" / "case-001.svs").read_bytes() == b"other"
    assert not (root / "metadata").exists()


def test_existing_metadata_is_kept_and_not_read_from_slides(tmp_path: Path) -> None:
    root = make_cohort(tmp_path / "cohort", n_images=2)
    (root / "wsi" / "extra slide.svs").write_bytes(b"unlisted")
    original = (root / "metadata" / "image_metadata.csv").read_bytes()

    result = initialize_cohort(root)

    assert result.metadata == "existing"
    assert (root / "metadata" / "image_metadata.csv").read_bytes() == original
    assert any("1 slide file(s) have no row" in message for message in result.warnings)


def test_metadata_row_without_slide_is_an_error_unless_filtered_out(tmp_path: Path) -> None:
    root = make_cohort(tmp_path / "cohort", n_images=2)
    (root / "wsi" / "FAKE-SKCM-P00001-S01-B1-I1.svs").unlink()

    with pytest.raises(ValueError, match="have no slide file"):
        initialize_cohort(root)

    initialize_cohort(root, where="patient_id == 'P00000'")


def test_metadata_without_wsi_directory_is_only_a_warning(tmp_path: Path) -> None:
    root = make_cohort(tmp_path / "cohort", n_images=2)
    for path in (root / "wsi").iterdir():
        path.unlink()
    (root / "wsi").rmdir()

    result = initialize_cohort(root)

    assert result.metadata == "existing"
    assert any("metadata was not checked" in message for message in result.warnings)


def test_tiff_dimensions_are_read_and_mpp_left_blank(tmp_path: Path) -> None:
    import numpy as np
    import tifffile

    root = tmp_path / "cohort"
    (root / "wsi").mkdir(parents=True)
    tifffile.imwrite(root / "wsi" / "case 001.ome.tif", np.zeros((8, 12), dtype=np.uint8))

    initialize_cohort(root)

    metadata = pd.read_csv(root / "metadata" / "image_metadata.csv")
    assert metadata.loc[0, ["image_id", "image_width", "image_height"]].tolist() == ["case 001", 12, 8]
    assert pd.isna(metadata.loc[0, "image_mpp"])


def test_numeric_identifiers_keep_leading_zeros_when_read(tmp_path: Path) -> None:
    from helios.data.dataset import Dataset
    from helios.data.io import ArtifactStore
    from helios.data.resolver import Dirs, Resolver

    root = tmp_path / "cohort"
    (root / "metadata").mkdir(parents=True)
    pd.DataFrame({"image_id": ["001"], "patient_id": ["0007"]}).to_csv(
        root / "metadata" / "image_metadata.csv", index=False
    )

    for metadata in (Dataset(root).image_metadata, ArtifactStore(Resolver(Dirs.single(root))).read("image_metadata")):
        assert metadata.loc[0, ["image_id", "patient_id"]].tolist() == ["001", "0007"]


def test_patient_regex_must_match_every_slide_before_importing(tmp_path: Path, readable_slides: None) -> None:
    raw = _raw_folder(tmp_path / "raw", ["case-001 a.svs", "case-no-id.svs"])
    root = tmp_path / "cohort"

    with pytest.raises(ValueError, match="did not match 1 slide"):
        initialize_cohort(root, import_from=raw, patient_id_regex=PATIENT_REGEX)

    assert not root.exists()


def test_patient_regex_requires_column_in_existing_metadata(tmp_path: Path) -> None:
    root = make_cohort(tmp_path / "cohort", n_images=2)
    metadata = pd.read_csv(root / "metadata" / "image_metadata.csv").drop(columns="patient_id")
    metadata.to_csv(root / "metadata" / "image_metadata.csv", index=False)

    with pytest.raises(ValueError, match="has no patient_id column"):
        initialize_cohort(root, patient_id_regex=PATIENT_REGEX)


def test_duplicate_slide_stems_are_rejected(tmp_path: Path) -> None:
    root = tmp_path / "cohort"
    (root / "wsi" / "a").mkdir(parents=True)
    (root / "wsi" / "case-001.svs").write_bytes(b"slide")
    (root / "wsi" / "a" / "case-001.ndpi").write_bytes(b"slide")

    with pytest.raises(ValueError, match="duplicate image_id"):
        initialize_cohort(root)

    assert not (root / "metadata").exists()


def test_cohort_union_initializes_datasets_without_metadata(tmp_path: Path, readable_slides: None) -> None:
    from helios.data.resolver import StorageDirs
    from helios.stages.initialize import prep_initialize

    labeled = make_cohort(tmp_path / "labeled", n_images=2)
    unlabeled = tmp_path / "unlabeled"
    _raw_folder(unlabeled / "wsi", ["new-001.svs"])
    cohort = tmp_path / "union.yaml"
    cohort.write_text(yaml.safe_dump({"name": "union", "datasets": [str(labeled), str(unlabeled)]}))

    prep_initialize(datasets=[cohort], dirs=StorageDirs(preprocessing_dir=tmp_path / "pre"))

    assert (unlabeled / "metadata" / "image_metadata.csv").is_file()


def test_cli_initialize_imports_into_dataset(tmp_path: Path, readable_slides: None) -> None:
    from helios.cli.main import app

    raw = _raw_folder(tmp_path / "raw", ["case 001 slide.svs"])
    root = tmp_path / "cohort"

    result = CliRunner().invoke(app, [
        "prep", "initialize", "--dataset", str(root), "--import-from", str(raw),
        "--symlink", "--create-dataset-yaml", "--patient-id-regex", PATIENT_REGEX,
    ])

    assert result.exit_code == 0, (result.output, result.exception)
    assert (root / "wsi" / "case 001 slide.svs").is_symlink()
    assert pd.read_csv(root / "metadata" / "image_metadata.csv", dtype=str).loc[0, "patient_id"] == "001"
    assert (root / "dataset.yaml").is_file()


def test_bare_prep_initializes_first_and_skips_splits_without_labels(
    tmp_path: Path, readable_slides: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from helios.cli.main import app
    from helios.stages import STAGES

    calls: list[str] = []
    for noun in STAGES["prep"]:
        if noun not in {"initialize", "splits"}:
            monkeypatch.setitem(STAGES["prep"], noun, lambda _noun=noun, **kwargs: calls.append(_noun))
    raw = _raw_folder(tmp_path / "raw", ["case-001.svs", "case-002.svs"])
    root = tmp_path / "cohort"

    result = CliRunner().invoke(app, [
        "prep", "--dataset", str(root), "--import-from", str(raw), "--preprocessing-dir", str(tmp_path / "pre"),
    ])

    assert result.exit_code == 0, (result.output, result.exception)
    assert (root / "metadata" / "image_metadata.csv").is_file()
    assert not list(tmp_path.rglob("splits.csv"))
    assert calls == [noun for noun in STAGES["prep"] if noun not in {"initialize", "splits"}]
