"""Cohort initialization: create the files a cohort root is missing.

A cohort root holds ``wsi/``, ``metadata/image_metadata.csv`` and, optionally,
``dataset.yaml``. Initialization never overwrites an existing file. Missing
files are copied from an import source when it provides them, or generated;
existing files are validated and kept as they are. Imports are resumable:
already-imported files are recognized and skipped, so reruns are cheap.
"""
from __future__ import annotations

import math
import os
import re
import shutil
import uuid
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import yaml

from helios.data.dataset import IMAGE_ID, WSI_SUFFIXES, DatasetDescriptor, read_image_metadata, wsi_image_id

METADATA_COLUMNS = (IMAGE_ID, "image_mpp", "image_width", "image_height", "image_magnification")
PATIENT_ID = "patient_id"
IGNORED_DIR = "_ignore"
TEMP_SUFFIX = ".helios-tmp"

FileAction = Literal["created", "copied", "existing", "absent"]


@dataclass(frozen=True)
class InitializationResult:
    root: Path
    image_count: int
    metadata: FileAction
    descriptor: FileAction
    imported_files: int
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class _ImportSource:
    slide_root: Path
    metadata: Path | None
    descriptor: Path | None


def initialize_cohort(
    root: str | Path,
    *,
    import_from: str | Path | None = None,
    symlink: bool = False,
    patient_id_regex: str | None = None,
    create_dataset_yaml: bool = False,
    dataset_id: str | None = None,
    dataset_name: str | None = None,
    where: str | None = None,
) -> InitializationResult:
    """Create a cohort root's missing files and validate the existing ones.

    ``import_from`` is either a cohort root (its ``wsi/`` tree, metadata and
    descriptor are imported) or a plain directory of slides (its whole tree is
    imported into ``wsi/``). ``symlink`` links imported files instead of
    copying them. ``patient_id_regex`` must define a named ``patient_id`` group;
    it fills ``patient_id`` when metadata is generated and is checked against
    existing metadata otherwise. ``where`` limits the missing-slide check to the
    rows a cohort filter selects. All validation happens before any file is
    written.
    """
    root = Path(root).absolute()
    _check_descriptor_options(create_dataset_yaml, dataset_id, dataset_name)
    pattern = _compile_patient_pattern(patient_id_regex) if patient_id_regex is not None else None
    metadata_path = root / "metadata" / "image_metadata.csv"
    descriptor_path = root / "dataset.yaml"
    target_wsi = root / "wsi"
    warnings: list[str] = []

    source: _ImportSource | None = None
    pending: list[Path] = []
    slide_paths: dict[Path, Path] | None
    if import_from is not None:
        source = _import_source(Path(import_from).absolute(), root)
        source_files = _tree_files(source.slide_root)
        if not any(_is_wsi(rel) for rel in source_files):
            raise ValueError(f"No supported whole-slide images found under {source.slide_root}.")
        pending = _pending_imports(source.slide_root, target_wsi, source_files)
        imported = set(source_files)
        existing_files = set(_tree_files(target_wsi)) if target_wsi.is_dir() else set()
        slide_paths = {
            rel: (source.slide_root / rel if rel in imported else target_wsi / rel)
            for rel in sorted(existing_files | imported) if _is_wsi(rel)
        }
    elif not root.is_dir():
        raise ValueError(f"Cohort directory does not exist: {root}")
    elif not target_wsi.is_dir():
        if not metadata_path.is_file():
            raise ValueError(
                f"{root} has no wsi/ directory. To build a cohort from a folder of slides, "
                "import it into a new cohort root with --import-from."
            )
        warnings.append(f"{target_wsi} does not exist; metadata was not checked against slide files.")
        slide_paths = None
    else:
        slide_paths = {rel: target_wsi / rel for rel in _tree_files(target_wsi) if _is_wsi(rel)}

    image_ids: dict[str, Path] = {}
    if slide_paths is not None:
        counts = Counter(wsi_image_id(rel) for rel in slide_paths)
        duplicates = sorted(image_id for image_id, count in counts.items() if count > 1)
        if duplicates:
            raise ValueError(f"Slide filename stems must be unique; duplicate image_id values: {duplicates[:5]}")
        image_ids = {wsi_image_id(rel): path for rel, path in slide_paths.items()}

    metadata_action: FileAction
    metadata_bytes: bytes | None = None
    known_metadata = metadata_path if metadata_path.is_file() else source.metadata if source is not None else None
    if known_metadata is not None:
        metadata_action = "existing" if known_metadata == metadata_path else "copied"
        metadata = read_image_metadata(known_metadata)
        checked_slides = image_ids if slide_paths is not None else None
        warnings.extend(_validate_metadata(metadata, known_metadata, checked_slides, where))
        warnings.extend(_check_patient_ids(metadata, known_metadata, pattern))
        if metadata_action == "copied":
            metadata_bytes = known_metadata.read_bytes()
    else:
        if not image_ids:
            raise ValueError(f"No supported whole-slide images found under {target_wsi}.")
        rows = [_read_slide_metadata(path, image_id) for image_id, path in image_ids.items()]
        columns = list(METADATA_COLUMNS)
        if pattern is not None:
            unmatched = [row[IMAGE_ID] for row in rows if _match_patient(pattern, row[IMAGE_ID]) is None]
            if unmatched:
                raise ValueError(
                    f"The patient ID regex did not match {len(unmatched)} slide filename stem(s), "
                    f"e.g. {unmatched[0]!r}; no files were changed."
                )
            for row in rows:
                row[PATIENT_ID] = _match_patient(pattern, row[IMAGE_ID])
            columns.append(PATIENT_ID)
        metadata_action = "created"
        metadata_bytes = pd.DataFrame(rows, columns=columns).to_csv(index=False).encode("utf-8")

    descriptor_action: FileAction
    descriptor_bytes: bytes | None = None
    if descriptor_path.is_file():
        descriptor_action = "existing"
        if dataset_id is not None or dataset_name is not None:
            warnings.append(f"{descriptor_path} already exists; dataset ID and name options were not applied.")
    elif source is not None and source.descriptor is not None:
        if dataset_id is not None or dataset_name is not None:
            raise ValueError(
                "The import source has a dataset.yaml, which is copied as-is; edit the copy instead of "
                "passing a dataset ID or name."
            )
        descriptor_action = "copied"
        descriptor_bytes = source.descriptor.read_bytes()
    elif create_dataset_yaml:
        descriptor_action = "created"
        descriptor = {"id": dataset_id or root.name, "name": dataset_name or root.name}
        descriptor_bytes = yaml.safe_dump(descriptor, sort_keys=False).encode("utf-8")
    else:
        descriptor_action = "absent"

    if source is not None:
        for rel in pending:
            _place(source.slide_root / rel, target_wsi / rel, symlink=symlink)
    if metadata_bytes is not None:
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        _write_new(metadata_path, metadata_bytes)
    if descriptor_bytes is not None:
        _write_new(descriptor_path, descriptor_bytes)

    return InitializationResult(
        root=root,
        image_count=len(image_ids),
        metadata=metadata_action,
        descriptor=descriptor_action,
        imported_files=len(pending),
        warnings=tuple(warnings),
    )


def _check_descriptor_options(create: bool, dataset_id: str | None, dataset_name: str | None) -> None:
    if not create and (dataset_id is not None or dataset_name is not None):
        raise ValueError("A dataset ID or name requires creating dataset.yaml (--create-dataset-yaml).")
    for label, value in (("dataset ID", dataset_id), ("dataset name", dataset_name)):
        if value is not None and not value.strip():
            raise ValueError(f"The {label} must not be empty.")


def _compile_patient_pattern(pattern: str) -> re.Pattern[str]:
    try:
        compiled = re.compile(pattern)
    except re.error as exc:
        raise ValueError(f"Invalid patient ID regex: {exc}") from exc
    if PATIENT_ID not in compiled.groupindex:
        raise ValueError("The patient ID regex must define a named 'patient_id' capture group.")
    return compiled


def _match_patient(pattern: re.Pattern[str], image_id: str) -> str | None:
    match = pattern.search(image_id)
    if match is None:
        return None
    return match.group(PATIENT_ID) or None


def _import_source(source: Path, root: Path) -> _ImportSource:
    if not source.is_dir():
        raise ValueError(f"Import source directory does not exist: {source}")
    resolved_source, resolved_root = source.resolve(), root.resolve()
    if resolved_source.is_relative_to(resolved_root) or resolved_root.is_relative_to(resolved_source):
        raise ValueError("The import source and the cohort root must be separate directories.")
    if (source / "wsi").is_dir():
        metadata = source / "metadata" / "image_metadata.csv"
        descriptor = source / "dataset.yaml"
        if descriptor.is_file():
            DatasetDescriptor.load(source)
        return _ImportSource(
            slide_root=source / "wsi",
            metadata=metadata if metadata.is_file() else None,
            descriptor=descriptor if descriptor.is_file() else None,
        )
    markers = [name for name in ("metadata", "dataset.yaml") if (source / name).exists()]
    if markers:
        raise ValueError(f"{source} has {markers} but no wsi/ directory; it looks like an incomplete cohort.")
    return _ImportSource(slide_root=source, metadata=None, descriptor=None)


def _tree_files(root: Path) -> list[Path]:
    """Relative paths of all files under ``root``, skipping ``_ignore`` dirs and import temp files."""
    def scan_error(error: OSError) -> None:
        raise error

    files: list[Path] = []
    for folder, directories, filenames in os.walk(root, onerror=scan_error):
        directories[:] = [name for name in directories if name != IGNORED_DIR]
        for name in filenames:
            path = Path(folder) / name
            if not name.endswith(TEMP_SUFFIX) and path.is_file():
                files.append(path.relative_to(root))
    return sorted(files)


def _is_wsi(path: Path) -> bool:
    return path.suffix.lower() in WSI_SUFFIXES


def _pending_imports(slide_root: Path, target_wsi: Path, files: Iterable[Path]) -> list[Path]:
    """Files still to import; raise if any destination exists but differs from its source."""
    pending: list[Path] = []
    conflicts: list[Path] = []
    for rel in files:
        source, destination = slide_root / rel, target_wsi / rel
        if not (destination.exists() or destination.is_symlink()):
            pending.append(rel)
        elif destination.resolve() == source.resolve():
            continue
        elif destination.is_symlink() or destination.stat().st_size != source.stat().st_size:
            conflicts.append(rel)
    if conflicts:
        raise ValueError(
            f"{len(conflicts)} file(s) under {target_wsi} differ from the import source "
            f"(e.g. {str(conflicts[0])!r}); nothing was overwritten."
        )
    return pending


def _place(source: Path, destination: Path, *, symlink: bool) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if symlink:
        try:
            os.symlink(source, destination)
        except FileExistsError as exc:
            raise ValueError(f"Refusing to overwrite existing file: {destination}") from exc
        return
    temp = _temp_sibling(destination)
    try:
        shutil.copy2(source, temp)
        _publish(temp, destination)
    finally:
        temp.unlink(missing_ok=True)


def _write_new(path: Path, data: bytes) -> None:
    temp = _temp_sibling(path)
    try:
        temp.write_bytes(data)
        _publish(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _temp_sibling(path: Path) -> Path:
    return path.parent / f".{path.name}.{uuid.uuid4().hex}{TEMP_SUFFIX}"


def _publish(temp: Path, destination: Path) -> None:
    """Move a finished temp file into place without replacing an existing file."""
    try:
        os.link(temp, destination)
    except FileExistsError as exc:
        raise ValueError(f"Refusing to overwrite existing file: {destination}") from exc
    except OSError:
        # Filesystems without hard links: fall back to a checked rename.
        if destination.exists() or destination.is_symlink():
            raise ValueError(f"Refusing to overwrite existing file: {destination}") from None
        os.replace(temp, destination)


def _validate_metadata(
    metadata: pd.DataFrame, path: Path, slides: dict[str, Path] | None, where: str | None
) -> list[str]:
    if IMAGE_ID not in metadata:
        raise ValueError(f"{path} is missing the image_id column.")
    ids = metadata[IMAGE_ID]
    if ids.isna().any() or ids.duplicated().any():
        raise ValueError(f"{path} has empty or duplicate image_id values.")
    if slides is None:
        return []
    selected = metadata.query(where) if where else metadata
    missing = sorted(set(selected[IMAGE_ID].astype(str)) - set(slides))
    if missing:
        raise ValueError(f"{len(missing)} image_id value(s) in {path} have no slide file, e.g. {missing[0]!r}.")
    extra = len(set(slides) - set(ids.astype(str)))
    if extra:
        return [f"{extra} slide file(s) have no row in {path} and will not be processed."]
    return []


def _check_patient_ids(metadata: pd.DataFrame, path: Path, pattern: re.Pattern[str] | None) -> list[str]:
    if pattern is None:
        return []
    if PATIENT_ID not in metadata:
        raise ValueError(
            f"A patient ID regex was given, but {path} has no patient_id column. Existing metadata is "
            "never modified; add the column yourself, or remove the file so it is regenerated."
        )
    differing = sum(
        _match_patient(pattern, str(image_id)) != (None if pd.isna(patient_id) else str(patient_id))
        for image_id, patient_id in zip(metadata[IMAGE_ID], metadata[PATIENT_ID], strict=True)
    )
    if differing:
        return [f"{differing} patient_id value(s) in {path} differ from the patient ID regex; kept as they are."]
    return []


def _read_slide_metadata(path: Path, image_id: str) -> dict[str, Any]:
    row: dict[str, Any] = dict.fromkeys(METADATA_COLUMNS)
    row[IMAGE_ID] = image_id
    try:
        if path.suffix.lower() in {".tif", ".tiff"}:
            from tifffile import TiffFile

            with TiffFile(path) as tif:
                shape = tif.series[0].shape
            if len(shape) < 2:
                raise ValueError("fewer than two image dimensions")
            row["image_height"], row["image_width"] = int(shape[0]), int(shape[1])
            return row

        from openslide import OpenSlide

        with OpenSlide(str(path)) as slide:
            width, height = slide.dimensions
            properties = slide.properties
            row["image_width"], row["image_height"] = int(width), int(height)
            row["image_mpp"] = _positive_float(properties.get("openslide.mpp-x"), "openslide.mpp-x")
            row["image_magnification"] = _positive_integer(
                properties.get("openslide.objective-power"), "openslide.objective-power"
            )
    except Exception as exc:
        raise ValueError(f"Could not read slide metadata from {path}: {exc}") from exc
    return row


def _positive_float(raw: object, key: str) -> float | None:
    if raw is None or raw == "":
        return None
    if isinstance(raw, bool) or not isinstance(raw, (str, int, float)):
        raise ValueError(f"invalid {key} value")
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"invalid {key} value") from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"invalid {key} value")
    return value


def _positive_integer(raw: object, key: str) -> int | None:
    value = _positive_float(raw, key)
    if value is None:
        return None
    if not value.is_integer():
        raise ValueError(f"non-integer {key} value")
    return int(value)
