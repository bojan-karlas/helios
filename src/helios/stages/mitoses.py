"""Stage: tumor-cell patches and mitotic classification (``helios prep mitoses``).

Consumes existing classified cell coordinates without segmentation or filtering.
Complete existing outputs, including legacy patches, are kept unless overwrite
is explicitly requested.
"""
from __future__ import annotations

from collections.abc import Mapping
from functools import partial
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from helios.components.cells import DEFAULT_MITOSIS_MPP, classify_mitoses, extract_tumor_patches
from helios.data.io import ArtifactStore
from helios.progress import DEFAULT_PROGRESS, Progress
from helios.stages._ray import gpu_reservation
from helios.stages._runtime import (
    DatasetArgs,
    ParallelConfig,
    StorageDirs,
    WorkContext,
    cohort_store,
    resolve_datasets,
    run_work_units,
    select_image_ids,
)
from helios.stages.cells import _mpp_magnification_fallback

DEFAULT_PATCH_PX: int = 64
DEFAULT_DEVICE: str = "cuda"
PATCH_EXTRACTION_VERSION = 1
MITOSIS_OUTPUTS = ("tumor_cell_patches", "mitotic_cells")


def _patches_match(store: ArtifactStore, image_id: str, patch_px: int, target_mpp: float | None) -> bool:
    """Check extraction provenance without loading the patch stack."""
    with h5py.File(store.path("tumor_cell_patches", image_id=image_id), "r") as file:
        if "extraction" not in file:
            return False
        return bool(np.array_equal(
            file["extraction"][()],
            [PATCH_EXTRACTION_VERSION, patch_px, target_mpp if target_mpp is not None else 0.0],
        ))


def prep_mitoses(
    *,
    datasets: DatasetArgs,
    dirs: StorageDirs | None = None,
    parallel: ParallelConfig | None = None,
    patch_px: int = DEFAULT_PATCH_PX,
    target_mpp: float | None = DEFAULT_MITOSIS_MPP,
    device: str = DEFAULT_DEVICE,
    image_ids: list[str] | None = None,
    overwrite: bool = False,
    progress: Progress = DEFAULT_PROGRESS,
) -> None:
    """Extract tumor patches and classify mitoses using existing cells.

    GRAIN CONTRACT: one image per work unit. Existing cell coordinates are
    required and are never modified. New patches default to 0.25 microns per
    pixel; target_mpp=None requests legacy native-pixel extraction. Cohort
    image_mpp takes precedence; missing values trigger a slide-MPP warning.

    Complete outputs are preserved even if their extraction provenance is
    missing or differs. Use overwrite to regenerate both patches and predictions,
    then explicitly regenerate derived cellular features.
    """
    if patch_px <= 0:
        raise ValueError("patch_px must be positive")
    if target_mpp is not None and (not np.isfinite(target_mpp) or target_mpp <= 0):
        raise ValueError("target_mpp must be finite and positive")
    gpu_budget = gpu_reservation(device, parallel)
    for ds in resolve_datasets(datasets, dirs=dirs, produces=("preprocessing",), progress=progress):
        cohort = ds.dataset()
        store = cohort_store(ds, dirs)
        run_work_units(
            select_image_ids(ds, store, image_ids),
            partial(
                _mitoses,
                store=store,
                slides=cohort.slides,
                image_metadata=cohort.image_metadata,
                patch_px=patch_px,
                target_mpp=target_mpp,
                device=device,
                overwrite=overwrite,
            ),
            stage=f"mitoses {ds.name}",
            progress=progress,
            parallel=parallel,
            num_gpus=gpu_budget,
        )


def _mitoses(
    image_id: str,
    ctx: WorkContext,
    *,
    store: ArtifactStore,
    slides: Mapping[str, Path],
    image_metadata: pd.DataFrame,
    patch_px: int,
    target_mpp: float | None,
    device: str,
    overwrite: bool,
) -> str:
    if not store.exists("cells", image_id=image_id):
        raise ValueError(f"prep mitoses requires existing cells for image={image_id}; run prep cells first")
    if not overwrite and all(store.output_exists(a, image_id=image_id) for a in MITOSIS_OUTPUTS):
        if _patches_match(store, image_id, patch_px, target_mpp):
            ctx.progress.log(f"skip mitoses image={image_id} (exists)")
        else:
            ctx.progress.log(
                f"skip mitoses image={image_id} (existing outputs retained; extraction provenance "
                "missing or different; use --overwrite to regenerate)"
            )
        return "skipped"

    cells = store.read("cells", image_id=image_id)
    image_mpp, _ = _mpp_magnification_fallback(image_metadata, image_id)
    # Predictions are the completion marker for the paired patch/classification outputs.
    store.remove("mitotic_cells", image_id=image_id)
    patch_index, patches = extract_tumor_patches(
        str(slides[image_id]), cells, patch_px=patch_px, target_mpp=target_mpp, image_mpp=image_mpp,
    )
    store.write("tumor_cell_patches", {
        "patches": patches,
        "extraction": np.array([
            PATCH_EXTRACTION_VERSION, patch_px, target_mpp if target_mpp is not None else 0.0,
        ]),
        "source_mpp": np.array(patch_index.attrs.get("source_mpp") or [np.nan, np.nan]),
    }, image_id=image_id)
    mitotic = classify_mitoses(patches, patch_index, device=device)
    store.write("mitotic_cells", mitotic, image_id=image_id)
    ctx.progress.log(f"computed mitoses image={image_id}; regenerate cellular features")
    return "completed"
