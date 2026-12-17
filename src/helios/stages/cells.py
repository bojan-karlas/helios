"""Stage: cell segmentation, typing and filtering (``helios prep cells``).

Writes classified cell coordinates. Tumor patches and mitotic classifications
are produced independently by ``helios prep mitoses``.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import partial
from pathlib import Path

import pandas as pd

from helios.components.cells import cluster_based_filtering
from helios.data.io import ArtifactStore
from helios.progress import DEFAULT_PROGRESS, Progress
from helios.stages._runtime import (
    DatasetArgs,
    ParallelConfig,
    StorageDirs,
    WorkContext,
    available_cpu_count,
    available_gpu_count,
    cohort_store,
    resolve_datasets,
    run_cellvit_isolated,
    run_work_units,
    select_image_ids,
)

# -- configurable defaults (source of truth for configs/default.yaml) ----------
DEFAULT_DEVICE: str = "cuda"


def _mpp_magnification_fallback(image_metadata: pd.DataFrame, image_id: str) -> tuple[float | None, int | None]:
    """Look up ``image_mpp`` / ``image_magnification`` for one image.

    Passed to :func:`segment_cells` as a fallback for slides where CellViT
    can't auto-detect MPP/magnification from the WSI itself (see
    ``configs/schema/image_metadata.datadict.yaml`` for these columns).
    """
    row = image_metadata.loc[image_metadata["image_id"].astype(str) == image_id]
    if row.empty:
        return None, None
    mpp = row["image_mpp"].iloc[0] if "image_mpp" in row else None
    magnification = row["image_magnification"].iloc[0] if "image_magnification" in row else None
    return (
        float(mpp) if mpp is not None and pd.notna(mpp) else None,
        int(magnification) if magnification is not None and pd.notna(magnification) else None,
    )


def prep_cells(
    *,
    datasets: DatasetArgs,
    dirs: StorageDirs | None = None,
    parallel: ParallelConfig | None = None,
    device: str = DEFAULT_DEVICE,
    include_background: bool = False,
    image_ids: list[str] | None = None,
    overwrite: bool = False,
    progress: Progress = DEFAULT_PROGRESS,
) -> None:
    """Segment, type and cluster-filter cells for every slide.

    GRAIN CONTRACT: one image per work unit. Existing cell coordinates are
    skipped independently of mitosis outputs. Recomputed cells invalidate saved
    tumor patches and mitotic predictions in the output store. Run prep mitoses
    afterwards, then explicitly regenerate derived cellular features.
    Set include_background to process the entire slide when tissue masking
    misses tissue; this can be substantially slower.
    """
    cfg = parallel or ParallelConfig()
    n_gpus = available_gpu_count() if device.startswith("cuda") else 0
    # CellViT spawns its own CPU pool per slide; bound it to a per-GPU share of the
    # CPU budget and reserve that share from Ray so slides never oversubscribe.
    # (Budgets reflect the coordinator's host; with --ray-address set --max-cpus
    # to the per-node allowance.)
    total_cpus = available_cpu_count(cfg.max_cpus)
    cpus_per_slide = max(4, min(32, total_cpus // max(1, n_gpus)))

    for ds in resolve_datasets(datasets, dirs=dirs, produces=("preprocessing",), progress=progress):
        cohort = ds.dataset()
        store = cohort_store(ds, dirs)
        run_work_units(
            select_image_ids(ds, store, image_ids),
            partial(
                _cells,
                store=store,
                slides=cohort.slides,
                image_metadata=cohort.image_metadata,
                device=device,
                cpus=cpus_per_slide,
                overwrite=overwrite,
                include_background=include_background,
            ),
            stage=f"cells {ds.name}",
            progress=progress,
            parallel=parallel,
            num_cpus=float(min(cpus_per_slide, total_cpus)),
            num_gpus=1.0 if n_gpus > 0 else 0.0,
        )


def _cells(
    image_id: str,
    ctx: WorkContext,
    *,
    store: ArtifactStore,
    slides: Mapping[str, Path],
    image_metadata: pd.DataFrame,
    device: str,
    cpus: int,
    overwrite: bool,
    include_background: bool = False,
) -> str:
    wsi_path = str(slides[image_id])
    if not overwrite and store.output_exists("cells", image_id=image_id):
        ctx.progress.log(f"skip cells image={image_id} (exists)")
        return "skipped"
    image_mpp, image_magnification = _mpp_magnification_fallback(image_metadata, image_id)
    extra = {"include_background": True} if include_background else {}
    cells = run_cellvit_isolated(
        wsi_path,
        device=device,
        image_mpp=image_mpp,
        image_magnification=image_magnification,
        available_cpus=cpus,
        worker_log_path=ctx.log_path,
        **extra,
    )
    cells = cluster_based_filtering(cells)
    store.remove("mitotic_cells", image_id=image_id)
    store.remove("tumor_cell_patches", image_id=image_id)
    store.write("cells", cells, image_id=image_id)
    ctx.progress.log(f"computed cells image={image_id}; regenerate mitoses and cellular features")
    return "completed"
