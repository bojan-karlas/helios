"""``helios prep <noun>`` -- derive data artifacts (no model fitting).

Bare ``helios prep`` runs every prep noun in order (initialize -> splits ->
thumbnails -> tiles -> augment -> tile-features -> cells -> mitoses ->
cell-features) using
config/default parameters; ``splits`` is skipped when the metadata cannot
support it. A noun runs just that stage with its own flags. Each command
resolves effective parameters (defaults + ``--config`` + flags), builds a
console Progress, and calls the importable stage function.
"""
from __future__ import annotations

from pathlib import Path

import typer

from helios.cli._common import (
    LOGS_DIR,
    MAX_CPUS,
    MODELS_DIR,
    OUTPUT_DIR,
    PREPROCESSING_DIR,
    RAY_ADDRESS,
    RESULTS_DIR,
    RUN_TAG,
    SPLITS_FILE,
    csv,
    csv_floats,
    prepare_invocation,
)

prep_app = typer.Typer(add_completion=False, help="Derive data artifacts (no fitting).")

_DATASET = typer.Option(..., "--dataset", help="Cohort root(s) or cohort file(s); repeatable or comma-separated.")
_DATASET_GROUP = typer.Option(
    None,
    "--dataset",
    help="Cohort root(s) or cohort file(s); repeatable or comma-separated. Required for bare `helios prep`.",
)
_CONFIG = typer.Option(None, "--config", "-c", help="Override config YAML.")
_OVERWRITE = typer.Option(False, "--overwrite", help="Re-derive even if outputs exist.")
_IMPORT_FROM = typer.Option(
    None,
    "--import-from",
    help="Import slides into the dataset's wsi/ from this directory (a cohort root also supplies its metadata "
    "and dataset.yaml). Requires exactly one dataset.",
)


@prep_app.callback(invoke_without_command=True)
def prep_all(
    ctx: typer.Context,
    dataset: list[str] = _DATASET_GROUP,
    import_from: Path | None = _IMPORT_FROM,
    preprocessing_dir: Path | None = PREPROCESSING_DIR,
    models_dir: Path | None = MODELS_DIR,
    results_dir: Path | None = RESULTS_DIR,
    logs_dir: Path | None = LOGS_DIR,
    run_tag: str | None = RUN_TAG,
    ray_address: str | None = RAY_ADDRESS,
    max_cpus: int | None = MAX_CPUS,
    output_dir: Path | None = OUTPUT_DIR,
    config: Path | None = _CONFIG,
    overwrite: bool = _OVERWRITE,
) -> None:
    """Run every prep stage in order, starting with cohort initialization.

    ``splits`` is skipped with a warning when the metadata lacks its grouping or
    stratification columns (e.g. an unlabeled inference cohort).
    """
    if ctx.invoked_subcommand is not None:
        return
    if not dataset:
        raise typer.BadParameter("at least one --dataset is required", param_hint="--dataset")
    from helios.config.stage_config import load_stage_params
    from helios.stages import STAGES

    invocation = prepare_invocation(
        dataset,
        preprocessing_dir=preprocessing_dir,
        models_dir=models_dir,
        results_dir=results_dir,
        ray_address=ray_address,
        max_cpus=max_cpus,
        logs_dir=logs_dir,
        run_tag=run_tag, output_dir=output_dir,
    )
    if any(
        invocation.dirs.preprocessing_dir is None and ds.preprocessing_dir is None
        for ds in invocation.datasets
    ):
        raise typer.BadParameter(
            "Full prep requires --preprocessing-dir (or preprocessing_dir in each dataset entry): "
            "its stages exchange saved artifacts. --output-dir does not select preprocessing storage."
        )
    progress = invocation.progress()
    runtime_args: dict[str, dict[str, object]] = {
        "initialize": {"import_from": import_from},
        "splits": {"required": False},
    }
    for noun, stage in STAGES["prep"].items():
        params = load_stage_params("prep", noun, config_path=config)
        stage(
            datasets=invocation.datasets, dirs=invocation.dirs, parallel=invocation.parallel,
            overwrite=overwrite, progress=progress, **params, **runtime_args.get(noun, {}),
        )
    typer.echo("prep: done")


@prep_app.command("initialize")
def initialize(
    dataset: list[str] = _DATASET,
    import_from: Path | None = _IMPORT_FROM,
    symlink: bool = typer.Option(False, "--symlink", help="Symlink imported files instead of copying them."),
    patient_id_regex: str | None = typer.Option(
        None,
        "--patient-id-regex",
        help="Regex over each filename stem with a named (?P<patient_id>...) group; fills patient_id when "
        "metadata is generated.",
    ),
    create_dataset_yaml: bool = typer.Option(
        False, "--create-dataset-yaml", help="Create a minimal dataset.yaml when none exists or is imported."
    ),
    dataset_id: str | None = typer.Option(None, "--dataset-id", help="Created descriptor ID (default: dir name)."),
    dataset_name: str | None = typer.Option(
        None, "--dataset-name", help="Created descriptor name (default: dir name)."
    ),
    preprocessing_dir: Path | None = PREPROCESSING_DIR,
    models_dir: Path | None = MODELS_DIR,
    results_dir: Path | None = RESULTS_DIR,
    logs_dir: Path | None = LOGS_DIR,
    run_tag: str | None = RUN_TAG,
    ray_address: str | None = RAY_ADDRESS,
    max_cpus: int | None = MAX_CPUS,
    output_dir: Path | None = OUTPUT_DIR,
    config: Path | None = _CONFIG,
) -> None:
    """Create missing cohort files: import slides, generate metadata, scaffold dataset.yaml.

    Existing metadata, descriptors and slide files are never overwritten.
    """
    from helios.config.stage_config import load_stage_params
    from helios.stages.initialize import prep_initialize

    invocation = prepare_invocation(
        dataset,
        preprocessing_dir=preprocessing_dir,
        models_dir=models_dir,
        results_dir=results_dir,
        ray_address=ray_address,
        max_cpus=max_cpus,
        logs_dir=logs_dir,
        run_tag=run_tag, output_dir=output_dir,
    )
    overrides = {
        "symlink": True if symlink else None,
        "patient_id_regex": patient_id_regex,
        "create_dataset_yaml": True if create_dataset_yaml else None,
    }
    params = load_stage_params("prep", "initialize", config_path=config, overrides=overrides)
    prep_initialize(
        datasets=invocation.datasets, dirs=invocation.dirs, parallel=invocation.parallel,
        progress=invocation.progress(),
        import_from=import_from, dataset_id=dataset_id, dataset_name=dataset_name,
        **params,
    )
    typer.echo("prep initialize: done")


@prep_app.command("splits")
def splits(
    dataset: list[str] = _DATASET,
    preprocessing_dir: Path | None = PREPROCESSING_DIR,
    models_dir: Path | None = MODELS_DIR,
    results_dir: Path | None = RESULTS_DIR,
    splits_file: Path | None = SPLITS_FILE,
    logs_dir: Path | None = LOGS_DIR,
    run_tag: str | None = RUN_TAG,
    ray_address: str | None = RAY_ADDRESS,
    max_cpus: int | None = MAX_CPUS,
    output_dir: Path | None = OUTPUT_DIR,
    n_folds: int | None = typer.Option(None, "--n-folds", help="Number of CV folds."),
    val_fraction: float | None = typer.Option(
        None, "--val-fraction", help="Fraction of each fold's train rows carved off as val."
    ),
    stratify_by: str | None = typer.Option(
        None, "--stratify-by", help="Comma list of columns to stratify on (joint key if >1)."
    ),
    group_by: str | None = typer.Option(
        None,
        "--group-by",
        help="Column kept within one fold (e.g. patient_id). To disable grouping (no CLI"
        " override for 'None' -- flags can't distinguish unset from explicit-None), use a"
        " --config YAML with 'group_by: null' instead.",
    ),
    seed: int | None = typer.Option(None, "--seed", help="RNG seed."),
    config: Path | None = _CONFIG,
    overwrite: bool = _OVERWRITE,
) -> None:
    """Generate cross-validation splits for a training cohort."""
    from helios.config.stage_config import load_stage_params
    from helios.stages.splits import prep_splits

    invocation = prepare_invocation(
        dataset,
        preprocessing_dir=preprocessing_dir,
        models_dir=models_dir,
        results_dir=results_dir,
        splits_file=splits_file,
        ray_address=ray_address,
        max_cpus=max_cpus,
        logs_dir=logs_dir,
        run_tag=run_tag, output_dir=output_dir,
    )
    overrides = {
        "n_folds": n_folds,
        "val_fraction": val_fraction,
        "stratify_by": csv(stratify_by),
        "group_by": group_by,
        "seed": seed,
    }
    params = load_stage_params("prep", "splits", config_path=config, overrides=overrides)
    prep_splits(
        datasets=invocation.datasets, dirs=invocation.dirs, parallel=invocation.parallel, overwrite=overwrite,
        progress=invocation.progress(),
        **params,
    )
    typer.echo("prep splits: done")


@prep_app.command("thumbnails")
def thumbnails(
    dataset: list[str] = _DATASET,
    preprocessing_dir: Path | None = PREPROCESSING_DIR,
    models_dir: Path | None = MODELS_DIR,
    results_dir: Path | None = RESULTS_DIR,
    logs_dir: Path | None = LOGS_DIR,
    run_tag: str | None = RUN_TAG,
    ray_address: str | None = RAY_ADDRESS,
    max_cpus: int | None = MAX_CPUS,
    output_dir: Path | None = OUTPUT_DIR,
    max_size: int | None = typer.Option(None, "--max-size", help="Thumbnail longest-edge pixels."),
    config: Path | None = _CONFIG,
    overwrite: bool = _OVERWRITE,
) -> None:
    """Extract a low-resolution thumbnail per slide."""
    from helios.config.stage_config import load_stage_params
    from helios.stages.thumbnails import prep_thumbnails

    invocation = prepare_invocation(
        dataset,
        preprocessing_dir=preprocessing_dir,
        models_dir=models_dir,
        results_dir=results_dir,
        ray_address=ray_address,
        max_cpus=max_cpus,
        logs_dir=logs_dir,
        run_tag=run_tag, output_dir=output_dir,
    )
    params = load_stage_params("prep", "thumbnails", config_path=config, overrides={"max_size": max_size})
    prep_thumbnails(
        datasets=invocation.datasets, dirs=invocation.dirs, parallel=invocation.parallel, overwrite=overwrite,
        progress=invocation.progress(),
        **params,
    )
    typer.echo("prep thumbnails: done")


@prep_app.command("tiles")
def tiles(
    dataset: list[str] = _DATASET,
    preprocessing_dir: Path | None = PREPROCESSING_DIR,
    models_dir: Path | None = MODELS_DIR,
    results_dir: Path | None = RESULTS_DIR,
    logs_dir: Path | None = LOGS_DIR,
    run_tag: str | None = RUN_TAG,
    ray_address: str | None = RAY_ADDRESS,
    max_cpus: int | None = MAX_CPUS,
    output_dir: Path | None = OUTPUT_DIR,
    size_mm: str | None = typer.Option(None, "--size-mm", help="Comma list of resolutions."),
    tile_px: int | None = typer.Option(None, "--tile-px", help="Tile edge length in pixels."),
    stride_fraction: float | None = typer.Option(
        None, "--stride-fraction", help="Grid stride as a fraction of tile width (0.5 gives 50% overlap)."
    ),
    background_mask_only: bool | None = typer.Option(
        None, "--background-mask-only/--no-background-mask-only",
        help="Segment thumbnails into debug masks only; leave tile pixels, geometry, and background tables unchanged.",
    ),
    config: Path | None = _CONFIG,
    overwrite: bool = _OVERWRITE,
) -> None:
    """Tile each slide and flag background tiles."""
    from helios.config.stage_config import load_stage_params
    from helios.stages.tiles import prep_tiles

    invocation = prepare_invocation(
        dataset,
        preprocessing_dir=preprocessing_dir,
        models_dir=models_dir,
        results_dir=results_dir,
        ray_address=ray_address,
        max_cpus=max_cpus,
        logs_dir=logs_dir,
        run_tag=run_tag, output_dir=output_dir,
    )
    overrides = {
        "size_mm": csv_floats(size_mm),
        "tile_px": tile_px,
        "stride_fraction": stride_fraction,
        "background_mask_only": background_mask_only,
    }
    params = load_stage_params("prep", "tiles", config_path=config, overrides=overrides)
    prep_tiles(
        datasets=invocation.datasets, dirs=invocation.dirs, parallel=invocation.parallel, overwrite=overwrite,
        progress=invocation.progress(),
        **params,
    )
    typer.echo("prep tiles: done")


@prep_app.command("augment")
def augment(
    dataset: list[str] = _DATASET,
    preprocessing_dir: Path | None = PREPROCESSING_DIR,
    models_dir: Path | None = MODELS_DIR,
    results_dir: Path | None = RESULTS_DIR,
    logs_dir: Path | None = LOGS_DIR,
    run_tag: str | None = RUN_TAG,
    ray_address: str | None = RAY_ADDRESS,
    max_cpus: int | None = MAX_CPUS,
    output_dir: Path | None = OUTPUT_DIR,
    method: str | None = typer.Option(None, "--method", help="Augmentation method (default: cyclegan)."),
    source: str | None = typer.Option(None, "--source", help="Optional CycleGAN source stain domain."),
    target: str | None = typer.Option(None, "--target", help="Comma list of stain targets."),
    checkpoint: str | None = typer.Option(
        None, "--checkpoint", help="Comma list of user-trained MultiStain-CycleGAN G_A checkpoints."
    ),
    stain_model_dir: Path | None = typer.Option(
        None, "--stain-model-dir", help="Root for <target>/latest_net_G_A.pth checkpoint lookup."
    ),
    augmentation_dir: Path | None = typer.Option(
        None, "--augmentation-dir", help="Augmentation directory; requires one dataset and one explicit target."
    ),
    size_mm: str | None = typer.Option(None, "--size-mm", help="Comma list of resolutions."),
    model: str | None = typer.Option(None, "--model", help="Comma list of foundation models."),
    augmentation_batch_size: int | None = typer.Option(
        None, "--augmentation-batch-size", help="Tiles per CycleGAN forward pass."
    ),
    device: str | None = typer.Option(None, "--device", help="Torch device (cuda, cpu)."),
    config: Path | None = _CONFIG,
    overwrite: bool = _OVERWRITE,
) -> None:
    """Stain-augment tiles and extract augmented features."""
    from helios.config.stage_config import load_stage_params
    from helios.stages.augment import prep_augment

    invocation = prepare_invocation(
        dataset,
        preprocessing_dir=preprocessing_dir,
        models_dir=models_dir,
        results_dir=results_dir,
        ray_address=ray_address,
        max_cpus=max_cpus,
        logs_dir=logs_dir,
        run_tag=run_tag, output_dir=output_dir,
    )
    overrides = {
        "method": method,
        "source": source,
        "target": csv(target),
        "checkpoint": csv(checkpoint),
        "stain_model_dir": stain_model_dir,
        "augmentation_dir": str(augmentation_dir.absolute()) if augmentation_dir is not None else None,
        "size_mm": csv_floats(size_mm),
        "model": csv(model),
        "augmentation_batch_size": augmentation_batch_size,
        "device": device,
    }
    params = load_stage_params("prep", "augment", config_path=config, overrides=overrides)
    prep_augment(
        datasets=invocation.datasets, dirs=invocation.dirs, parallel=invocation.parallel, overwrite=overwrite,
        progress=invocation.progress(),
        **params,
    )
    typer.echo("prep augment: done")


@prep_app.command("tile-features")
def tile_features(
    dataset: list[str] = _DATASET,
    preprocessing_dir: Path | None = PREPROCESSING_DIR,
    models_dir: Path | None = MODELS_DIR,
    results_dir: Path | None = RESULTS_DIR,
    logs_dir: Path | None = LOGS_DIR,
    run_tag: str | None = RUN_TAG,
    ray_address: str | None = RAY_ADDRESS,
    max_cpus: int | None = MAX_CPUS,
    output_dir: Path | None = OUTPUT_DIR,
    size_mm: str | None = typer.Option(None, "--size-mm", help="Comma list of resolutions, e.g. 0.25,0.5."),
    model: str | None = typer.Option(None, "--model", help="Comma list of foundation models."),
    batch_size: int | None = typer.Option(None, "--batch-size", help="Tiles per forward pass."),
    device: str | None = typer.Option(None, "--device", help="Torch device (cuda, cpu)."),
    config: Path | None = _CONFIG,
    overwrite: bool = _OVERWRITE,
) -> None:
    """Extract foundation tile features for staged tiles."""
    from helios.config.stage_config import load_stage_params
    from helios.stages.tile_features import prep_tile_features

    invocation = prepare_invocation(
        dataset,
        preprocessing_dir=preprocessing_dir,
        models_dir=models_dir,
        results_dir=results_dir,
        ray_address=ray_address,
        max_cpus=max_cpus,
        logs_dir=logs_dir,
        run_tag=run_tag, output_dir=output_dir,
    )
    overrides = {"size_mm": csv_floats(size_mm), "model": csv(model), "batch_size": batch_size, "device": device}
    params = load_stage_params("prep", "tile-features", config_path=config, overrides=overrides)
    prep_tile_features(
        datasets=invocation.datasets, dirs=invocation.dirs, parallel=invocation.parallel, overwrite=overwrite,
        progress=invocation.progress(),
        **params,
    )
    typer.echo("prep tile-features: done")


@prep_app.command("cells")
def cells(
    dataset: list[str] = _DATASET,
    preprocessing_dir: Path | None = PREPROCESSING_DIR,
    models_dir: Path | None = MODELS_DIR,
    results_dir: Path | None = RESULTS_DIR,
    logs_dir: Path | None = LOGS_DIR,
    run_tag: str | None = RUN_TAG,
    ray_address: str | None = RAY_ADDRESS,
    max_cpus: int | None = MAX_CPUS,
    output_dir: Path | None = OUTPUT_DIR,
    device: str | None = typer.Option(None, "--device", help="Torch device (cuda, cpu)."),
    include_background: bool | None = typer.Option(
        None, "--include-background/--no-include-background",
        help="Process the entire slide when tissue masking misses tissue; much slower.",
    ),
    config: Path | None = _CONFIG,
    overwrite: bool = _OVERWRITE,
) -> None:
    """Segment, type and cluster-filter cells without mitosis processing."""
    from helios.config.stage_config import load_stage_params
    from helios.stages.cells import prep_cells

    invocation = prepare_invocation(
        dataset,
        preprocessing_dir=preprocessing_dir,
        models_dir=models_dir,
        results_dir=results_dir,
        ray_address=ray_address,
        max_cpus=max_cpus,
        logs_dir=logs_dir,
        run_tag=run_tag, output_dir=output_dir,
    )
    overrides = {"device": device, "include_background": include_background}
    params = load_stage_params("prep", "cells", config_path=config, overrides=overrides)
    prep_cells(
        datasets=invocation.datasets, dirs=invocation.dirs, parallel=invocation.parallel, overwrite=overwrite,
        progress=invocation.progress(),
        **params,
    )
    typer.echo("prep cells: done")


@prep_app.command("mitoses")
def mitoses(
    dataset: list[str] = _DATASET,
    preprocessing_dir: Path | None = PREPROCESSING_DIR,
    models_dir: Path | None = MODELS_DIR,
    results_dir: Path | None = RESULTS_DIR,
    logs_dir: Path | None = LOGS_DIR,
    run_tag: str | None = RUN_TAG,
    ray_address: str | None = RAY_ADDRESS,
    max_cpus: int | None = MAX_CPUS,
    output_dir: Path | None = OUTPUT_DIR,
    patch_px: int | None = typer.Option(None, "--patch-px", min=1, help="Output tumor patch edge length in pixels."),
    target_mpp: float | None = typer.Option(
        None, "--target-mpp", help="Cell patch microns per pixel (default: 0.25).",
    ),
    device: str | None = typer.Option(None, "--device", help="Torch device (cuda, cpu)."),
    config: Path | None = _CONFIG,
    overwrite: bool = _OVERWRITE,
) -> None:
    """Extract tumor patches and classify mitoses using existing cells."""
    from helios.config.stage_config import load_stage_params
    from helios.stages.mitoses import prep_mitoses

    invocation = prepare_invocation(
        dataset,
        preprocessing_dir=preprocessing_dir,
        models_dir=models_dir,
        results_dir=results_dir,
        ray_address=ray_address,
        max_cpus=max_cpus,
        logs_dir=logs_dir,
        run_tag=run_tag, output_dir=output_dir,
    )
    overrides = {"patch_px": patch_px, "target_mpp": target_mpp, "device": device}
    params = load_stage_params("prep", "mitoses", config_path=config, overrides=overrides)
    prep_mitoses(
        datasets=invocation.datasets, dirs=invocation.dirs, parallel=invocation.parallel, overwrite=overwrite,
        progress=invocation.progress(),
        **params,
    )
    typer.echo("prep mitoses: done")


@prep_app.command("cell-features")
def cell_features(
    dataset: list[str] = _DATASET,
    preprocessing_dir: Path | None = PREPROCESSING_DIR,
    models_dir: Path | None = MODELS_DIR,
    results_dir: Path | None = RESULTS_DIR,
    logs_dir: Path | None = LOGS_DIR,
    run_tag: str | None = RUN_TAG,
    ray_address: str | None = RAY_ADDRESS,
    max_cpus: int | None = MAX_CPUS,
    output_dir: Path | None = OUTPUT_DIR,
    size_mm: float | None = typer.Option(None, "--size-mm", help="Tile resolution in mm (default: 0.25)."),
    config: Path | None = _CONFIG,
    overwrite: bool = _OVERWRITE,
) -> None:
    """Aggregate per-tile cell counts and compute cellular features."""
    from helios.config.stage_config import load_stage_params
    from helios.stages.cell_features import prep_cell_features

    invocation = prepare_invocation(
        dataset,
        preprocessing_dir=preprocessing_dir,
        models_dir=models_dir,
        results_dir=results_dir,
        ray_address=ray_address,
        max_cpus=max_cpus,
        logs_dir=logs_dir,
        run_tag=run_tag, output_dir=output_dir,
    )
    params = load_stage_params("prep", "cell-features", config_path=config, overrides={"size_mm": size_mm})
    prep_cell_features(
        datasets=invocation.datasets, dirs=invocation.dirs, parallel=invocation.parallel, overwrite=overwrite,
        progress=invocation.progress(),
        **params,
    )
    typer.echo("prep cell-features: done")
