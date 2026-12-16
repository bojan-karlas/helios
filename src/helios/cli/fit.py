"""``helios fit <noun>`` -- train models (one bundle per CV fold).

Each ``fit`` command pools one or more ``--dataset`` training cohorts and writes
per-fold model bundles. There is no run-all ``fit``: training order (mil →
concept/morphology/risk sub-scores → risk helios) is sequenced by deployment
scripts, since stages may bind to different cohorts.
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
    prepare_invocation,
)

fit_app = typer.Typer(add_completion=False, help="Train models (per-fold bundles).")

_DATASET = typer.Option(..., "--dataset", help="Training cohort root(s) or cohort file(s); pooled across folds.")
_CONFIG = typer.Option(None, "--config", "-c", help="Override config YAML.")
_OVERWRITE = typer.Option(False, "--overwrite", help="Re-fit even if a model bundle exists.")
_FILTER = typer.Option(None, "--filter", help="pandas-query over image_metadata to subset training rows.")


def _reject_augmentation_target(value: str | None) -> None:
    if value is not None:
        raise typer.BadParameter(
            "--augmentation-target has been removed. Use --augmentation PATH to select a prepared directory."
        )


@fit_app.command("mil")
def mil(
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
    size_mm: float | None = typer.Option(None, "--size-mm", help="Tile resolution to train on."),
    model: str | None = typer.Option(None, "--model", help="Foundation model providing tile features."),
    target: str | None = typer.Option(None, "--target", help="Outcome column to train against."),
    augmentation: list[str] | None = typer.Option(
        None, "--augmentation", help="Prepared augmentation directory; repeatable. Replaces YAML selections."
    ),
    augmentation_target: str | None = typer.Option(
        None, "--augmentation-target", hidden=True, callback=_reject_augmentation_target,
    ),
    no_augmentations: bool = typer.Option(False, "--no-augmentations", help="Disable YAML augmentation selections."),
    aug_swap_prob: float | None = typer.Option(
        None, "--aug-swap-prob", help="Per-tile probability of swapping in the stain-augmented embedding."
    ),
    aug_mode: str | None = typer.Option(
        None, "--aug-mode",
        help="'replace' swaps tiles; 'augment' appends tiles; 'separate' trains original and augmented bags separately "
        "(ignores --aug-swap-prob).",
    ),
    n_branches: int | None = typer.Option(None, "--n-branches", help="Number of gated-attention branches (K)."),
    num_heads: int | None = typer.Option(None, "--num-heads", help="Attention heads per branch."),
    dropout_rate: float | None = typer.Option(None, "--dropout-rate", help="Dropout rate throughout the network."),
    attention_fusion_tanh_scale: float | None = typer.Option(
        None, "--attention-fusion-tanh-scale",
        help="Scale c of the Tanh in each attention branch's fusion layer: c*tanh(s/c); "
        "1 (default) is plain tanh, inf removes the Tanh.",
    ),
    lambda_div: float | None = typer.Option(
        None, "--lambda-div", help="Weight of the branch-attention diversity loss."
    ),
    lr: float | None = typer.Option(None, "--lr", help="Adam learning rate."),
    weight_decay: float | None = typer.Option(None, "--weight-decay", help="Adam weight decay."),
    max_epochs: int | None = typer.Option(None, "--max-epochs", help="Max training epochs per fold."),
    patience: int | None = typer.Option(None, "--patience", help="Early-stopping patience (epochs)."),
    average_from_epoch: int | None = typer.Option(
        None, "--average-from-epoch",
        help="Save the mean of the weights after each epoch from N on, instead of selecting an epoch; "
        "disables early stopping.",
    ),
    min_epochs: int | None = typer.Option(
        None, "--min-epochs",
        help="First epoch that may be kept; earlier epochs do not count toward --patience.",
    ),
    val_frac: float | None = typer.Option(
        None, "--val-frac", help="Fraction of each fold's train slides held out for early-stopping."
    ),
    val_source: str | None = typer.Option(
        None,
        "--val-source",
        help=(
            "Slides that choose the best epoch: 'internal' holds out --val-frac of the train slides; "
            "'test_fold' trains on all of them and uses the fold's test slides, which makes "
            "out-of-fold scores optimistic."
        ),
    ),
    val_aug_mode: str | None = typer.Option(
        None,
        "--val-aug-mode",
        help="'originals' validates on original bags; 'separate' also validates on each augmented copy as its own bag.",
    ),
    seed: int | None = typer.Option(None, "--seed", help="Random seed."),
    device: str | None = typer.Option(None, "--device", help="Torch device (cuda, cpu)."),
    trace_test_fold: bool | None = typer.Option(
        None, "--trace-test-fold/--no-trace-test-fold",
        help="Also score each fold's test slides after every epoch, for the training trace only.",
    ),
    filter: str | None = _FILTER,
    config: Path | None = _CONFIG,
    overwrite: bool = _OVERWRITE,
) -> None:
    """Train the whole-slide A-MIL model."""
    from helios.config.stage_config import load_stage_params
    from helios.stages.mil import fit_mil

    invocation = prepare_invocation(
        dataset,
        preprocessing_dir=preprocessing_dir,
        models_dir=models_dir,
        results_dir=results_dir,
        splits_file=splits_file,
        ray_address=ray_address,
        max_cpus=max_cpus,
        where=filter,
        logs_dir=logs_dir,
        run_tag=run_tag, output_dir=output_dir,
    )
    if no_augmentations and augmentation:
        raise typer.BadParameter("--augmentation and --no-augmentations are mutually exclusive.")
    overrides = {
        "size_mm": size_mm,
        "model": model,
        "target": target,
        "augmentations": [] if no_augmentations else augmentation,
        "aug_swap_prob": aug_swap_prob,
        "aug_mode": aug_mode,
        "n_branches": n_branches,
        "num_heads": num_heads,
        "dropout_rate": dropout_rate,
        "attention_fusion_tanh_scale": attention_fusion_tanh_scale,
        "lambda_div": lambda_div,
        "lr": lr,
        "weight_decay": weight_decay,
        "max_epochs": max_epochs,
        "patience": patience,
        "min_epochs": min_epochs,
        "average_from_epoch": average_from_epoch,
        "val_frac": val_frac,
        "val_source": val_source,
        "val_aug_mode": val_aug_mode,
        "seed": seed,
        "device": device,
        "trace_test_fold": trace_test_fold,
    }
    params = load_stage_params("fit", "mil", config_path=config, overrides=overrides)
    fit_mil(
        datasets=invocation.datasets, dirs=invocation.dirs, parallel=invocation.parallel, overwrite=overwrite,
        progress=invocation.progress(),
        **params,
    )
    typer.echo("fit mil: done")


@fit_app.command("concept")
def concept(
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
    n_bootstrap: int | None = typer.Option(None, "--n-bootstrap", help="Bootstrap replicas per concept."),
    filter: str | None = _FILTER,
    config: Path | None = _CONFIG,
    overwrite: bool = _OVERWRITE,
) -> None:
    """Train per-concept probes (+ concept risk + residual correction)."""
    from helios.config.stage_config import load_stage_params
    from helios.stages.concept import fit_concept

    invocation = prepare_invocation(
        dataset,
        preprocessing_dir=preprocessing_dir,
        models_dir=models_dir,
        results_dir=results_dir,
        splits_file=splits_file,
        ray_address=ray_address,
        max_cpus=max_cpus,
        where=filter,
        logs_dir=logs_dir,
        run_tag=run_tag, output_dir=output_dir,
    )
    params = load_stage_params("fit", "concept", config_path=config, overrides={"n_bootstrap": n_bootstrap})
    fit_concept(
        datasets=invocation.datasets, dirs=invocation.dirs, parallel=invocation.parallel, overwrite=overwrite,
        progress=invocation.progress(),
        **params,
    )
    typer.echo("fit concept: done")


@fit_app.command("morphology")
def morphology(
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
    cluster_fit_mode: str | None = typer.Option(
        None, "--cluster-fit-mode",
        help=(
            "pooled: one clustering over all folds' embeddings concatenated; foldwise: one clustering per fold; "
            "consensus: one clustering per fold's embeddings over the same tiles, combined into one."
        ),
    ),
    consensus_method: str | None = typer.Option(
        None, "--consensus-method", help="How consensus mode combines the fold clusterings (kmeans)."
    ),
    consensus_kmeans_k: int | None = typer.Option(
        None, "--consensus-kmeans-k",
        help="Consensus cluster count; 0 takes the median of the fold clusterings' cluster counts.",
    ),
    consensus_kmeans_n_init: int | None = typer.Option(
        None, "--consensus-kmeans-n-init", help="Consensus k-means initializations."
    ),
    target: str | None = typer.Option(None, "--target", help="Outcome column to train against."),
    attention_cutoff: float | None = typer.Option(
        None, "--attention-cutoff", help="Cumulative attention-mass cutoff for the tile filter."
    ),
    n_pca: int | None = typer.Option(None, "--n-pca", help="PCA components before clustering."),
    pca_fit_sample: int | None = typer.Option(None, "--pca-fit-sample", help="Tiles sampled to fit the PCA."),
    k_micro: int | None = typer.Option(None, "--k-micro", help="FAISS k-means over-cluster count."),
    kmeans_niter: int | None = typer.Option(None, "--kmeans-niter", help="FAISS k-means iterations."),
    k_neighbors: int | None = typer.Option(None, "--k-neighbors", help="kNN graph neighbors for Leiden."),
    resolution: float | None = typer.Option(None, "--resolution", help="Leiden resolution parameter."),
    significance_alpha: float | None = typer.Option(
        None, "--significance-alpha", help="BH-adjusted p-value threshold for cluster exclusion."
    ),
    estimator: str | None = typer.Option(None, "--estimator", help="Cluster-presence risk estimator."),
    seed: int | None = typer.Option(None, "--seed", help="Random seed."),
    device: str | None = typer.Option(None, "--device", help="Torch device for the PCA fit and projection."),
    filter: str | None = _FILTER,
    config: Path | None = _CONFIG,
    overwrite: bool = _OVERWRITE,
) -> None:
    """Train the patch-morphology clustering risk model."""
    from helios.config.stage_config import load_stage_params
    from helios.stages.morphology import fit_morphology

    invocation = prepare_invocation(
        dataset,
        preprocessing_dir=preprocessing_dir,
        models_dir=models_dir,
        results_dir=results_dir,
        splits_file=splits_file,
        ray_address=ray_address,
        max_cpus=max_cpus,
        where=filter,
        logs_dir=logs_dir,
        run_tag=run_tag, output_dir=output_dir,
    )
    overrides = {
        "cluster_fit_mode": cluster_fit_mode,
        "consensus_method": consensus_method,
        "consensus_kmeans_k": consensus_kmeans_k,
        "consensus_kmeans_n_init": consensus_kmeans_n_init,
        "target": target,
        "attention_cutoff": attention_cutoff,
        "n_pca": n_pca,
        "pca_fit_sample": pca_fit_sample,
        "k_micro": k_micro,
        "kmeans_niter": kmeans_niter,
        "k_neighbors": k_neighbors,
        "resolution": resolution,
        "significance_alpha": significance_alpha,
        "estimator": estimator,
        "seed": seed,
        "device": device,
    }
    params = load_stage_params("fit", "morphology", config_path=config, overrides=overrides)
    fit_morphology(
        datasets=invocation.datasets, dirs=invocation.dirs, parallel=invocation.parallel, overwrite=overwrite,
        progress=invocation.progress(),
        **params,
    )
    typer.echo("fit morphology: done")


@fit_app.command("risk")
def risk(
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
    risk: str | None = typer.Option(
        None, "--risk", help="Comma list of risk kinds (cellular,staging,clinical,helios)."
    ),
    target: str | None = typer.Option(None, "--target", help="Outcome column to train against."),
    estimator: str | None = typer.Option(None, "--estimator", help="Simple estimator to fit."),
    filter: str | None = _FILTER,
    config: Path | None = _CONFIG,
    overwrite: bool = _OVERWRITE,
) -> None:
    """Train the simple risk sub-models (and HELIOS fusion)."""
    from helios.config.stage_config import load_stage_params
    from helios.stages.risk import fit_risk

    invocation = prepare_invocation(
        dataset,
        preprocessing_dir=preprocessing_dir,
        models_dir=models_dir,
        results_dir=results_dir,
        splits_file=splits_file,
        ray_address=ray_address,
        max_cpus=max_cpus,
        where=filter,
        logs_dir=logs_dir,
        run_tag=run_tag, output_dir=output_dir,
    )
    overrides = {"risk": csv(risk), "target": target, "estimator": estimator}
    params = load_stage_params("fit", "risk", config_path=config, overrides=overrides)
    fit_risk(
        datasets=invocation.datasets, dirs=invocation.dirs, parallel=invocation.parallel, overwrite=overwrite,
        progress=invocation.progress(),
        **params,
    )
    typer.echo("fit risk: done")
