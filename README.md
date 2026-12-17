# HELIOS

End-to-end computational-pathology pipeline that predicts melanoma recurrence
risk from H&E whole-slide images (WSIs).

![HELIOS workflow overview](dev/assets/images/workflow-diagram-overview-expanded.png)

HELIOS (**H**ematoxylin & **E**osin-based **L**esion **I**nformed **O**utcome
**S**core) turns a routine H&E slide into a transparent, biologically grounded
recurrence-risk assessment. Instead of a single black-box number, it routes each
slide through parallel, individually interpretable branches and fuses them into
one continuous risk score that a pathologist can audit factor by factor.
Developed and validated across 2,860 early-stage patients on three continents, it
outperformed AJCC staging in every external cohort while staying interpretable by
design.

This repository is the open-source framework: a modular, config-driven,
reproducible pipeline so the community can extend each branch, swap in new
foundation models, validate on new cohorts, and build clinically deployable,
explainable risk tools on a shared foundation.

> **Status: scaffold.** The runtime seams -- config, path resolution, IO, model
> base classes, stage/component wiring, and the CLI -- are implemented and
> runnable on synthetic fixtures. The per-component **domain logic is stubbed**
> (`raise NotImplementedError`); this is the surface to port existing
> script/notebook code into. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Why HELIOS

One score, decomposable into the evidence behind it. Each slide is scored by five
parallel branches, each interpretable on its own:

- **Whole-slide representation** -- attention-based multiple-instance learning
  (A-MIL) over foundation-model tile features, with the attention map showing
  *where* the model looked.
- **Cellular composition** -- quantitative cell detection, classification, and
  mitosis counting aggregated into per-slide features.
- **Pathological concepts** -- linear probes that decode human-readable concepts
  (thickness, ulceration, mitoses, growth pattern, …) from the slide embedding.
- **Patch morphology** -- unsupervised clustering of high-attention regions into
  recurring morphological phenotypes whose presence carries risk.
- **Clinical staging** -- the structured clinical and AJCC-staging signal.

A small, transparent fusion model (logistic regression / random forest) combines
the branch scores into the final HELIOS risk, so every prediction can be traced
back to the factors that drove it.

## Quickstart

```bash
make install        # uv sync: creates .venv, installs helios + dev tools
make shell          # load .env and activate the project environment
make test           # end-to-end smoke run of the pipeline on synthetic fixtures
make lint           # ruff + mypy
helios --help       # browse the full command tree
```

`make test` runs the whole prep → fit → predict → report flow on a synthetic
cohort (no real data required), so you can confirm the wiring works before
touching a slide.

### Foundation-model setup and Hugging Face access

The basic installation is sufficient for development and the synthetic test
suite. To run every tile encoder--particularly CONCH and MUSK, whose official
Python packages are installed from their source repositories--install the
foundation-model extra:

```bash
uv sync --extra dev --extra foundation-models
```

Several model repositories require accepting model-specific terms before their
weights can be downloaded. Sign in to your personal Hugging Face account in a
browser and request access on the page for each model you intend to use:

- [Virchow2](https://huggingface.co/paige-ai/Virchow2)
- [UNI](https://huggingface.co/MahmoodLab/UNI) and
  [UNI2](https://huggingface.co/MahmoodLab/UNI2-h)
- [CONCH](https://huggingface.co/MahmoodLab/CONCH) and
  [TITAN/CONCH 1.5](https://huggingface.co/MahmoodLab/TITAN)
- [Prov-GigaPath](https://huggingface.co/prov-gigapath/prov-gigapath)
- [MUSK](https://huggingface.co/xiangjx/musk)

Access belongs to an individual Hugging Face user, not merely to an
organization, and some repositories require manual approval. Complete this
step before starting a large extraction job.

Create a **Read** token at <https://huggingface.co/settings/tokens> for the
account approved above (or a fine-grained token with the necessary repository
and gated-model read permissions). Store it only in your local, gitignored
`.env` file:

```bash
cp .env.example .env                  # first setup only; do not overwrite an existing .env
chmod 600 .env
# Edit .env locally and fill in HF_TOKEN. Do not paste it into shell history.
make shell
hf auth whoami                       # verify the active account
helios --help                        # no uv prefix needed in this shell
```

`make shell` and Make's other `uv run` commands load `.env` if it exists.
Exported environment variables take precedence. The example configures:

| Variable | Default | Contents |
|---|---|---|
| `HF_HOME` | `<repo>/var/hf-cache` | Hugging Face home; model cache is `hub/` underneath |
| `HELIOS_MODEL_DIR` | `<repo>/var/models` | CTransPath and CHIEF Google Drive checkpoints |
| `TORCH_HOME` | `<repo>/var/torch-cache` | PyTorch Hub downloads |

These directories and `.env` are gitignored. Override cache locations with
absolute paths in `.env` or your job environment. `HF_HUB_CACHE` can override
the Hugging Face model cache independently of `HF_HOME`.
The example uses relative paths: run from the repository root, or change them
to absolute paths. Without `.env`, libraries use their standard cache locations.

No `hf auth login` is required when `HF_TOKEN` is set. Alternatively, omit
`HF_TOKEN` and run `hf auth login` inside `make shell`, or set `HF_HOME` to an
existing Hugging Face home with saved credentials.

Outside `make shell`, bare `helios` does not load `.env`.
For a one-off invocation from the repository root:

```bash
uv run --env-file .env helios prep tile-features \
  --dataset /data/my_cohort \
  --model virchow2 \
  --size-mm 0.25
```

Omit `--env-file .env` if the file does not exist. On clusters, containers, or
CI, inject `HF_TOKEN` through the job's secret manager instead of keeping a
local token file. Never commit credentials in `.env`, YAML, notebooks, shell
scripts, or scheduler files, and do not share a token-bearing `.env` or cache
directory with other users. CTransPath and CHIEF do not use Hugging Face
credentials.

### User-trained MultiStain-CycleGAN normalization

HELIOS includes an inference-compatible copy of the U-Net generator from
[DBO-DKFZ MultiStain-CycleGAN](https://github.com/DBO-DKFZ/multistain_cyclegan_normalization),
but it intentionally does not ship stain-normalization weights. Train the model
in the upstream repository using images representative of your own scanners and
laboratories. In its standard `AtoB` setup, place source-domain examples in
`trainA/` and examples of the desired target stain distribution in `trainB/`:

```text
my_stain_training_data/
  trainA/    # source stains to normalize
  trainB/    # desired target stain distribution
```

Follow the upstream environment instructions, then train there--not inside the
HELIOS environment:

```bash
python train.py \
  --dataroot /data/my_stain_training_data \
  --name normalize-to-lab-b \
  --display_id 0
```

Training writes generator checkpoints beneath the upstream run's results
directory. HELIOS expects the `A → B` generator file named
`latest_net_G_A.pth`. Copy it into this conventional location relative to the
HELIOS repository root:

```text
src/
  helios/
    models/
      multistain_cyclegan/
        lab-b/                       # same name passed to --target
          latest_net_G_A.pth
```

The repository's `.gitignore` excludes `.pth` files under this directory, so
this private checkpoint will not be committed. With that layout, only the
target name is needed:

```bash
helios prep augment \
  --dataset /data/my_cohort \
  --target lab-b \
  --model virchow2 \
  --size-mm 0.25
```

HELIOS resolves that target to
`src/helios/models/multistain_cyclegan/lab-b/latest_net_G_A.pth`. Use
`--checkpoint /absolute/path.pth` to keep weights elsewhere, or
`--stain-model-dir /shared/models/stain` to move the whole convention to
persistent/shared storage. Multiple targets and
explicit checkpoints are comma-separated and positional: the first checkpoint
belongs to the first target. Target names are user-defined, not built into
HELIOS. Preparation writes tiles and embeddings side by side under
`<preprocessing_dir>/augmentations/method=cyclegan/target=lab-b/`.
To use those prepared embeddings during MIL training:

```bash
helios fit mil \
  --dataset /data/my_cohort \
  --model virchow2 \
  --augmentation /data/my_cohort/preprocessing/augmentations/method=cyclegan/target=lab-b \
  --aug-swap-prob 0.5
```

Use `prep augment --augmentation-dir /prepared/my_augmentation` to choose another
directory (one dataset and one explicit target). Fit treats this as a directory
reference; it does not interpret `method=...` or other directory names.

Each prepared directory contains:

```text
augmentation.yaml
tiles/size_mm=0.25/<image_id>/<image_id>.hdf5
tile_features/size_mm=0.25/model=virchow2/<image_id>/<image_id>.hdf5
```

The saved definition records `source_dataset_id`, `method`, `parameters`, and
the checkpoint path. No opaque variant identifier or checkpoint hash is required.
Existing files are skipped unless `--overwrite` is supplied. Reusing an output
directory with a different checkpoint/settings prints a warning but is allowed;
avoiding mixed old/new outputs is the user's responsibility. `--overwrite` overwrites
the requested slides, sizes, and models only, not every file in the directory.
The saved definition reflects the most recently requested settings, not a
per-file history of checkpoint versions.

Discover saved directories and available tile/feature file counts with:

```bash
helios list augmentations --dataset /data/my_cohort
helios list augmentations --root /prepared
```

Counts describe availability, not completeness. Repeat `fit mil --augmentation`
to select multiple directories. Explicit CLI selections replace YAML selections
for the invocation; `--no-augmentations` disables them. In CLI-based pooling,
each directory is paired by its `source_dataset_id` with exactly one supplied
dataset's descriptor. Unmatched/ambiguous associations fail; YAML-attached paths
must also agree with their dataset's ID.

Fit errors on missing features; it never runs prep automatically, even with
`--overwrite`. It checks original/augmented tile counts and embedding widths,
and checks counts against shared tile metadata when available. Full original
and augmented arrays must preserve the same metadata row order. Shape checks
cannot detect a permutation of historically generated embedding rows.
Augmented tiles may be deleted once features exist. Cached augmented tiles and
legacy embeddings do not need embedded identity or coordinate datasets.

The checkpoint is loaded with the upstream 8-level `unet_256` architecture,
instance normalization, RGB input/output, and strict state-dict validation.
HELIOS uses it for inference only; the discriminator and training code remain
upstream. The imported architecture's BSD terms are preserved in
[`LICENSES/multistain-cyclegan.txt`](LICENSES/multistain-cyclegan.txt).

### The four verbs

HELIOS is driven by a small CLI with four verbs you run in order:

```
helios prep    <noun>   # derive data artifacts (tiles, features, cells, splits)
helios fit     <noun>   # train models (loops all CV folds)
helios predict <noun>   # score cohorts with the fitted models
helios report           # assemble per-case + cohort reports
```

A first end-to-end run against a single cohort looks like:

```bash
helios prep --dataset /data/my_cohort        # run every prep stage in order
helios fit  mil       --dataset /data/my_cohort
helios predict mil    --dataset /data/my_cohort
helios fit  concept   --dataset /data/my_cohort
helios predict concept --dataset /data/my_cohort
helios fit  risk      --dataset /data/my_cohort
helios predict risk   --dataset /data/my_cohort
helios report --dataset /data/my_cohort
```

### Assembling a cohort

A physical dataset is a directory with a descriptor, slides, and metadata:

```
my_cohort/
  dataset.yaml                          # physical dataset identity and display name
  wsi/                                  # one slide per image_id
    DEMO-SKCM-P00001-S01-B1-I1.svs
    DEMO-SKCM-P00002-S01-B1-I1.svs
    ...
  metadata/
    image_metadata.csv                  # one row per image_id
```

Slides are discovered recursively by extension: `.svs`, `.tif`, `.tiff`,
`.ndpi`, `.mrxs`, `.avs`, `.dcm`, `.vms`, `.vmu`, `.scn`, `.svslide`, `.bif`,
and `.czi` (case-insensitive). Keep multi-file slides with their companion files.
Decoding depends on the installed OpenSlide build; discovery alone does not
guarantee that a file can be read.

The descriptor has required nonempty `id` and `name` strings and an optional
`description`:

```yaml
id: example_dataset
name: "Example Dataset"
description: "Optional additional context."
```

The ID is an opaque string, not a hierarchy or path. It associates augmentations
with their physical source dataset and stays unchanged when the directory moves.
Display names need not be unique. A logical cohort selects/combines physical
datasets; its name is separate from their IDs. Existing original-only stage
calls remain usable without a descriptor; dataset checks and augmentation
preparation/selection require it.

### Initializing a cohort

`helios prep initialize` creates whatever a cohort root is missing and checks
what it already has. It is also the first step of bare `helios prep`. It never
overwrites a file: existing metadata, descriptors, and slides are kept as they
are, so you can edit the generated files and rerun safely.

```bash
# Generate metadata for a cohort root that already has wsi/
helios prep initialize --dataset /data/my_cohort

# Build a new cohort root from a folder of slides elsewhere
helios prep initialize --dataset /data/my_cohort --import-from /data/raw_slides
```

`--import-from` takes either a plain folder of slides, whose whole tree
(including companion files and subdirectories) is imported into `wsi/`, or a
cohort root, whose `wsi/` tree, `metadata/image_metadata.csv`, and
`dataset.yaml` are imported. A copied `dataset.yaml` keeps its `id`, so both
directories count as the same physical dataset (for example when selecting
augmentations). Files are copied by default; `--symlink` links them instead.
The source is never modified. Imports are resumable: files already present
are skipped, and a destination that differs from its source is an error.
`--import-from` requires exactly one dataset.

When metadata has to be generated, the CSV contains `image_id`, `image_mpp`,
`image_width`, `image_height`, and `image_magnification`. The image ID is the
filename stem; dimensions and available scanner metadata are read from each
slide, and unknown values are left blank. TIFF inputs have dimensions
extracted, but `image_mpp` is left blank and must be provided before tiling.
Slide headers are only read when metadata is generated.

Existing (or imported) metadata is checked against the slide files: a row
without a slide is an error (limited to rows selected by the cohort filter),
and slides without a row are reported as a warning, since they are not
processed. A cohort root with metadata but no `wsi/` directory is accepted with
a warning, so cohorts with only preprocessed artifacts keep working.

Patient IDs are not inferred unless a regex is explicitly supplied. It must
include a named `patient_id` capture group, and it must match every slide
when metadata is generated. For existing metadata, the regex is only checked:
a missing `patient_id` column is an error, and differing values are reported.

```bash
helios prep initialize --dataset /data/my_cohort \
  --patient-id-regex '(?P<patient_id>\d+)(?=[ .-])'
```

Use `--create-dataset-yaml` to create an editable descriptor scaffold when none
exists or is imported. Its `id` and `name` default to the cohort directory name;
`--dataset-id` and `--dataset-name` override those values.

`symlink`, `patient_id_regex`, and `create_dataset_yaml` can also be set in a
`--config` file under `prep.initialize`, which is how bare `helios prep` picks
them up. Bare `helios prep` accepts `--import-from` directly.

`image_metadata.csv` needs, at minimum:

- **`image_id`** -- matches the WSI filename stem (e.g.
  `DEMO-SKCM-P00001-S01-B1-I1`).
- **Tiling fields** -- `image_mpp`, `image_width`, `image_height`, and
  `image_magnification` when available. Tiling needs valid resolution
  information; TIFF inputs require explicit `image_mpp`.
- **`patient_id`** -- required when generating patient-grouped CV splits;
  optional for inference-only cohorts.
- **Branch labels** -- only for the branches you actually train: recurrence
  targets (`disease_pfs_recurred*`), pathological concepts (`path_thickness`,
  `path_ulceration_present`, …), staging (`path_stage*`), and clinical
  (`patient_sex`, `disease_age_at_diagnosis`, …).

You don't hard-code these names. They're **bound** in
[`configs/column_mapping/default.yaml`](configs/column_mapping/default.yaml) and
validated against the versioned data dictionary
[`configs/schema/image_metadata.datadict.yaml`](configs/schema/image_metadata.datadict.yaml),
which is the full column reference. A cohort whose columns are named differently
just needs a remapped YAML -- no code changes. For a minimal, runnable example,
see [`tests/fixtures.py`](tests/fixtures.py) (`make_cohort`).

## The pipeline at a glance

The CLI includes the four pipeline verbs and artifact discovery. The whole tree is
browsable live with `helios --help` (and `helios <verb> --help`,
`helios <verb> <noun> --help`):

| Verb | Nouns |
| --- | --- |
| `prep` | `initialize`, `splits`, `thumbnails`, `tiles`, `augment`, `tile-features`, `cells`, `mitoses`, `cell-features` |
| `fit` | `mil`, `concept`, `morphology`, `risk` |
| `predict` | `mil`, `concept`, `morphology`, `risk` |
| `report` | *(single command)* |
| `list` | `augmentations` |

Bare `helios prep --dataset ...` runs every prep noun in order, starting with
`initialize` -- handy for prepping a fresh cohort end-to-end. In bare prep,
`splits` is optional: it is skipped with a warning when the metadata lacks its
grouping or stratification columns (for example, an unlabeled inference
cohort). An explicit `helios prep splits` still fails in that case.

`prep cells` performs segmentation, cell typing and cluster filtering only.
`prep mitoses` reads existing cells, extracts tumor-cell patches at 0.25 microns
per pixel by default, and writes mitotic predictions. Complete existing mitosis
outputs are retained, including legacy patches; use `--overwrite` to regenerate
them, then rerun `prep cell-features --overwrite`. Recomputed cells invalidate
their output-store patches and predictions. Patch settings belong under
`prep.mitoses` in config files; the former `--mitosis-only` flag is removed.

Under the hood the package is organized in three layers:

- **`helios.components`** -- pure functions, one per unit of domain logic (the
  code you fill in).
- **`helios.stages`** -- CLI-callable orchestrators that own all store IO and the
  dataset / partition / fold loops (one `verb noun` cell each).
- **`helios.cli`** -- thin Typer wrappers that resolve config and wire progress.

See [CONTRIBUTING.md](CONTRIBUTING.md) for the full module tour and how the
artifact spec drives the graph.

## Working with HELIOS

### Storage roots

#### Tile artifact contents

Tile embeddings live under `tile_features/size_mm=.../model=.../` in the
preprocessing root (or in a prepared augmentation root). The HDF5 array key
remains `features`.

Tile extraction uses the slide's native microns-per-pixel (MPP), with
`image_mpp` from image metadata taking precedence over OpenSlide's `mpp-x`.
`size_mm` is the physical tile edge in millimeters: the level-0 pixel edge is
`round(size_mm * 1000 / MPP)`, then resized to `tile_px`. TIFF inputs currently
require explicit `image_mpp`; missing or invalid MPP raises an error.

Tile identity is the zero-based row ordinal in the full tile metadata table.
Full tile pixels, embeddings, augmentation arrays, and background flags share
that row order. Geometry belongs only in tile metadata. New full Parquet tables
do not store redundant `tile_id` or `size_mm` columns; readers expose them in
memory from row position and the requested partition. Old explicit IDs must
agree with row ordinals; reordering a full table is an error. Filtered results
such as foreground-only attention retain original tile ordinals because their
row positions no longer identify the original tiles.

New pixel HDF5 files contain only `tiles`: shape `(N,)` with a uint8 subarray
datatype `(H, W, 3)`. Slicing rows produces an RGB stack. Readers also accept
ordinary `(N, H, W, 3)` datasets. New embedding HDF5 files contain only a
two-dimensional `features` matrix. Both readers accept legacy `tile_224` and
`tiles_224` keys if the canonical key is absent; ambiguous aliases error.
Other legacy HDF5 contents are ignored, including embedded background,
thumbnail, grid coordinates, and alignment indices.

Float-valued partition arguments resolve equivalent decimal spellings such as
`size_mm=0.25` and `size_mm=0.250`. Multiple equivalent directories error, even
when one matches the canonical spelling exactly. New partitions use canonical
formatting; writes reuse an existing equivalent partition rather than creating
a second spelling. String-valued labels, including augmentation source/target
names, are opaque and are not numerically normalized.

To generate thumbnail segmentation masks for debugging without re-extracting
tiles or reading/writing geometry and background tables:

```bash
helios prep tiles --dataset /data/my_cohort --size-mm 0.25 --background-mask-only
```

This writes only `background_mask/size_mm=.../<image_id>.png` under the
preprocessing root. Existing masks are skipped unless `--overwrite` is given.
This mode segments thumbnail pixels only; it does not paint rejected tile
footprints or change existing tile flags, so the mask can differ from historical
tile-background decisions. Thumbnails must already exist.

#### Storage directories

Artifacts are grouped by storage role, independently of execution order:

`--output-dir DIR` supplies save defaults for `DIR/models`,
`DIR/results/<cohort>`, and `DIR/logs/<run-id>`. Explicit `--models-dir`,
`--results-dir`, and `--logs-dir` override the corresponding default.
Without a save destination, that output stays in memory and a startup warning
is emitted. Console feedback remains available without saved logs.

Output defaults never redirect input lookup. Prediction requires
`--models-dir` pointing to trained bundles; downstream stages reading results
require `--results-dir`. Reading model bundles does not modify them.

Preprocessing is independent: inputs use each dataset's `preprocessing_dir`
or `<source_dir>/preprocessing`, overridden by `--preprocessing-dir`.
Saving preprocessing requires an explicit directory (CLI or cohort entry).
A shared preprocessing directory uses image IDs across the entire cohort;
duplicate IDs are rejected.

```bash
helios prep tile-features --dataset /data/COHORT1 \
  --preprocessing-dir /data/COHORT1/preprocessing
helios fit mil --dataset /data/COHORT1 --output-dir /runs/exp1
helios predict mil --dataset /data/COHORT1 \
  --models-dir /runs/exp1/models --output-dir /runs/deployment
```

For probabilities without embeddings, attention, or gradients, use
`helios predict mil --scores-only` (or `predict.mil.scores_only: true` in a config).
Per-fold scores and OOF/ensemble reduction are unchanged.

For separate original and augmented slide examples, use `helios fit mil --aug-mode separate`.
Each original and each selected augmentation contributes one independently shuffled bag
per epoch, after the train/validation split. Validation and inference use originals only.
This mode ignores `--aug-swap-prob`; `replace` and `augment` retain their existing
tile-replacement and within-bag concatenation behavior.

`fit mil` keeps the epoch with the best validation AUPRC, with early stopping.
`--min-epochs N` keeps no epoch before epoch N, and patience only counts from epoch N.
`--average-from-epoch N` instead saves the mean of the weights after each epoch from N
to `--max-epochs`: no epoch is selected, all epochs run, and validation slides (if any)
are only monitored. Use `--val-frac 0` to train on all of each fold's train slides.
`--attention-fusion-tanh-scale C` replaces the Tanh at the end of each attention branch's
fusion layer with `C * tanh(s / C)`, bounding tile scores to `(-C, C)` before the softmax:
`1` (default) is the reference `tanh`, and `inf` removes the Tanh (standard gated attention).
The value is saved with the model, so `predict mil` needs no flag.
`--val-source internal` (default) holds out `--val-frac` of each fold's train slides;
`--val-source test_fold` trains on all of them and validates on the fold's test slides.
Out-of-fold scores are then optimistic, because the same slides choose the saved epoch.
`test_fold` checks the folds before training: over the labeled slides, a slide cannot
be both train and test in a fold, each test fold needs both classes, and every slide
trained on must be held out in exactly one fold. `--val-aug-mode originals` (default)
validates on original bags; `--val-aug-mode separate` also validates on each selected
augmentation as its own bag, and needs an augmentation on every cohort.

MIL training runs with strict deterministic PyTorch algorithms and records a training
trace for every fold under `<run logs>/traces/mil/fold=<fold>/` (when logs are saved):
`steps.parquet` (per training bag: loss terms, output, gradient and update sizes per
model block, attention, quality gate, and inactive-unit fractions, plus spike flags),
`epochs.parquet` (per epoch: training and validation summaries, weight sizes, timing,
and collapse flags), and `val_predictions.parquet` (every validation bag, every epoch).
Tables are rewritten after each epoch, so an interrupted run keeps them up to its last
finished epoch; tracing does not change the trained weights. `--trace-test-fold` also
scores each fold's test slides after every epoch into `test_predictions.parquet`, for
analysis only: they never affect training or epoch selection.

`fit mil` also keeps an interactive HTML report of the run's traces at
`<run logs>/trace-report.html`: it is rewritten after every epoch and reloads itself
every 60 seconds while training runs, so an open page stays current. To build one for
any set of runs, folds, or suites (overlaid in the same charts):

```bash
helios plot traces /runs/exp1/logs /runs/exp2/logs -o traces.html
helios plot traces /runs/exp1/logs -o traces.html --watch 60   # rewrite every 60 s
```

The report is one self-contained file (plotly.js embedded) and opens offline.

Saved logs contain `run.log`, `status.json`, `events.jsonl`, and worker logs.
They never default to a dataset directory or depend on dataset ordering.
`--run-tag` appends an optional kebab-case suffix to `<run_id>`.
Each model bundle's `manifest.json` records the `run_id` that trained it (its logs
directory name, or `null` when logs were not saved) and the code version: the git
commit, and whether the working tree had changes, when the process started. `run.log`
and `status.json` record the same code version.
Unsaved outputs cannot be reused by subsequent CLI invocations. Full `prep`
and augmentation preparation require saved intermediates. Parallel MIL and
cellular-feature reductions also require persistent output storage; use serial
execution for their memory-only mode.

Stages run serially in a single process by default. Parallel execution is
opt-in via Ray: `--max-cpus N` (N > 1) starts a local Ray runtime for the
command (respecting `CUDA_VISIBLE_DEVICES`), while `--ray-address` attaches to
an existing cluster; see `scripts/slurm/` for multi-node cluster and job-array
worker launch scripts. Python stages accept `parallel=ParallelConfig(...)`.

Tile-feature extraction, augmentation, and MIL prediction use reusable Ray
actors, processing one slide at a time per worker. On GPU clusters, each
worker reserves one GPU; GPU availability is read from the cluster, so the
coordinator need not have a GPU. On CPU-only clusters, these stages use
CPU workers. Model caches are bounded to the current encoder, generator, or
MIL model rather than retaining every model processed. Augmentation generates
tiles before extracting their embeddings. MIL prediction also reuses its
inference network between slides, including in serial mode.

Workers are scoped to a scheduling group (one dataset's feature extraction,
one augmentation generation/embedding phase, or one MIL prediction fold).
They are released on completion or failure, not kept as named actors between
commands. Independent training folds run as Ray tasks: one GPU per MIL fold
when available, and CPU reservations for concept and risk folds. Morphology
reserves one GPU (with `--device cuda`) for the pooled clustering, or for each
fold with `--cluster-fit-mode foldwise`; `--cluster-fit-mode consensus` reserves
one per fold clustering and one for combining them. Risk-model folds over a
shared (pooled or consensus) clustering use CPUs.
Risk kinds retain their dependency ordering, and whole-cohort prediction
reductions are unchanged. Explicit parallelism also
applies when only one work unit is selected.

Consensus fold checkpoints record SHA-256 identities for their input embeddings.
Morphology prediction records model, embedding, attention, split and selection
identities alongside its outputs; existing predictions without matching
provenance require `--overwrite`. Checking these identities reads the input
files and can take significant time for large embedding collections. An adopted
historical checkpoint is bound to the current inputs on first use; earlier input
changes cannot be verified from that checkpoint.

Python stages accept `dirs=StorageDirs(...)`, including `output_dir`.
Old `*-root` CLI flags are not aliases. Augmentation's explicit destination
is `--augmentation-dir`; `--output-dir` has the same save-default meaning
across all commands.

Existing embeddings are not moved automatically: relocate
`<old_features_root>/tile_features/` to `<preprocessing_dir>/tile_features/`.
The old `tile_augmentation/` and `tile_augmentation_features/` trees must be
relocated into prepared augmentation directories with an `augmentation.yaml`
descriptor. Full arrays must preserve the original tile metadata row order;
embedded tile IDs and coordinates are not required.
Replace cohort `features_root` fields with a common `preprocessing_dir`, and
replace augmentation transformation mappings with prepared directory paths.
The removed `--augmentation-target` / `augmentation_target` setting reports
migration guidance instead of selecting a potentially different artifact.

### Named, versioned cohorts

Every command accepts one or more `--dataset` values. A value can be a plain
cohort root, or a **cohort-definition file** -- a small, version-controllable YAML
that names a union of roots plus an optional row filter:

```yaml
# cohorts/train.yaml
name: TRAIN_COHORT
datasets:
  - /data/COHORT1
  - ../cohorts/COHORT2                  # relative paths resolve against this file
filter: "path_stage in ['I', 'II']"     # optional pandas-query over image_metadata
```

```bash
helios fit mil --dataset cohorts/train.yaml --models-dir /runs/train
```

Entries can also specify each constituent's storage and tile augmentations:

```yaml
name: TRAIN_COHORT
datasets:
  - source_dir: /data/COHORT1
    preprocessing_dir: /data/COHORT1/preprocessing
    augmentations:
      - /prepared/example_translation
  - source_dir: /data/COHORT2
```

An omitted preprocessing directory defaults to `<source_dir>/preprocessing`
for reading only. All relative paths resolve against the YAML file.
`--preprocessing-dir` overrides constituent settings and can select a shared
directory for a cohort with unique image IDs.

Augmentations are directory paths, not transformation definitions. `prep augment`
without explicit targets can prepare/resume these saved definitions using their
recorded settings and checkpoint paths. Use explicit prep options to create a
new definition.

To save pooled training, provide `--models-dir` or `--output-dir`. Use the saved
model directory for prediction, including on a different dataset. With `--results-dir`,
predictions and reports use `<results_dir>/<logical_cohort_name>/`. Constituents
of a named cohort share that destination. Without a cohort name, the physical
dataset's directory name is used instead; distinct dataset roots supplied this
way must have distinct directory names. Dataset descriptor IDs and display names
do not determine these subfolder names. The existing path-list syntax and `roots`
alias for `datasets` remain supported.

This makes training and evaluation populations reproducible and reviewable. You
can also:

- **Union on the fly** -- repeat `--dataset` (or comma-separate) to pool several
  cohorts: `--dataset /data/COHORT1 --dataset /data/COHORT2`.
- **Filter ad hoc** -- add `--filter "patient_age_at_diagnosis > 60"` on `fit` /
  `predict`; it's AND-combined with any cohort-file filter.
- **Trace provenance** -- result tables carry a `dataset` column recording which
  physical cohort each row came from, so pooled outputs stay lossless.

### Cross-validation folds

Cross-validation is optional and driven by a `splits` table (produced by
`helios prep splits`), which assigns each `image_id` to a fold and train/test
split. With splits present, `fit` trains **one model per fold** in a single
invocation, and `predict` reduces the per-fold scores out-of-fold on the CV
cohort. With no `splits`, the same code path trains a single fold-free model
and ensembles at inference -- exactly what you want when deploying to a fresh
cohort. Splits are grouped by `patient_id` so a patient's slides never straddle
the train/test boundary.

Split locations are deterministic:

- A cohort YAML uses `<yaml_stem>.splits.csv` beside the YAML, including
  single-dataset cohorts.
- A bare dataset uses `<preprocessing_dir>/splits.csv`.
- YAML `splits: path/to/file.csv` selects a path relative to the YAML.
- `--splits-file PATH` overrides either location and means that exact file
  for both preparation and consumption.

Only `prep splits` accepts `--n-folds`. Other commands read fold assignments
from the file. Changing the fold count, seed, or stratification does not add
parameter directories to the destination:

```bash
helios prep splits --dataset cohorts/example.yaml --n-folds 3
helios fit mil --dataset cohorts/example.yaml

helios prep splits --dataset /data/example --n-folds 3 \
  --splits-file /experiments/run_a/splits.csv
helios fit mil --dataset /data/example \
  --splits-file /experiments/run_a/splits.csv
```

If the implicit default is absent, fit trains one fold-free model on the entire
selected cohort, honoring filters. A missing explicitly selected file is an
error: no other location is substituted.

A splits file can also be your own fold assignment: a CSV with `image_id` and
`fold`, where `fold` is the fold that holds the slide out. It is read as test in
that fold and train in the others, by every stage. Slides not in the file are in
no fold, and an image listed twice is an error. Other columns are ignored.

### Overwrite and resume behavior

All output-producing CLI commands use `--overwrite` (Python stages:
`overwrite=True`); `--force` is no longer accepted. By default, batch commands
skip completed work units and regenerate incomplete units together, which may
replace their partial files. Aggregate tables are rebuilt normally. With
`--overwrite`, all units selected by the invocation are regenerated; unrelated
slides, sizes, models, and upstream prerequisites are not regenerated.

`prep splits` produces one file per logical cohort. An existing destination is
left untouched and a warning is logged, so bare `helios prep` stays re-runnable
after a crash in a later stage. Fold assignments are cheap to regenerate: pass
`--overwrite` to `prep splits` to replace them with the current settings.

Migration: rename dataset-local `cv_splits.csv` to `splits.csv`, or explicitly
select the existing file. For cohort YAML, move/select the intended assignments
at the YAML-adjacent destination rather than relying on dataset-local fallback.
Parameter-partitioned legacy files remain usable through explicit paths but
are no longer automatically produced. Python callers should use `read_splits`,
`generate_splits`, and artifact ID `splits` instead of the former CV-prefixed
names.

### Pathological concept modeling

Concept modeling runs after MIL inference because it consumes the per-fold
`aligned_slide_embedding` and `whole_image_risk_score` artifacts. Training uses
the `path_*` fields in `image_metadata.csv`: bootstrapped logistic probes learn
binary and categorical concept activation vectors, while bootstrapped ridge
probes learn numerical concepts. Categorical fields with more than two values
are represented as one-vs-rest concepts and normalized as a probability
distribution. The bootstrap ensemble also emits an uncertainty column named
`<concept>__std` for each prediction.

The predicted concepts feed a sparse Lasso concept-bottleneck model. A separate
ridge model predicts the remaining error between the MIL risk and the
cross-fitted concept-only risk from the slide embedding; the shipped
`risk_score` is the concept-only score plus this residual correction. This
preserves an explicitly inspectable concept score while allowing the corrected
score to retain information not captured by the available pathology labels.

```bash
helios fit concept \
  --dataset /data/my_cohort \
  --models-dir /scratch/runs/experiment \
  --results-dir /scratch/runs/experiment \
  --n-bootstrap 100

helios predict concept \
  --dataset /data/my_cohort \
  --models-dir /scratch/runs/experiment \
  --results-dir /scratch/runs/experiment
```

Use the same `--results-dir` used for `helios predict mil`. The prediction stage
reduces fold outputs out-of-fold when `splits` exists and averages the fold
models for deployment cohorts without splits. Programmatic callers may pass a
pathologist correction table to `infer_concepts`; non-null values keyed by
`image_id` replace the corresponding predicted concepts before risk scoring.

### Configuration

Every tunable parameter has a default declared in code (the stage's keyword
arguments), so the configuration and the CLI can never drift. Those defaults are
introspected into [`configs/default.yaml`](configs/default.yaml); regenerate it
with `make configs` after changing a default. At run time, values resolve with
clear precedence:

```
signature defaults  <  --config file  <  explicit CLI flags
```

Pass a partial override file with `--config my_run.yaml` to change a handful of
parameters without restating the rest. Configs hold parameters only -- never data
paths or PHI.

## Contributing

HELIOS is built to be extended: each branch is a pluggable, independently
testable component, and most contributions are filling a stubbed component with
real code.

```bash
git clone <repo-url> && cd helios
make install
make lint && make test          # confirm a green baseline
grep -rn "NotImplementedError" src/helios/components   # find a stub to implement
```

Then read [CONTRIBUTING.md](CONTRIBUTING.md) for the component contract, the
worked thumbnail example, and how to add a brand-new stage or artifact.
