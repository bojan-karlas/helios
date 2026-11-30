"""Components: whole-slide A-MIL (alignment + attention + pooling + classifier).

* :func:`train_mil` -- fit one A-MIL model on a set of training slides.
* :func:`infer_mil` -- score ONE slide with a fitted model.
* :func:`reduce_whole_image_risk` -- collapse the K per-fold whole-image scores to
  one shipped value per image (out-of-fold on a CV cohort / ensemble on deploy).

Tile features are large (tens of thousands of tiles per slide), so training and
inference take *resolved paths* and open them lazily (per the streaming seam,
:meth:`helios.data.io.ArtifactStore.path`) rather than receiving fully-loaded
arrays. The owning stages live in :mod:`helios.stages.mil`.

The multi-branch gated-attention architecture and training loop are ported from
the project's reference augmented A-MIL training script. By default, ``train_mil``
only ever sees one fold's *train* slides (the CV test fold is scored later by
:func:`infer_mil`), so early stopping is done against an internal train/val split
carved out of the training slides. The reference script instead selected the epoch
on the held-out test fold, scoring its original and augmented bags; ``val_slides``
and ``val_aug_mode="separate"`` select that way. Selecting on the test fold makes its
out-of-fold scores optimistic, because those slides also choose the saved epoch.

:func:`infer_mil`'s gradient-based attribution outputs (``patch_embeddings``,
the gradient-weighted per-tile ``attention`` + ``tile_gradient`` saliency, and
the ``slide_embedding`` + its gradient) are ported from four further scripts
that ran a *second*, separate extraction pass over an already-trained model:
``extract_tile_features_training.py`` / ``extract_tile_features.py`` (tile-level
saliency: ``forward_tile_level``) and ``generate_penultimate.py`` /
``generate_tcav_files.py`` (slide-level TCAV bottleneck: ``forward_with_bottleneck``).
Here they are folded into one method (:meth:`_MultiBranchGatedAMIL.forward_with_attribution`)
called from :func:`infer_mil` instead of being a separate stage, because they
share the exact same GRAIN (one slide, one fold's already-fitted model) and the
same forward pass :func:`infer_mil` already needs for the risk score -- a
separate stage would reload the same model bundle and re-stream the same
tile-feature HDF5s just to redo work already in hand.

Two representation choices, ambiguous or inconsistent across those four source
scripts, were resolved as follows:

* **Slide embedding** = the 128-dim penultimate bottleneck activation (after
  ``classifier[:10]``, i.e. post ``Linear(256, 128)`` + ``ReLU``), matching
  ``generate_penultimate.py``. ``generate_tcav_files.py``'s ``forward_with_bottleneck``
  captures a *different*, 256-dim intermediate under the same "penultimate"
  name and additionally treats the pre-classifier ``M_fused`` (``L*K``-dim) as
  a separate "embedding" -- ``generate_penultimate.py`` reads as the deliberate
  fix, and a tighter bottleneck closer to the decision is the more standard
  choice for concept probes.
* **Attention** = gradient-weighted branch attention (branch contribution
  weights from ``branch_reps`` gradient norms w.r.t. the logit, as in
  ``extract_tile_features_training.py``'s ``weighted_attention``), not a naive
  mean across branches.
* Both gradient computations backward through the TRUE pre-sigmoid logit
  (``classifier[:12]``, i.e. everything except the final ``Sigmoid``).
  ``extract_tile_features_training.py``/``extract_tile_features.py`` instead
  called ``.backward()`` on ``self.classifier(M_fused)``, whose Sequential
  already ends in ``Sigmoid`` -- so their "logit" was already a probability,
  sigmoided a second time for the reported ``prob``. That double-sigmoid is a
  bug in the source scripts and is not reproduced here;
  ``generate_penultimate.py``/``generate_tcav_files.py`` already avoid it by
  calling ``classifier[11]`` (the ``Linear(128, 1)`` layer only) directly.
"""
from __future__ import annotations

import inspect
import math
import os
import random
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from typing import Any, Literal

# Deterministic cuBLAS needs a fixed workspace, configured before the process first uses it.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy.typing import NDArray
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

from helios.components.mil_trace import BagIdentity, MilTrainingTracer
from helios.models.base import Model, register_model
from helios.progress import DEFAULT_PROGRESS, Progress
from helios.progress.training import TrainingProgress, duration


@dataclass(frozen=True)
class SlideFeatureRef:
    """A training slide's resolved feature paths + label (opened lazily)."""

    image_id: str
    features_path: Path
    background_path: Path | None = None
    aug_features_paths: tuple[Path, ...] = ()
    label: object | None = None


@dataclass(frozen=True)
class MilSlideOutputs:
    """Per-slide A-MIL inference products.

    ``attention`` carries one row per tile with ``tile_id``, gradient-weighted
    ``attention``, and per-tile saliency ``tile_gradient`` columns.
    ``slide_embedding_grad`` is the gradient of the pre-sigmoid logit w.r.t.
    ``slide_embedding`` (a TCAV-style concept-sensitivity signal).
    """

    patch_embeddings: NDArray[np.float32]
    attention: pd.DataFrame
    slide_embedding: NDArray[np.float32]
    slide_embedding_grad: NDArray[np.float32]
    risk_score: float


# =================================================================
# Architecture (ported from the reference augmented A-MIL training script)
# =================================================================
class _ScaledTanh(nn.Module):
    """``scale * tanh(x / scale)``: bounds scores to ``(-scale, scale)``; ``scale=inf`` is the identity."""

    def __init__(self, scale: float) -> None:
        super().__init__()
        self.scale = scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if math.isinf(self.scale):
            return x
        return self.scale * torch.tanh(x / self.scale)

    def extra_repr(self) -> str:
        return f"scale={self.scale}"


def _attention_fusion_activation(scale: float) -> nn.Module:
    """The final activation of each branch's ``attention_fusion``; ``scale=1`` is the reference ``nn.Tanh``."""
    if not (scale > 0):  # also rejects NaN
        raise ValueError(f"attention_fusion_tanh_scale must be positive (inf removes the Tanh), got {scale}.")
    return nn.Tanh() if scale == 1 else _ScaledTanh(scale)


class _MultiBranchGatedAMIL(nn.Module):
    def __init__(
        self,
        input_dim: int,
        *,
        n_branches: int = 4,
        num_heads: int = 4,
        dropout_rate: float = 0.1,
        attention_fusion_tanh_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.attention_fusion_tanh_scale = float(attention_fusion_tanh_scale)
        self.L = input_dim
        self.D, self.K = 128, n_branches
        self.num_heads = num_heads
        self.head_dim = self.D // num_heads

        self.feature_enhancer = nn.Sequential(
            nn.Linear(self.L, self.L),
            nn.LayerNorm(self.L),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(self.L, self.L),
        )
        self.quality_estimator = nn.Sequential(
            nn.Linear(self.L, 64),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

        self.branches = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "attention_V_heads": nn.ModuleList(
                            [
                                nn.Sequential(
                                    nn.Linear(self.L, self.head_dim),
                                    nn.LayerNorm(self.head_dim),
                                    nn.Tanh(),
                                    nn.Dropout(dropout_rate),
                                )
                                for _ in range(num_heads)
                            ]
                        ),
                        "attention_U_heads": nn.ModuleList(
                            [
                                nn.Sequential(
                                    nn.Linear(self.L, self.head_dim),
                                    nn.LayerNorm(self.head_dim),
                                    nn.Sigmoid(),
                                    nn.Dropout(dropout_rate),
                                )
                                for _ in range(num_heads)
                            ]
                        ),
                        "attention_w_heads": nn.ModuleList(
                            [nn.Linear(self.head_dim, 1) for _ in range(num_heads)]
                        ),
                        # Parameter-free activation, so weights load whatever its scale.
                        "attention_fusion": nn.Sequential(
                            nn.Linear(num_heads, 1), _attention_fusion_activation(self.attention_fusion_tanh_scale),
                        ),
                        "feature_processor": nn.Sequential(
                            nn.Linear(self.L, self.L), nn.ReLU(), nn.Dropout(dropout_rate)
                        ),
                    }
                )
                for _ in range(self.K)
            ]
        )

        self.branch_fusion = nn.Sequential(
            nn.Linear(self.L * self.K, self.L * self.K),
            nn.LayerNorm(self.L * self.K),
            nn.ReLU(),
            nn.Dropout(0.1),
        )

        self.classifier = nn.Sequential(
            nn.Linear(self.L * self.K, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run one slide's tile bag ``x`` (shape ``(N, L)``) through the network.

        Returns ``(risk_prob, branch_attention[K,N], branch_reps[K,L],
        patch_embeddings[N,L])``.
        """
        h_enhanced = x + self.feature_enhancer(x)
        h_weighted = h_enhanced * self.quality_estimator(h_enhanced)

        branch_reps, branch_atts = [], []
        for branch in self.branches:
            head_scores = [
                branch["attention_w_heads"][h](
                    branch["attention_V_heads"][h](h_weighted) * branch["attention_U_heads"][h](h_weighted)
                )
                for h in range(self.num_heads)
            ]
            att = F.softmax(branch["attention_fusion"](torch.cat(head_scores, dim=1)), dim=0)
            branch_reps.append(torch.sum(att * branch["feature_processor"](h_weighted), dim=0))
            branch_atts.append(att.squeeze(1))

        reps_stacked = torch.stack(branch_reps, dim=0)  # [K, L]
        attention = torch.stack(branch_atts, dim=0)  # [K, N]

        m_fused = self.branch_fusion(reps_stacked.view(-1))
        y_prob = self.classifier(m_fused).squeeze(-1)

        return y_prob, attention, reps_stacked, h_weighted

    def forward_with_attribution(
        self, x: torch.Tensor
    ) -> tuple[float, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Score one slide AND compute gradient-based tile/slide attribution.

        Inference-only (requires grad tracking + one ``backward()``, unlike the
        plain :meth:`forward` used during training). Returns ``(risk_prob,
        patch_embeddings [N,L], weighted_attention [N], tile_gradients [N],
        slide_embedding [128], slide_embedding_grad [128])``.
        """
        h_enhanced = x + self.feature_enhancer(x)
        h_weighted = h_enhanced * self.quality_estimator(h_enhanced)

        # A per-tile scalar multiplier (init 1, so it doesn't change the forward
        # value) purely to get a differentiable handle for per-tile saliency.
        tile_scores = torch.ones(h_weighted.shape[0], device=h_weighted.device, requires_grad=True)
        h_scaled = h_weighted * tile_scores.unsqueeze(1)

        branch_reps, branch_atts = [], []
        for branch in self.branches:
            head_scores = [
                branch["attention_w_heads"][h](
                    branch["attention_V_heads"][h](h_scaled) * branch["attention_U_heads"][h](h_scaled)
                )
                for h in range(self.num_heads)
            ]
            att = F.softmax(branch["attention_fusion"](torch.cat(head_scores, dim=1)), dim=0)
            branch_atts.append(att.squeeze(1))
            branch_reps.append(torch.sum(att * branch["feature_processor"](h_scaled), dim=0))

        reps_stacked = torch.stack(branch_reps, dim=0)  # [K, L]
        reps_stacked.retain_grad()
        att_matrix = torch.stack(branch_atts, dim=0)  # [K, N]

        m_fused = self.branch_fusion(reps_stacked.view(-1))

        penultimate = m_fused
        for layer in self.classifier[:10]:  # through the 128-dim ReLU (post Linear(256, 128))
            penultimate = layer(penultimate)
        penultimate.retain_grad()

        logit = penultimate
        for layer in self.classifier[10:12]:  # Dropout(0.1) (no-op in eval), Linear(128, 1) -- pre-Sigmoid
            logit = layer(logit)
        logit = logit.squeeze(-1)
        risk_prob = torch.sigmoid(logit)

        logit.backward()

        branch_grad_norms = reps_stacked.grad.norm(dim=1)  # [K]
        branch_weights = branch_grad_norms / (branch_grad_norms.sum() + 1e-8)
        weighted_attention = (branch_weights.unsqueeze(1) * att_matrix).sum(dim=0)  # [N]

        return (
            float(risk_prob.item()),
            h_weighted.detach(),
            weighted_attention.detach(),
            tile_scores.grad.detach().clone(),
            penultimate.detach(),
            penultimate.grad.detach().clone(),
        )

    def objective(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        w_pos: float,
        w_neg: float,
        *,
        lambda_div: float = 0.01,
    ) -> torch.Tensor:
        return self.objective_terms(x, y, w_pos, w_neg, lambda_div=lambda_div)[0]

    def objective_terms(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        w_pos: float,
        w_neg: float,
        *,
        lambda_div: float = 0.01,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(total, classification, diversity, probability)``; the probability is before clamping."""
        probability, attention, _, _ = self.forward(x)
        y_prob = torch.clamp(probability, 1e-5, 1.0 - 1e-5)
        weight = w_pos if float(y.item()) == 1 else w_neg
        nll = weight * (-(y * torch.log(y_prob) + (1.0 - y) * torch.log(1.0 - y_prob)))

        att_norm = F.normalize(attention, p=2, dim=1)
        sim = torch.mm(att_norm, att_norm.t())
        eye = torch.eye(attention.size(0), device=attention.device)
        div_loss = lambda_div * torch.sum(sim * (1 - eye))
        return nll + div_loss, nll, div_loss, probability


@register_model("mil_amil")
class MilAttentionModel(Model):
    """Fitted A-MIL bundle: architecture hyperparameters + trained weights.

    Construct via :func:`train_mil`; :meth:`predict` scores ONE slide's tile
    bag and returns ``(risk_prob, patch_embeddings[N,L], weighted_attention[N],
    tile_gradients[N], slide_embedding[128], slide_embedding_grad[128])``.
    """

    def __init__(
        self,
        *,
        n_branches: int = 4,
        num_heads: int = 4,
        dropout_rate: float = 0.1,
        attention_fusion_tanh_scale: float = 1.0,
        lambda_div: float = 0.01,
        lr: float = 1e-4,
        weight_decay: float = 1e-4,
        max_epochs: int = 20,
        patience: int = 5,
        min_epochs: int = 1,
        average_from_epoch: int | None = None,
        val_frac: float = 0.15,
        seed: int = 42,
        aug_swap_prob: float = 0.5,
        aug_mode: Literal["replace", "augment", "separate"] = "replace",
        val_aug_mode: Literal["originals", "separate"] = "originals",
        device: str = "cuda",
    ) -> None:
        _attention_fusion_activation(attention_fusion_tanh_scale)
        if not 1 <= min_epochs <= max_epochs:
            raise ValueError(f"min_epochs must be between 1 and max_epochs ({max_epochs}), got {min_epochs}.")
        if average_from_epoch is not None:
            if not 1 <= average_from_epoch <= max_epochs:
                raise ValueError(
                    f"average_from_epoch must be between 1 and max_epochs ({max_epochs}), got {average_from_epoch}."
                )
            if min_epochs != 1:
                raise ValueError("min_epochs selects an epoch; it cannot be combined with average_from_epoch.")
        if aug_mode not in ("replace", "augment", "separate"):
            raise ValueError(f"Unknown MIL augmentation mode: {aug_mode!r}.")
        if val_aug_mode not in ("originals", "separate"):
            raise ValueError(f"Unknown MIL validation augmentation mode: {val_aug_mode!r}.")
        self.n_branches = n_branches
        self.num_heads = num_heads
        self.dropout_rate = dropout_rate
        self.attention_fusion_tanh_scale = float(attention_fusion_tanh_scale)
        self.lambda_div = lambda_div
        self.lr = lr
        self.weight_decay = weight_decay
        self.max_epochs = max_epochs
        self.patience = patience
        self.min_epochs = min_epochs
        self.average_from_epoch = average_from_epoch
        self.val_frac = val_frac
        self.seed = seed
        self.aug_swap_prob = aug_swap_prob
        self.aug_mode = aug_mode
        self.val_aug_mode = val_aug_mode
        self.device = device
        self.input_dim: int | None = None
        self._state_dict: dict[str, torch.Tensor] | None = None

    #: Bundles store the trained weights as a plain torch ``state_dict`` (``model.pt``).
    bundle_format = "torch_state_dict"

    def to_state_dict(self) -> dict[str, torch.Tensor]:
        """The trained network weights, as stored in a bundle's ``model.pt``."""
        if self._state_dict is None:
            raise RuntimeError("MilAttentionModel is not fitted yet.")
        return self._state_dict

    @classmethod
    def from_state_dict(cls, state: dict[str, torch.Tensor], params: dict[str, Any]) -> MilAttentionModel:
        """Rebuild a fitted model from a ``state_dict`` and the ``fit mil`` parameters it was trained with.

        Unrecognized parameters (stage-level settings such as ``model`` or ``size_mm``) are ignored. The input
        dimension is read from the weights; the architecture is validated when the weights are loaded strictly.
        """
        accepted = set(inspect.signature(cls.__init__).parameters) - {"self"}
        model = cls(**{key: value for key, value in params.items() if key in accepted})
        model.input_dim = int(state["feature_enhancer.0.weight"].shape[1])
        model._state_dict = dict(state)
        model._build_net()
        return model

    def _build_net(self) -> _MultiBranchGatedAMIL:
        if self.input_dim is None:
            raise RuntimeError("MilAttentionModel is not fitted yet.")
        net = _MultiBranchGatedAMIL(
            self.input_dim,
            n_branches=self.n_branches,
            num_heads=self.num_heads,
            dropout_rate=self.dropout_rate,
            attention_fusion_tanh_scale=self.attention_fusion_tanh_scale,
        )
        if self._state_dict is not None:
            net.load_state_dict(self._state_dict)
        return net

    def fit(self, inputs: list[SlideFeatureRef], **params: Any) -> MilAttentionModel:
        """Train under strict deterministic torch: a nondeterministic op raises instead of running."""
        with _deterministic_torch():
            return self._fit(inputs, **params)

    def _fit(self, inputs: list[SlideFeatureRef], **params: Any) -> MilAttentionModel:
        _inference_net.cache_clear()
        slides = inputs
        if not slides:
            raise ValueError("train_mil requires at least one training slide.")
        progress: Progress = params.get("progress", DEFAULT_PROGRESS)
        fold_label = params.get("fold_label")
        prefix = f"[fold={fold_label}] " if fold_label is not None else ""

        _seed_everything(self.seed)
        rng = np.random.default_rng(self.seed)
        dev = torch.device(_resolve_device(self.device))

        val_slides: list[SlideFeatureRef] | None = params.get("val_slides")
        trace_refs: list[SlideFeatureRef] = list(params.get("trace_slides") or [])
        on_epoch_end: Callable[[], None] | None = params.get("on_epoch_end")
        trace_dir: Path | None = params.get("trace_dir")
        if val_slides is not None:
            train_refs, val_refs = list(slides), list(val_slides)
        else:
            train_refs, val_refs = _split_train_val(slides, val_frac=self.val_frac, seed=self.seed)
        n_train_slides = len(train_refs)
        versions = _version_index([*train_refs, *val_refs])
        mixed_bags = self.aug_mode != "separate" and self.aug_swap_prob > 0
        if self.aug_mode == "separate":
            train_refs = _separate_bags(train_refs)
        if self.val_aug_mode == "separate":
            val_refs = _separate_bags(val_refs)
        self.input_dim = _peek_feature_dim(train_refs[0].features_path)

        net = self._build_net().to(dev)
        optimizer = torch.optim.Adam(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        tracer = MilTrainingTracer(net, out_dir=trace_dir, n_branches=self.n_branches)
        try:
            return self._train(
                net, optimizer, tracer, train_refs, val_refs, trace_refs, versions, mixed_bags,
                rng=rng, dev=dev, progress=progress, prefix=prefix, n_train_slides=n_train_slides,
                validation_source="provided" if val_slides is not None else "internal", on_epoch_end=on_epoch_end,
            )
        finally:
            tracer.close()

    def _train(
        self, net: _MultiBranchGatedAMIL, optimizer: torch.optim.Optimizer, tracer: MilTrainingTracer,
        train_refs: list[SlideFeatureRef], val_refs: list[SlideFeatureRef], trace_refs: list[SlideFeatureRef],
        versions: dict[Path, int], mixed_bags: bool, *, rng: np.random.Generator, dev: torch.device,
        progress: Progress, prefix: str, n_train_slides: int, validation_source: str,
        on_epoch_end: Callable[[], None] | None = None,
    ) -> MilAttentionModel:
        def identity(ref: SlideFeatureRef, *, training: bool) -> BagIdentity:
            if training and mixed_bags and ref.aug_features_paths:
                return BagIdentity(ref.image_id, "mixed", -1)
            index = versions.get(ref.features_path, 0)
            return BagIdentity(ref.image_id, "original" if index == 0 else "augmented", index)

        def scored(rows: list[tuple[SlideFeatureRef, float | None]]) -> list[tuple[BagIdentity, float, float | None]]:
            return [(identity(ref, training=False), float(ref.label), prob) for ref, prob in rows]  # type: ignore[arg-type]
        labels = np.array([float(s.label) for s in train_refs])
        n_pos, n_neg = float((labels == 1).sum()), float((labels == 0).sum())
        w_pos = len(labels) / (2.0 * n_pos) if n_pos > 0 else 1.0
        w_neg = len(labels) / (2.0 * n_neg) if n_neg > 0 else 1.0

        best_state: dict[str, torch.Tensor] | None = None
        best_auprc = -1.0
        epochs_no_improve = 0
        best_epoch = 0
        progress.log(
            f"{prefix}MIL device={dev} train={len(train_refs)} validation={len(val_refs)} "
            f"train_slides={n_train_slides} validation_source={validation_source} "
            f"val_aug_mode={self.val_aug_mode} "
            f"max_epochs={self.max_epochs} min_epochs={self.min_epochs} patience={self.patience} "
            f"average_from_epoch={self.average_from_epoch} "
            f"attention_fusion_tanh_scale={self.attention_fusion_tanh_scale} "
            f"aug_mode={self.aug_mode} "
            f"aug_swap_prob={self.aug_swap_prob} torch={torch.__version__} cuda={torch.version.cuda} "
            f"gpu={torch.cuda.get_device_name(dev) if dev.type == 'cuda' else 'none'} "
            f"trace_slides={len(trace_refs)} trace_dir={tracer.out_dir}"
        )
        averaging = self.average_from_epoch is not None
        # Running equal-weight average of the weights after each epoch from average_from_epoch on.
        # deepcopy (not a fresh build) avoids drawing random numbers, so training is unchanged.
        avg_net: _MultiBranchGatedAMIL | None = None
        n_averaged = 0
        step = 0
        with TrainingProgress(progress, self.max_epochs, prefix).display() as feedback:
            for _epoch in range(self.max_epochs):
                feedback.start_epoch()
                net.train()
                seconds = {"data": 0.0, "train": 0.0, "validation": 0.0, "test": 0.0}
                shuffled = [train_refs[idx] for idx in rng.permutation(len(train_refs))]
                for ref in feedback.phase(shuffled, "train"):
                    started = perf_counter()
                    bag = _load_training_bag(
                        ref, aug_swap_prob=self.aug_swap_prob, aug_mode=self.aug_mode, rng=rng
                    )
                    loaded = perf_counter()
                    seconds["data"] += loaded - started
                    if bag.shape[0] == 0:
                        feedback.skipped += 1
                        continue
                    x = torch.from_numpy(bag).to(dev)
                    y = torch.tensor(float(ref.label), device=dev)
                    optimizer.zero_grad()
                    tracer.begin_step()
                    loss, nll, div_loss, probability = net.objective_terms(
                        x, y, w_pos, w_neg, lambda_div=self.lambda_div
                    )
                    tracer.end_forward()
                    loss.backward()
                    tracer.before_optimizer_step()
                    optimizer.step()
                    step += 1
                    tracer.end_step(
                        epoch=_epoch + 1, step=step, identity=identity(ref, training=True),
                        label=float(ref.label), n_tiles=int(bag.shape[0]), total=loss, classification=nll,
                        diversity=div_loss, probability=probability,
                        class_weight=w_pos if float(ref.label) == 1 else w_neg,
                    )
                    feedback.record_loss(float(loss.detach().item()))
                    seconds["train"] += perf_counter() - loaded

                metrics = ""
                eligible, improved = True, False
                val_scores: list[tuple[SlideFeatureRef, float | None]] = []
                test_scores: list[tuple[SlideFeatureRef, float | None]] = []
                avg_test_scores: list[tuple[SlideFeatureRef, float | None]] = []
                in_average = averaging and _epoch + 1 >= self.average_from_epoch  # type: ignore[operator]
                if in_average:
                    n_averaged += 1
                    if avg_net is None:
                        avg_net = _detached_copy(net)
                    else:
                        _update_average(avg_net, net, n_averaged)
                if averaging:
                    eligible = in_average
                    if val_refs:
                        started = perf_counter()
                        auprc, auroc = _validation_metrics(
                            net, val_refs, device=dev, feedback=feedback, scores_out=val_scores
                        )
                        seconds["validation"] = perf_counter() - started
                        metrics = f" val_auprc={auprc:.4f} val_auroc={auroc:.4f} (monitored only)"
                    metrics += f" averaged_epochs={n_averaged}"
                elif val_refs:
                    started = perf_counter()
                    auprc, auroc = _validation_metrics(
                        net, val_refs, device=dev, feedback=feedback, scores_out=val_scores
                    )
                    seconds["validation"] = perf_counter() - started
                    # Epochs before min_epochs are neither kept nor counted toward patience.
                    eligible = _epoch + 1 >= self.min_epochs
                    improved = eligible and auprc > best_auprc
                    if improved:
                        best_auprc = auprc
                        best_epoch = _epoch + 1
                        best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                        epochs_no_improve = 0
                    elif eligible:
                        epochs_no_improve += 1
                    metrics = f" val_auprc={auprc:.4f} val_auroc={auroc:.4f}" + (
                        f"{' (best)' if improved else ''} best_epoch={best_epoch} "
                        f"best_auprc={best_auprc:.4f} patience={epochs_no_improve}/{self.patience}"
                        if eligible else f" (before min_epochs={self.min_epochs})"
                    )
                else:
                    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                    best_epoch = _epoch + 1
                if trace_refs:
                    started = perf_counter()
                    test_scores = _score_bags(net, trace_refs, device=dev, feedback=feedback, phase="test")
                    if avg_net is not None:
                        avg_test_scores = _score_bags(
                            avg_net, trace_refs, device=dev, feedback=feedback, phase="test (averaged)"
                        )
                    seconds["test"] = perf_counter() - started
                epoch_trace = tracer.end_epoch(
                    epoch=_epoch + 1, val=scored(val_scores), test=scored(test_scores), w_pos=w_pos, w_neg=w_neg,
                    lr=float(optimizer.param_groups[0]["lr"]), eligible=eligible, improved=improved,
                    skipped=feedback.skipped, seconds=seconds, averaged=in_average,
                    test_average=scored(avg_test_scores),
                )
                if on_epoch_end is not None:
                    on_epoch_end()
                elapsed = feedback.finish_epoch()
                progress.log(
                    f"{prefix}epoch={_epoch + 1}/{self.max_epochs} "
                    f"loss={feedback.mean_loss} skipped={feedback.skipped} elapsed={duration(elapsed)}"
                    f" validation_skipped={feedback.validation_skipped}"
                    f"{metrics} ETA to {self.max_epochs} epochs={feedback.budget_eta()}"
                    f" loss_spikes={epoch_trace['loss_spikes']} grad_spikes={epoch_trace['grad_spikes']}"
                    f" max_grad_total={epoch_trace['max_grad_total']:.4g}"
                    + (f" test_auprc={epoch_trace['test_auprc']:.4f}" if trace_refs else "")
                    + (f" test_average_auprc={epoch_trace['test_average_auprc']:.4f}"
                       if trace_refs and avg_net is not None else "")
                )
                if not averaging and val_refs and not improved and epochs_no_improve >= self.patience:
                    progress.log(f"{prefix}early stopping; restoring best_epoch={best_epoch}")
                    break
            else:
                if not averaging:
                    progress.log(f"{prefix}epoch budget exhausted; selected_epoch={best_epoch}")
            kept = (
                f"averaged_epochs={self.average_from_epoch}-{feedback.completed}" if averaging
                else f"selected_epoch={best_epoch}"
            )
            progress.log(
                f"{prefix}training complete epochs={feedback.completed}/{self.max_epochs} "
                f"{kept} elapsed={duration(feedback.elapsed)}"
            )
            progress.log(f"{prefix}training trace {tracer.summary()}")

        if averaging:
            assert avg_net is not None
            best_state = {k: v.detach().cpu().clone() for k, v in avg_net.state_dict().items()}
        self._state_dict = best_state
        return self

    def predict_score(self, inputs: NDArray[np.float32], *, device: str | None = None) -> float:
        """Return the slide probability without attribution or gradient tracking."""
        dev = torch.device(_resolve_device(device or self.device))
        net = _inference_net(self, str(dev))
        with torch.inference_mode():
            x = torch.from_numpy(np.asarray(inputs, dtype=np.float32)).to(dev)
            probability, _, _, _ = net(x)
            return float(probability.item())

    def predict(
        self, inputs: NDArray[np.float32], *, device: str | None = None
    ) -> tuple[
        float, NDArray[np.float32], NDArray[np.float32], NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]
    ]:
        """Score one slide's tile bag with gradient-based tile/slide attribution.

        Returns ``(risk_prob, patch_embeddings[N,L], weighted_attention[N],
        tile_gradients[N], slide_embedding[128], slide_embedding_grad[128])``.
        """
        dev = torch.device(_resolve_device(device or self.device))
        net = _inference_net(self, str(dev))
        net.zero_grad()
        x = torch.from_numpy(np.asarray(inputs, dtype=np.float32)).to(dev)
        (
            risk_prob,
            patch_embeddings,
            weighted_attention,
            tile_gradients,
            slide_embedding,
            slide_embedding_grad,
        ) = net.forward_with_attribution(x)
        return (
            risk_prob,
            patch_embeddings.cpu().numpy(),
            weighted_attention.cpu().numpy(),
            tile_gradients.cpu().numpy(),
            slide_embedding.cpu().numpy(),
            slide_embedding_grad.cpu().numpy(),
        )


@lru_cache(maxsize=1)
def _inference_net(model: MilAttentionModel, device: str) -> _MultiBranchGatedAMIL:
    net = model._build_net().to(device)
    net.eval()
    return net


def train_mil(
    slides: list[SlideFeatureRef],
    *,
    aug_swap_prob: float = 0.5,
    aug_mode: Literal["replace", "augment", "separate"] = "replace",
    val_aug_mode: Literal["originals", "separate"] = "originals",
    n_branches: int = 4,
    num_heads: int = 4,
    dropout_rate: float = 0.1,
    attention_fusion_tanh_scale: float = 1.0,
    lambda_div: float = 0.01,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    max_epochs: int = 20,
    patience: int = 5,
    min_epochs: int = 1,
    average_from_epoch: int | None = None,
    val_frac: float = 0.15,
    seed: int = 42,
    device: str = "cuda",
    progress: Progress = DEFAULT_PROGRESS,
    fold: int | None = None,
    val_slides: list[SlideFeatureRef] | None = None,
    trace_dir: Path | None = None,
    trace_slides: list[SlideFeatureRef] | None = None,
    on_epoch_end: Callable[[], None] | None = None,
) -> Model:
    """Fit one A-MIL model on a fold's training slides.

    GRAIN: one fold (all of its train slides) per call. Tiles are streamed from
    each slide's ``features_path`` (background tiles excluded via
    ``background_path``). Augmented features come from ``aug_features_paths``
    (an empty tuple disables augmentation). With ``aug_mode="replace"``
    (default), each tile swaps with probability ``aug_swap_prob``, choosing
    uniformly among the attached augmentations. With ``aug_mode="augment"``,
    originals are retained and each augmentation independently appends tile
    embeddings with probability ``aug_swap_prob``. With ``aug_mode="separate"``,
    every original and each augmentation is a separate, independently shuffled
    training bag; ``aug_swap_prob`` is not used. Expansion happens after the
    train/validation split.

    Early stopping monitors AUPRC on an internal ``val_frac`` split carved out of
    ``slides``. When ``val_slides`` is given, it monitors those slides instead, every
    slide in ``slides`` is trained on, and ``val_frac`` is not used. Validation scores
    original bags only, unless ``val_aug_mode="separate"``: then each original and
    each augmentation of a validation slide is a separate validation bag.
    Epochs before ``min_epochs`` are validated but cannot be kept, and do not count
    toward ``patience``.

    With ``average_from_epoch``, no epoch is selected: all ``max_epochs`` run without
    early stopping, and the fitted weights are the equal-weight mean of the weights
    after each epoch from ``average_from_epoch`` on. Validation slides, if any, are
    monitored only.

    ``attention_fusion_tanh_scale`` sets the scale ``c`` of the Tanh at the end of each
    attention branch's fusion layer, ``c * tanh(s / c)``: tile scores are bounded to
    ``(-c, c)`` before the softmax. ``1`` is the reference ``tanh``; ``inf`` removes it.

    Early stopping monitors AUPRC on an internal ``val_frac`` split carved out
    of ``slides`` (this fold's CV test slides are never visible here -- they are
    scored later by :func:`infer_mil`).

    Training runs with strict deterministic torch algorithms, so repeated fits with the
    same inputs and seed give identical weights on the same software and GPU model.

    Every fit records a training trace (see :mod:`helios.components.mil_trace`): it is
    written to ``trace_dir`` when given, and summarized in the log either way. Slides in
    ``trace_slides`` are scored after every epoch for the trace only; they never affect
    training or epoch selection. ``on_epoch_end`` is called after each epoch's trace is written.

    Returns the fitted :class:`~helios.models.base.Model` (persisted as a bundle).
    """
    model = MilAttentionModel(
        n_branches=n_branches,
        num_heads=num_heads,
        dropout_rate=dropout_rate,
        attention_fusion_tanh_scale=attention_fusion_tanh_scale,
        lambda_div=lambda_div,
        lr=lr,
        weight_decay=weight_decay,
        max_epochs=max_epochs,
        patience=patience,
        min_epochs=min_epochs,
        average_from_epoch=average_from_epoch,
        val_frac=val_frac,
        seed=seed,
        aug_swap_prob=aug_swap_prob,
        aug_mode=aug_mode,
        val_aug_mode=val_aug_mode,
        device=device,
    )
    return model.fit(
        slides, progress=progress, fold_label=fold, val_slides=val_slides, trace_dir=trace_dir,
        trace_slides=trace_slides, on_epoch_end=on_epoch_end,
    )


def infer_mil_score(
    model: MilAttentionModel,
    *,
    features_path: Path,
    background_path: Path | None = None,
    device: str = "cuda",
) -> float:
    """Score one foreground tile bag without generating attribution artifacts."""
    feats, _ = _load_inference_bag(features_path, background_path)
    if feats.shape[0] == 0:
        raise ValueError(f"No foreground tiles found for {features_path}.")
    return model.predict_score(feats, device=device)


def infer_mil(
    model: Model,
    *,
    features_path: Path,
    background_path: Path | None = None,
    device: str = "cuda",
) -> MilSlideOutputs:
    """Score ONE slide with a fitted A-MIL model.

    GRAIN: one slide per call; tiles are streamed from ``features_path``
    (background excluded via ``background_path``). One gradient backward pass
    (through the pre-sigmoid logit) additionally produces gradient-weighted
    per-tile attention/saliency and the 128-dim penultimate slide embedding +
    its gradient.
    """
    feats, tile_ids = _load_inference_bag(features_path, background_path)
    if feats.shape[0] == 0:
        raise ValueError(f"No foreground tiles found for {features_path}.")

    (
        risk_score,
        patch_embeddings,
        weighted_attention,
        tile_gradients,
        slide_embedding,
        slide_embedding_grad,
    ) = model.predict(feats, device=device)  # type: ignore[call-arg]

    attention_df = pd.DataFrame(
        {"tile_id": tile_ids, "attention": weighted_attention, "tile_gradient": tile_gradients}
    )

    return MilSlideOutputs(
        patch_embeddings=patch_embeddings,
        attention=attention_df,
        slide_embedding=slide_embedding.astype(np.float32),
        slide_embedding_grad=slide_embedding_grad.astype(np.float32),
        risk_score=risk_score,
    )


def reduce_whole_image_risk(
    per_fold_scores: pd.DataFrame,
    splits: pd.DataFrame | None,
) -> pd.DataFrame:
    """Collapse K per-fold whole-image scores to one row per image.

    Out-of-fold (each image scored by its test-fold model) on a CV cohort;
    ensemble-average when ``splits`` is ``None`` (deploy). Emits a ``fold``
    provenance column (test fold; null on deploy).
    """
    if per_fold_scores.empty:
        return pd.DataFrame(columns=["image_id", "risk_score", "fold"])

    if splits is None:
        reduced = per_fold_scores.groupby("image_id", as_index=False)["risk_score"].mean()
        reduced["fold"] = None
        return reduced

    test_rows = splits.loc[splits["split"] == "test", ["image_id", "fold"]]
    reduced = test_rows.merge(per_fold_scores, on=["image_id", "fold"], how="left")
    return reduced[["image_id", "risk_score", "fold"]]


# =================================================================
# Internal helpers
# =================================================================
def _resolve_device(device: str) -> str:
    if device.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return device


@contextmanager
def _deterministic_torch() -> Iterator[None]:
    """Enable strict deterministic algorithms, then restore the caller's settings."""
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    benchmark = torch.backends.cudnn.benchmark
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)
        torch.backends.cudnn.benchmark = benchmark


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _peek_feature_dim(path: Path) -> int:
    from helios.data.hdf5 import array_dataset

    with h5py.File(path, "r") as h:
        return int(array_dataset(h, "features").shape[-1])


def _read_hdf5_features(path: Path, rows: NDArray[np.int64] | None = None) -> NDArray[np.float32]:
    """The feature rows ``rows`` (sorted, unique; all rows when ``None``) without reading the others."""
    from helios.data.hdf5 import array_dataset

    with h5py.File(path, "r") as h:
        return _read_feature_rows(array_dataset(h, "features"), rows)


def _read_feature_rows(data: h5py.Dataset, rows: NDArray[np.int64] | None) -> NDArray[np.float32]:
    if rows is None or len(rows) == data.shape[0]:
        return np.asarray(data[()], dtype=np.float32)
    if len(rows) == 0:
        return np.empty((0, *data.shape[1:]), dtype=np.float32)
    return np.asarray(data[rows], dtype=np.float32)


def _read_foreground(
    features_path: Path, background_path: Path | None
) -> tuple[NDArray[np.float32], NDArray[np.int64], NDArray[np.int64]]:
    """``(features, rows, tile_ids)`` of the foreground tiles; background rows are never read.

    ``rows`` are the foreground row indices in the feature file (for reading
    row-aligned augmentation files); ``tile_ids`` are their tile ids.
    """
    from helios.data.hdf5 import array_dataset

    with h5py.File(features_path, "r") as h:
        data = array_dataset(h, "features")
        is_background, tile_ids = _read_tile_background(background_path, int(data.shape[0]))
        rows = np.flatnonzero(~is_background)
        return _read_feature_rows(data, rows), rows, tile_ids[rows]


def _read_tile_background(path: Path | None, n_tiles: int) -> tuple[NDArray[np.bool_], NDArray[np.int64]]:
    from helios.data.io import ordinal_tile_table

    if path is None or not Path(path).exists():
        return np.zeros(n_tiles, dtype=bool), np.arange(n_tiles, dtype=np.int64)
    table = ordinal_tile_table(pd.read_parquet(path))
    if len(table) != n_tiles:
        raise ValueError(f"{path}: background has {len(table)} rows, but features have {n_tiles}.")
    flag_column = "tile_background" if "tile_background" in table.columns else "is_background"
    return table[flag_column].to_numpy(dtype=bool), table["tile_id"].to_numpy(dtype=np.int64)


def _separate_bags(refs: list[SlideFeatureRef]) -> list[SlideFeatureRef]:
    """One reference per bag: each slide's original, then each of its augmentations."""
    return [
        replace(ref, features_path=path, aug_features_paths=())
        for ref in refs
        for path in (ref.features_path, *ref.aug_features_paths)
    ]


def _load_training_bag(
    ref: SlideFeatureRef,
    *,
    aug_swap_prob: float,
    aug_mode: Literal["replace", "augment", "separate"],
    rng: np.random.Generator,
) -> NDArray[np.float32]:
    feats, foreground, _ = _read_foreground(ref.features_path, ref.background_path)

    aug_paths = ref.aug_features_paths
    if aug_mode == "separate" and aug_paths:
        raise ValueError("Separate-bag training references must be expanded before loading.")
    if aug_paths and aug_swap_prob > 0 and feats.shape[0] > 0:
        aug_stacks = [_read_hdf5_features(p, foreground) for p in aug_paths]
        if aug_mode == "replace":
            swap = rng.random(feats.shape[0]) < aug_swap_prob
            if swap.any():
                feats = feats.copy()
                if len(aug_stacks) == 1:
                    feats[swap] = aug_stacks[0][swap]
                else:
                    choice = rng.integers(0, len(aug_stacks), size=int(swap.sum()))
                    swap_indices = np.flatnonzero(swap)
                    for k, stack in enumerate(aug_stacks):
                        sel = swap_indices[choice == k]
                        if sel.size:
                            feats[sel] = stack[sel]
        else:
            extra_bags = [feats]
            for stack in aug_stacks:
                swap = rng.random(feats.shape[0]) < aug_swap_prob
                if swap.any():
                    extra_bags.append(stack[swap])
            if len(extra_bags) > 1:
                feats = np.concatenate(extra_bags, axis=0)

    return feats


def _load_inference_bag(
    features_path: Path, background_path: Path | None
) -> tuple[NDArray[np.float32], NDArray[np.int64]]:
    feats, _, tile_ids = _read_foreground(features_path, background_path)
    return feats, tile_ids


def _split_train_val(
    slides: list[SlideFeatureRef], *, val_frac: float, seed: int
) -> tuple[list[SlideFeatureRef], list[SlideFeatureRef]]:
    if val_frac <= 0 or len(slides) < 4:
        return list(slides), []
    labels = [s.label for s in slides]
    counts = pd.Series(labels).value_counts()
    stratify = labels if len(counts) > 1 and counts.min() >= 2 else None
    train, val = train_test_split(slides, test_size=val_frac, random_state=seed, stratify=stratify)
    return list(train), list(val)


def _validation_metrics(
    net: _MultiBranchGatedAMIL, val_refs: list[SlideFeatureRef], *, device: torch.device,
    feedback: TrainingProgress | None = None,
    scores_out: list[tuple[SlideFeatureRef, float | None]] | None = None,
) -> tuple[float, float]:
    """Validation ``(auprc, auroc)``; ``auprc`` drives early stopping, ``auroc`` is reported alongside it.

    Each bag's probability (``None`` for an empty bag) is appended to ``scores_out`` when given.
    """
    scores = _score_bags(net, val_refs, device=device, feedback=feedback, phase="valid")
    if scores_out is not None:
        scores_out.extend(scores)
    probs = [prob for _, prob in scores if prob is not None]
    labels = [int(ref.label) for ref, prob in scores if prob is not None]  # type: ignore[arg-type]
    if len(set(labels)) < 2:
        return 0.0, 0.0
    return float(average_precision_score(labels, probs)), float(roc_auc_score(labels, probs))


def _score_bags(
    net: _MultiBranchGatedAMIL, refs: list[SlideFeatureRef], *, device: torch.device,
    feedback: TrainingProgress | None = None, phase: str = "valid",
) -> list[tuple[SlideFeatureRef, float | None]]:
    """Each bag's probability in eval mode, or ``None`` when no foreground tiles remain."""
    net.eval()
    scores: list[tuple[SlideFeatureRef, float | None]] = []
    with torch.no_grad():
        for ref in feedback.phase(refs, phase) if feedback is not None else refs:
            bag, _, _ = _read_foreground(ref.features_path, ref.background_path)
            if bag.shape[0] == 0:
                if feedback is not None and phase == "valid":
                    feedback.validation_skipped += 1
                scores.append((ref, None))
                continue
            prob, _, _, _ = net(torch.from_numpy(bag).to(device))
            scores.append((ref, float(prob.item())))
    return scores


def _detached_copy(net: _MultiBranchGatedAMIL) -> _MultiBranchGatedAMIL:
    """A gradient-free copy of ``net`` without its forward hooks (no random numbers drawn)."""
    copy = deepcopy(net)
    for module in copy.modules():
        module._forward_hooks.clear()
    for param in copy.parameters():
        param.grad = None
    copy.requires_grad_(False)
    return copy


def _update_average(average: _MultiBranchGatedAMIL, net: _MultiBranchGatedAMIL, count: int) -> None:
    """Fold ``net``'s weights into the running mean held by ``average`` (``count`` epochs so far)."""
    with torch.no_grad():
        avg_tensors = [v for v in average.state_dict().values() if v.is_floating_point()]
        new_tensors = [v.detach() for v in net.state_dict().values() if v.is_floating_point()]
        torch._foreach_lerp_(avg_tensors, new_tensors, 1.0 / count)


def _version_index(refs: list[SlideFeatureRef]) -> dict[Path, int]:
    """Map each feature path to its slide version: 0 for the original, ``i`` for the i-th augmentation."""
    index: dict[Path, int] = {}
    for ref in refs:
        index[ref.features_path] = 0
        for i, path in enumerate(ref.aug_features_paths, 1):
            index[path] = i
    return index
