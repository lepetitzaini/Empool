"""Training and evaluation (notes, Section 2.6).

    from Lefschetz.Training import Config, fit
    summary = fit(Config(dataset="zinc", seed=0, device="cuda"))

"rb" and "mc" use one downstream trajectory with an independent auxiliary forest per
conditional law. "rb" integrates out its roots. Both require ungated, unregularised training.
T1 ("rloo") and T3 ("value") differentiate the sampled forest law with leave-one-out REINFORCE.
T3 also differentiates the loss through the value gates. T2 ("magic") uses one draw and the gate gradient alone.
Unregularised T1 computes only the forest scores needed by RLOO. Set log_t1_entropy=True
to report detached conditional entropy on the same draws.
Evaluation takes the MAP matching (eval_mode="map") or averages eval_copies samples (eval_mode="sample").

Unbiasedness of T1 needs each graph's loss to depend on its own draws only: the model has no batch
statistics after pooling, the advantages are not normalised, and the regularisers are folded into
the advantage (rloo_loss). Gradient clipping (clip) rescales the ordinary Adam gradients; it is off
by default. With scorer_optimizer="natural", only the non-scorer Adam parameters are clipped and
weight-decayed. The learned scorers use a direct, safeguarded projected natural-gradient increment,
on the same rb/mc surrogate gradient and sampled history. The scorer's initial step size follows
the multiplier of the ordinary learning-rate schedule; it has no Adam moments.

Data loading runs in the main process by default (num_workers=0): a batch is a few vectorised
gathers (under a millisecond for 128 molecules), and worker processes would only add start-up cost;
on Windows each one would also receive its own copy of the dataset.

A run lives in out/name/: config.json, metrics.jsonl (one line per epoch), last.pt (everything
needed to resume), best.pt (best validation epoch) and summary.json. A run with an existing last.pt
resumes from it (resume=True), so a SLURM job can be requeued; time_limit stops cleanly before the
wall-clock limit.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import random
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn.functional as F
from filelock import FileLock
from torch import Tensor

from .data import Batch, Data, DatasetInfo, DatasetSpec, load_spec, loader
from .data.audit import check_fingerprints, preprocessing_sha256
from .MatchingSampler import MatchingSample, ProbabilityRequest
from .FeaturePooling import PoolingMode, check_feature_pooling
from .FlowMP import MessagePassing, check_message_passing
from .Model import EmpoolNet, TrainabilityCheck, check_deterministic, count_parameters
from .NaturalGradient import NaturalGradientOptions, NaturalGradientResult, solve_natural_gradient
from .NGProfiling import StageProfiler, timed
from .PairingGraph import PairingRule, canonical_rule
from .OneSample import one_sample_loss
from .RLOO import rloo_loss
from .Scorer import ABSOLUTE_MODES, check_margin, check_span
from .ScoreReplay import ScoreReplay


def _experiment(settings: Mapping[str, Any]) -> dict[str, Any]:
    """Settings that must agree before reusing a checkpoint."""
    operational = {"out", "name", "resume", "epochs", "time_limit", "num_workers", "check_steps", "device",
                   "log_t1_entropy", "log_scorer_gradients"}
    # Preserve checkpoint compatibility and run IDs for the original data protocol.
    for key, default in (("lifting", "auto"), ("split_protocol", "auto"), ("fold", 0),
                         ("num_folds", 10), ("eval_seed", None), ("min_class", 50), ("version", "latest"),
                         ("balanced", False), ("balance_seed", 42), ("target_count", None), ("n_moves", 30),
                         ("max_vertices", None), ("min_margin", None)):
        if settings.get(key, default) == default:
            operational.add(key)
    if settings.get("block_layout", "auto") == "auto":
        operational.add("block_layout")  # preserve run IDs of existing configs
    # Missing fields in older checkpoints imply legacy pooling.
    if settings.get("feature_pooling", "legacy") == "legacy":
        operational.add("feature_pooling")
    if settings.get("feature_pooling") not in ("full", "no_separation"):
        operational.add("relevance_dim")
    # Preserve existing run IDs, but distinguish explicit scheduling experiments.
    for key, default in (("first_check", 4), ("compact_threshold", 0.5), ("message_passing", "cellular")):
        if settings.get(key, default) == default:
            operational.add(key)
    # The default Adam experiment is bit-for-bit hash/checkpoint compatible with
    # older configs. NG settings are meaningful only for natural scorer updates.
    if settings.get("scorer_optimizer", "adam") == "adam":
        operational.add("scorer_optimizer")
        operational.update("ng_" + f.name for f in dataclasses.fields(NaturalGradientOptions))
    experiment = {k: v for k, v in settings.items() if k not in operational}
    # Existing run directories hash the integer ablation under its old name.
    if experiment.get("rule") == "kappa":
        experiment["rule"] = "eps"
    return experiment


@dataclass
class Config:
    """Every setting of a run. Defaults: ZINC, T1 with S = 4, the CWN / CIN++ optimisation protocol."""

    # data
    dataset: str = "zinc"
    root: str = "data"
    max_ring: Optional[int] = None          # molecules; default per dataset (Datasets.RING_DEFAULTS)
    task: Optional[str] = None              # MANTRA: orientability | betti | name | homeomorphism
    features: str = "none"                  # MANTRA, TU or mesh feature policy
    split_seed: int = 0                     # generated partitions only
    subdivide_test: bool = False            # MANTRA: also evaluate on the subdivided test set
    lifting: str = dataclasses.field(default="auto", kw_only=True)
    split_protocol: str = dataclasses.field(default="auto", kw_only=True)
    fold: int = dataclasses.field(default=0, kw_only=True)
    num_folds: int = dataclasses.field(default=10, kw_only=True)
    min_class: int = dataclasses.field(default=50, kw_only=True)
    version: str = dataclasses.field(default="latest", kw_only=True)
    eval_seed: Optional[int] = dataclasses.field(default=None, kw_only=True)
    balanced: bool = dataclasses.field(default=False, kw_only=True)
    balance_seed: int = dataclasses.field(default=42, kw_only=True)
    target_count: Optional[int] = dataclasses.field(default=None, kw_only=True)
    n_moves: int = dataclasses.field(default=30, kw_only=True)
    max_vertices: int | None = dataclasses.field(default=None, kw_only=True)
    # model
    channels: int = 64
    encoder_layers: int = 2
    pools: int = 2
    block_layers: int = 1
    jk: str = "cat"                         # cat | last
    readout: str = "sum"                    # sum | mean
    head_layers: int = 2
    dropout: float = 0.0
    max_multiplicity: int = 4
    scorer_layers: int = 2
    pool_layers: int = 2
    gap: Optional[float] = 4.0
    min_margin: Optional[float] = dataclasses.field(default=None, kw_only=True)
    span: Optional[float] = 30.0
    merge: float = 0.0
    rule: PairingRule = "mu"                # mu | kappa
    sampler_dtype: str = "float64"          # float64 | float32
    learn_scores: bool = True
    # estimator (notes, Section 2.6)
    estimator: str = "rloo"                 # rb | mc | rloo (T1) | magic (T2) | value (T3)
    copies: int = 4                         # T1/T3 training draws (>= 2 with RLOO). T2 always uses one.
    entropy_weight: float = 0.0
    ratio_weight: float = 0.0
    ratio_target: float = 0.5
    eval_mode: str = "map"                  # map | sample
    eval_copies: int = 1                    # samples averaged when eval_mode = sample
    # optimisation
    epochs: int = 1000
    batch_size: int = 128
    eval_batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 0.0
    scheduler: str = "plateau"              # plateau | cosine | none
    patience: int = 20                      # plateau
    factor: float = 0.5                     # plateau
    min_lr: float = 1e-5                    # plateau: stop once the learning rate falls below it
    warmup_epochs: int = 0                  # cosine
    clip: Optional[float] = None
    # run
    seed: int = 0
    device: str = "cuda"                    # cuda, cuda:N or cpu
    num_workers: int = 0                    # batches take < 1 ms to build; workers only add start-up cost
    out: str = "runs"
    name: Optional[str] = None              # default: dataset[-task]-seed-config digest
    resume: bool = True
    time_limit: Optional[float] = None      # hours of wall-clock time for this process
    check_steps: int = 20                   # TrainabilityCheck window
    tf32: bool = False                      # TF32 matmuls in the network (the sampler uses sampler_dtype)
    eval_every: int = 1

    pooling: bool = True                    # False skips reduction but keeps the stages
    score_mode: str = "coupled"             # coupled | independent | absolute_linear | absolute_sigmoid
    log_scorer_gradients: bool = dataclasses.field(default=False, kw_only=True)
    log_t1_entropy: bool = False            # exact diagnostic for ungated, unregularised T1
    block_layout: str = "auto"              # auto | component | graph
    first_check: int = 4                   # pure cycle popping only
    compact_threshold: float = 0.5         # maximum active node fraction for compaction
    message_passing: MessagePassing = "cellular"  # cellular | flow | flow_unit
    feature_pooling: PoolingMode = "legacy"
    relevance_dim: int = 16

    # Scorer optimisation (the rest of the network always uses Adam).
    scorer_optimizer: str = "adam"          # adam | natural
    ng_step_size: float = 0.25               # initial direct NG step; follows Adam LR multiplier
    ng_score_damping: float = 1e-3
    ng_parameter_damping: float = 1e-3
    ng_cg_iterations: int = 8
    ng_cg_rtol: float = 1e-10
    ng_score_cap: float = 2.0
    ng_max_backtracks: int = 32
    ng_fisher_mode: str = "full"             # full | diagonal
    ng_fisher_factorization: str = "cholesky"  # cholesky | qr (reference)
    ng_fisher_dtype: str = "float64"
    ng_solver_dtype: str = "float64"

    def __post_init__(self) -> None:
        self.rule = canonical_rule(self.rule)
        check_message_passing(self.message_passing, self.rule, self.pools, self.block_layers)
        check_feature_pooling(self.feature_pooling, self.relevance_dim)
        if self.first_check < 1 or not 0 <= self.compact_threshold <= 1:
            raise ValueError("require first_check >= 1 and compact_threshold in [0, 1]")
        if self.estimator in ("rb", "mc"):
            if self.entropy_weight or self.ratio_weight or self.log_t1_entropy:
                raise ValueError("rb and mc do not compute exact entropy or expected retention")
            self.copies = 1
        if self.block_layout not in ("auto", "graph", "component"):
            raise ValueError(f"unknown block_layout {self.block_layout!r}")
        if self.eval_mode not in ("map", "sample"):
            raise ValueError(f"unknown eval_mode {self.eval_mode!r}")
        if self.eval_copies < 1:
            raise ValueError("eval_copies must be positive")
        check_margin(self.min_margin, self.gap, self.merge, self.score_mode)
        check_span(self.score_mode, self.span)
        if self.scorer_optimizer not in ("adam", "natural"):
            raise ValueError(f"unknown scorer_optimizer {self.scorer_optimizer!r}")
        if self.scorer_optimizer == "natural":
            if (self.estimator not in ("rb", "mc") or not self.pooling
                    or self.pools < 1 or not self.learn_scores):
                raise ValueError("natural scorer optimisation requires rb or mc and active learned pooling")
            if not math.isfinite(self.lr) or self.lr <= 0:
                raise ValueError("natural scorer optimisation requires a positive Adam base lr")
            self.natural_gradient_options()  # validate before loading data or starting a run

    def natural_gradient_options(self) -> NaturalGradientOptions:
        values = {f.name: getattr(self, "ng_" + f.name) for f in dataclasses.fields(NaturalGradientOptions)}
        for name in ("fisher_dtype", "solver_dtype"):
            if values[name] not in ("float32", "float64"):
                raise ValueError(f"ng_{name} must be float32 or float64")
            values[name] = getattr(torch, values[name])
        return NaturalGradientOptions(**values)

    def run_name(self) -> str:
        if self.name:
            return self.name
        parts = [self.dataset] + ([self.task] if self.task else []) + [f"s{self.seed}"]
        encoded = json.dumps(_experiment(dataclasses.asdict(self)), sort_keys=True, separators=(",", ":")).encode()
        return "-".join([*parts, hashlib.sha256(encoded).hexdigest()[:16]])

    def dataset_spec(self) -> DatasetSpec:
        return DatasetSpec(self.dataset, lifting=self.lifting, max_ring=self.max_ring,
                           task=self.task, features=self.features, split_protocol=self.split_protocol,
                           split_seed=self.split_seed, fold=self.fold, num_folds=self.num_folds,
                           min_class=self.min_class, version=self.version, subdivide_test=self.subdivide_test,
                           balanced=self.balanced, balance_seed=self.balance_seed,
                           target_count=self.target_count, n_moves=self.n_moves, max_vertices=self.max_vertices)

    def replace(self, **changes) -> Config:
        unknown = set(changes) - {f.name for f in dataclasses.fields(self)}
        if unknown:
            raise ValueError(f"unknown settings: {sorted(unknown)}")
        return dataclasses.replace(self, **changes)

    @classmethod
    def from_file(cls, path: Optional[str] = None, overrides: Sequence[str] = ()) -> Config:
        """Load JSON or YAML settings, then `key=value` overrides (parsed as YAML)."""
        import yaml

        values: dict[str, Any] = {}
        if path:
            with open(path, encoding="utf-8") as f:
                # JSON dumps use exponents such as 1e-10, which PyYAML can read as strings.
                if Path(path).suffix.lower() == ".json":
                    values.update(json.load(f) or {})
                else:
                    values.update(yaml.safe_load(f) or {})
        for item in overrides:
            key, _, raw = item.partition("=")
            if not _:
                raise ValueError(f"override {item!r} is not key=value")
            values[key.strip()] = yaml.safe_load(raw)
        return cls().replace(**values)


# ------------------------------------------------------------------------- building blocks


def build_model(cfg: Config, info: DatasetInfo) -> EmpoolNet:
    if cfg.estimator not in ("rb", "mc", "rloo", "magic", "value"):
        raise ValueError(f"unknown estimator {cfg.estimator!r}")
    return EmpoolNet(
        info.dim, info.in_channels, info.out_channels, channels=cfg.channels, encoder_layers=cfg.encoder_layers,
        pools=cfg.pools, block_layers=cfg.block_layers, jk=cfg.jk, readout=cfg.readout, head_layers=cfg.head_layers,
        dropout=cfg.dropout, max_multiplicity=cfg.max_multiplicity, gate=cfg.estimator if cfg.estimator in ("magic", "value") else "none",
        message_passing=cfg.message_passing,
        feature_pooling=cfg.feature_pooling, relevance_dim=cfg.relevance_dim,
        one_sample=cfg.estimator if cfg.estimator in ("rb", "mc") else None,
        gap=cfg.gap, min_margin=cfg.min_margin, span=cfg.span, merge=cfg.merge,
        rule=cfg.rule, scorer_layers=cfg.scorer_layers,
        pool_layers=cfg.pool_layers, sampler_dtype=getattr(torch, cfg.sampler_dtype), learn_scores=cfg.learn_scores,
        pooling=cfg.pooling, score_mode=cfg.score_mode, block_layout=cfg.block_layout,
        first_check=cfg.first_check, compact_threshold=cfg.compact_threshold,
    )


def direct_step_parameters(cfg: Config, model: EmpoolNet) -> tuple[Tensor, ...]:
    """Parameters updated by direct NG increments (never by the Adam optimiser)."""
    if cfg.scorer_optimizer != "natural":
        return ()
    return tuple(p for pool in model.pools for p in pool.scorer.parameters() if p.requires_grad)


def build_optimizer(cfg: Config, model: EmpoolNet) -> torch.optim.Adam:
    """Adam for all trainable parameters in legacy mode; only non-scorers in NG mode."""
    direct = {id(p) for p in direct_step_parameters(cfg, model)}
    params = [p for p in model.parameters() if p.requires_grad and id(p) not in direct]
    if not params:
        raise ValueError("no trainable parameters for Adam")
    return torch.optim.Adam(params, lr=cfg.lr, weight_decay=cfg.weight_decay)


def per_graph_loss(pred: Tensor, y: Tensor, loss: str) -> Tensor:
    """(N,) task loss of each row: mean over targets (NaN targets are ignored by bce)."""
    if loss == "l1":
        return (pred - y).abs().mean(1)
    if loss == "mse":
        return (pred - y).pow(2).mean(1)
    if loss == "bce":
        valid = ~torch.isnan(y)
        terms = F.binary_cross_entropy_with_logits(pred, torch.nan_to_num(y), reduction="none")
        return (terms * valid).sum(1) / valid.sum(1).clamp(min=1)
    if loss == "ce":
        return F.cross_entropy(pred, y.reshape(-1).long(), reduction="none")
    raise ValueError(f"unknown loss {loss!r}")


def scores(pred: Tensor, task: str) -> Tensor:
    """Predictions in the space where metrics are computed and samples are averaged."""
    if task in ("binary", "multilabel"):
        return torch.sigmoid(pred)
    if task == "multiclass":
        return torch.softmax(pred, dim=1)
    return pred


def metrics(score: np.ndarray, y: np.ndarray, info: DatasetInfo) -> dict[str, float]:
    """The dataset's metric (key "metric") and a few others, from scores (see scores()) and targets."""
    out: dict[str, float] = {}
    if info.metric == "mae":
        out["metric"] = float(np.abs(score - y).mean())
    elif info.metric in ("rocauc", "ap"):
        from sklearn.metrics import average_precision_score, roc_auc_score

        fn = roc_auc_score if info.metric == "rocauc" else average_precision_score
        values = []
        for t in range(y.shape[1]):  # OGB / LRGB: tasks with both classes present, averaged
            valid = ~np.isnan(y[:, t])
            if valid.any() and 0 < y[valid, t].sum() < valid.sum():
                values.append(fn(y[valid, t], score[valid, t]))
        out["metric"] = float(np.mean(values)) if values else float("nan")
        if info.task == "binary":
            out["accuracy"] = float(((score > 0.5) == (y > 0.5)).mean())
    elif info.metric == "balanced_accuracy":
        from sklearn.metrics import balanced_accuracy_score, f1_score

        truth = y.reshape(-1)
        pred = (score.reshape(-1) > 0.5).astype(int) if info.task == "binary" else score.argmax(1)
        out["metric"] = float(balanced_accuracy_score(truth, pred))
        out["accuracy"] = float((truth == pred).mean())
        out["macro_f1"] = float(f1_score(truth, pred, average="macro", zero_division=0))
    elif info.metric == "accuracy":
        out["metric"] = float((score.argmax(1) == y.reshape(-1)).mean())
        try:
            from sklearn.metrics import roc_auc_score

            present = np.unique(y)
            if len(present) == score.shape[1]:
                out["rocauc"] = float(roc_auc_score(y.reshape(-1), score, multi_class="ovr"))
        except ValueError:
            pass
    elif info.metric == "betti_accuracy":  # MANTRA: regression, rounded
        hit = np.rint(score) == y
        for k in range(y.shape[1]):
            out[f"betti_{k}"] = float(hit[:, k].mean())
        out["exact"] = float(hit.all(1).mean())
        out["metric"] = float(hit[:, 1:].mean()) if y.shape[1] > 1 else float(hit.mean())  # beta_0 is always 1
    else:
        raise ValueError(f"unknown metric {info.metric!r}")
    return out


def regularised(loss: Tensor, samples: Sequence[MatchingSample], cfg: Config) -> Tensor:
    """loss - entropy_weight * H + ratio_weight * ratio terms, per graph, differentiated pathwise.
    Used for pathwise-only training. RLOO includes this same cost in its leave-one-out advantages."""
    J = loss
    if cfg.entropy_weight and samples:
        J = J - cfg.entropy_weight * torch.stack([s.entropy for s in samples]).sum(0).to(loss.dtype)
    if cfg.ratio_weight:
        for s in samples:
            for lv in s.levels.values():
                n = lv.num_nodes
                term = (lv.expected_roots.to(loss.dtype) / n.clamp(min=1) - cfg.ratio_target) ** 2
                J = J + cfg.ratio_weight * torch.where(n > 0, term, 0.0)
    return J


class Stats:
    """Running sums of detached tensors and host numbers, synchronised once when read."""

    def __init__(self) -> None:
        self.sums: dict[str, Any] = {}
        self.counts: dict[str, int] = {}
        self.maxima: dict[str, float] = {}

    def add(self, key: str, value, count: int = 1) -> None:
        value = value.detach() if isinstance(value, Tensor) else value
        self.sums[key] = self.sums.get(key, 0) + value * count
        self.counts[key] = self.counts.get(key, 0) + count

    def add_retention(self, initial: Sequence[int], stages: Sequence[Sequence[int]], copies: int) -> None:
        original = [n * copies for n in initial]
        previous = original
        for i, sizes in enumerate(stages, start=1):
            for k, kept in enumerate(sizes):
                for prefix, denom in (("kept", original[k]), ("step_kept", previous[k])):
                    if denom:
                        key = f"{prefix}{i}_{k}"
                        self.sums[key] = self.sums.get(key, 0) + kept
                        self.counts[key] = self.counts.get(key, 0) + denom
            previous = sizes

    def add_max(self, key: str, value: float) -> None:
        self.maxima[key] = max(value, self.maxima.get(key, value))

    def mean(self) -> dict[str, float]:
        return {**{k: float(v) / self.counts[k] for k, v in self.sums.items()}, **self.maxima}


def train_step(model: EmpoolNet, batch: Batch, cfg: Config, info: DatasetInfo, stats: Stats, *,
               score_replays: list[ScoreReplay | None] | None = None) -> Tensor:
    """The mean surrogate for one batch. Optionally retain fixed-history scorer replays.

    Passing a replay sink does not change the objective or sampling. Kept separate
    from optimization_step so existing tests and diagnostics can inspect gradients.
    """
    cx, B = batch.complex, batch.complex.num_graphs
    rloo = model.needs_rloo
    copies = model.training_copies(cfg.copies)
    if copies < (2 if rloo else 1):
        raise ValueError(f"copies = {copies} is too small for estimator {cfg.estimator!r}")
    has_regularizers = bool(cfg.entropy_weight or cfg.ratio_weight)
    request: ProbabilityRequest = model.one_sample if model.needs_one_sample else rloo or has_regularizers
    if rloo and not has_regularizers and all(p.gate == "none" for p in model.pools):
        request = "rloo_entropy" if cfg.log_t1_entropy else "rloo"
    out = model(cx, batch.x, copies=copies, require_probabilities=request,
                capture_replay=score_replays is not None)
    if score_replays is not None:
        score_replays.extend(sample.score_replay for sample in out.samples)
    y = batch.y if copies == 1 else batch.y.repeat(copies, 1)
    loss = per_graph_loss(out.prediction, y, info.loss)
    if model.needs_one_sample:
        surrogate = one_sample_loss(loss, out.samples)
        stats.add("objective", loss.detach().mean(), B)
    elif rloo:
        result = rloo_loss(loss, out.samples, copies, cfg.entropy_weight, cfg.ratio_weight, cfg.ratio_target)
        surrogate = result.surrogate
        stats.add("objective", result.objective, B)
        if result.entropy is not None:
            stats.add("entropy", result.entropy, B)
    else:
        J = regularised(loss, out.samples, cfg)
        surrogate = J.mean()
        stats.add("objective", J.detach().mean(), B)
    stats.add("loss", loss.detach().mean(), B)
    stats.add("copies", copies, B)
    stats.add_retention(cx.num_cells, out.sizes, copies)
    return surrogate


_NG_STATUSES = ("accepted", "zero_gradient", "empty_replay", "zero_step_size", "nonfinite_gradient",
                "nonfinite_scores", "replay_mismatch", "cg_breakdown", "nonfinite_direction", "cap_rejected")


def _log_ng(stats: Stats, stage: int, result: NaturalGradientResult) -> None:
    """Per-step averages and epoch maxima, per pooling stage. Never emit NaN/Inf JSON."""
    prefix = f"ng_b{stage}"
    values = {
        "gradient_norm": result.gradient_norm,
        "cg_iterations": result.cg_iterations,
        "relative_residual": result.relative_residual,
        "step_scale": result.step_scale,
        "linearized_score_change": result.linearized_score_change,
        "actual_score_change": result.actual_score_change,
        "backtracks": result.backtracks,
        "fisher_fallbacks": result.fisher_fallbacks,
        "guarded": float(result.accepted and result.step_scale < 1.0),
    }
    for key, value in values.items():
        if math.isfinite(value):
            stats.add(f"{prefix}_{key}", value)
    stats.add_max(f"{prefix}_actual_score_change_max", result.actual_score_change)
    for status in _NG_STATUSES:
        stats.add(f"{prefix}_{status}", float(result.status == status))


@torch.no_grad()
def _natural_updates(model: EmpoolNet, replays: Sequence[ScoreReplay | None],
                     options: NaturalGradientOptions, stats: Stats,
                     profiler: StageProfiler | None = None) -> list[tuple[Tensor, Tensor]]:
    """Solve every scorer from the same pre-update history; do not mutate any parameter."""
    if len(replays) != len(model.pools):
        raise RuntimeError("expected one replay slot per pooling layer")
    updates = []
    for stage, (pool, replay) in enumerate(zip(model.pools, replays), start=1):
        params = {name: p for name, p in pool.scorer.named_parameters() if p.requires_grad}
        if not params:
            continue
        if replay is None or replay.scorer is not pool.scorer or params.keys() != replay.parameters().keys():
            raise RuntimeError(f"missing or mismatched score replay for pool {stage}")
        # These grads come from the existing batch-mean rb/mc loss. Do not
        # divide them by B again, apply Adam, or clip them in parameter space.
        grads = {name: p.grad for name, p in params.items()}
        if profiler is None:
            result = solve_natural_gradient(replay, grads, options)
        else:
            scope = profiler.scoped(f"ng.b{stage}")
            with scope.region("total"):
                result = solve_natural_gradient(replay, grads, options, profiler=scope)
        _log_ng(stats, stage, result)
        if result.accepted:
            updates.extend((p, result.delta[name]) for name, p in params.items())
    return updates


@torch.no_grad()
def _log_scorer_gradients(model: EmpoolNet, stats: Stats) -> None:
    """Raw readout-weight gradients, before clipping, preconditioning or projection."""
    for stage, pool in enumerate(model.pools, start=1):
        for k, (root, link) in enumerate(zip(pool.scorer.root, pool.scorer.link), start=1):
            last = link[-1] if isinstance(link, torch.nn.Sequential) else link
            for role, head in (("root", root), ("link", last)):
                key = f"b{stage}_k{k}_{role}_grad"
                grad = head.weight.grad
                stats.add(key + "_missing", float(grad is None))
                if grad is not None:
                    norm = grad.norm()
                    stats.add(key + "_l2", norm)
                    stats.add(key + "_zero", (norm == 0).float())


def optimization_step(model: EmpoolNet, batch: Batch, cfg: Config, info: DatasetInfo, stats: Stats,
                      optimizer: torch.optim.Optimizer, *, check: TrainabilityCheck | None = None,
                      validate_gradients: bool = False, profiler: StageProfiler | None = None) -> Tensor:
    """One complete training update, shared by fit and GPU/dataset smoke checks.

    Natural scorers are outside Adam. Clear ALL model gradients in that mode,
    draw once, backpropagate the unchanged surrogate, solve all replays before
    either update path mutates parameters, then apply the Adam step and direct
    increments. The scorer step size follows Adam's current/base LR ratio,
    including warmup/plateau/cosine and resumed scheduler state.
    """
    with timed(profiler, "train.total"):
        natural = cfg.scorer_optimizer == "natural"
        if natural:
            direct = {id(p) for p in direct_step_parameters(cfg, model)}
            adam_params = [p for group in optimizer.param_groups for p in group["params"]]
            adam = {id(p) for p in adam_params}
            trainable = {id(p) for p in model.parameters() if p.requires_grad}
            if not direct or adam & direct or adam != trainable - direct or len(adam) != len(adam_params):
                raise ValueError("natural scorer parameters must be excluded from Adam, with all other trainable parameters included")
            if not model.needs_one_sample:
                raise ValueError("natural scorer optimisation requires the single-trajectory rb/mc model")
            replays: list[ScoreReplay | None] | None = []
        else:
            replays = None

        with timed(profiler, "train.forward"):
            surrogate = train_step(model, batch, cfg, info, stats, score_replays=replays)
        if validate_gradients and not bool(torch.isfinite(surrogate)):
            raise ValueError("nonfinite training loss")
        if natural:
            model.zero_grad(set_to_none=True)  # Adam.zero_grad would miss every direct scorer
        else:
            optimizer.zero_grad(set_to_none=True)
        with timed(profiler, "train.backward"):
            surrogate.backward()
        if cfg.log_scorer_gradients:
            _log_scorer_gradients(model, stats)
        if check is not None:
            check.before_step()
        if validate_gradients:
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            norm = torch.nn.utils.get_total_norm(grads, error_if_nonfinite=True)
            if not bool(norm > 0):
                raise ValueError("all training gradients are zero or missing")
            stats.add("gradient_norm", norm)

        updates = []
        if natural:
            options = cfg.natural_gradient_options()
            options = dataclasses.replace(options, step_size=options.step_size * optimizer.param_groups[0]["lr"] / cfg.lr)
            stats.add("ng_step_size", options.step_size)
            with timed(profiler, "train.ng"):
                updates = _natural_updates(model, replays, options, stats, profiler)
            if cfg.clip:
                torch.nn.utils.clip_grad_norm_(adam_params, cfg.clip)
        elif cfg.clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)

        with timed(profiler, "train.adam"):
            optimizer.step()
            if not natural and cfg.score_mode in ABSOLUTE_MODES:
                for pool in model.pools:
                    pool.scorer.project_readouts_()
        if natural:
            with timed(profiler, "train.direct_add"), torch.no_grad():
                for p, delta in updates:
                    p.add_(delta)
        if check is not None:
            check.after_step()
        return surrogate.detach()


@torch.no_grad()
def evaluate(model: EmpoolNet, batches, cfg: Config, info: DatasetInfo, device: torch.device) -> dict[str, float]:
    """Metrics of one split: MAP matchings, or the average of eval_copies samples per complex."""
    model.eval()
    sample = cfg.eval_mode == "sample"
    copies = cfg.eval_copies if sample and model.pools else 1
    seed = cfg.seed if cfg.eval_seed is None else cfg.eval_seed
    generator = torch.Generator(device=device).manual_seed(seed) if sample and model.pools else None
    stats = Stats()
    all_scores, all_y, loss_sum, n = [], [], 0.0, 0
    for batch in batches:
        batch = batch.to(device, non_blocking=True)
        B = batch.complex.num_graphs
        out = model(batch.complex, batch.x, copies=copies, mode=cfg.eval_mode, generator=generator)
        stats.add_retention(batch.complex.num_cells, out.sizes, copies)
        s = scores(out.prediction, info.task).view(copies, B, -1).mean(0)
        if not sample:
            loss_sum += float(per_graph_loss(out.prediction, batch.y, info.loss).sum())
            n += B
        all_scores.append(s.float().cpu())
        all_y.append(batch.y.float().cpu())
    result = metrics(torch.cat(all_scores).numpy(), torch.cat(all_y).numpy(), info)
    result.update(stats.mean(), copies=copies)
    if n:
        result["loss"] = loss_sum / n
    return result


# ------------------------------------------------------------------------- the loop


def fit(cfg: Config, data: Optional[Data] = None, log=print) -> dict[str, Any]:
    """Train and evaluate one run; resumes from out/name/last.pt if present. Returns the summary."""
    run_dir = os.path.join(cfg.out, cfg.run_name())
    os.makedirs(run_dir, exist_ok=True)
    with FileLock(os.path.join(run_dir, ".run.lock"), timeout=0):
        return _fit(cfg, data, log, run_dir)


def _check_experiment(cfg: Config, saved: Mapping[str, Any]) -> None:
    # These two fields were introduced after the original checkpoint format.
    legacy = {"pooling": True, "score_mode": "coupled"}
    expected = _experiment(dataclasses.asdict(cfg))
    actual = _experiment({**legacy, **saved})
    changed = sorted(k for k in expected.keys() | actual.keys()
                     if k not in expected or k not in actual or expected[k] != actual[k])
    if changed:
        raise ValueError(f"incompatible run configuration: {', '.join(changed)}")


def _fit(cfg: Config, data: Optional[Data], log, run_dir: str) -> dict[str, Any]:
    config_file = Path(run_dir, "config.json")
    last = os.path.join(run_dir, "last.pt")
    prior_config = json.loads(config_file.read_text(encoding="utf-8")) if config_file.is_file() else None
    if prior_config is not None:
        _check_experiment(cfg, prior_config)
    saved = None
    if os.path.isfile(last) and (cfg.resume or prior_config is None):
        saved = torch.load(last, map_location="cpu", weights_only=False)
        if "config" in saved:
            prior_config = saved["config"]
            _check_experiment(cfg, prior_config)
        elif prior_config is None:
            raise ValueError("legacy checkpoint needs its config.json to verify compatibility")
        if not cfg.resume:
            saved = None
    device = resolve_device(cfg.device)
    if cfg.tf32 and device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    _seed(cfg.seed)
    started = time.time()

    if data is None:
        data = load_spec(cfg.dataset_spec(), cfg.root)
    info = data.info
    digest = preprocessing_sha256(data)
    if saved is not None:
        missing = check_fingerprints(saved["state"], data, digest)
        if missing:
            log(f"Resuming legacy checkpoint without {missing}. Verify the original inputs.")
    model = build_model(cfg, info).to(device)
    optimizer = build_optimizer(cfg, model)
    scheduler = _scheduler(cfg, optimizer, info)
    pin = device.type == "cuda"
    train = loader(data, "train", cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, pin_memory=pin,
                   seed=cfg.seed)
    splits = [s for s in ("val", "test", "test_sd") if s in data.splits]
    evals = {s: loader(data, s, cfg.eval_batch_size, num_workers=cfg.num_workers, pin_memory=pin) for s in splits}

    state = {"epoch": 0, "best": None, "best_epoch": None, "best_metrics": None, "stopped": False}
    if saved is not None:
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        if scheduler is not None and saved["scheduler"] is not None:
            if cfg.scheduler == "cosine" and prior_config.get("epochs") != cfg.epochs:
                # LambdaLR sets the next update's rate when constructed. Use the new
                # horizon immediately, even if the old schedule ended at zero.
                scheduler = _scheduler(cfg, optimizer, info, last_epoch=saved["scheduler"]["last_epoch"] - 1)
            else:
                scheduler.load_state_dict(saved["scheduler"])
        state = saved["state"]
        _set_rng(saved["rng"])
        del saved
        log(f"resumed {run_dir} at epoch {state['epoch']}")
    else:
        log(f"{run_dir}: {data!r}")
        log(f"model: {count_parameters(model):,} trainable parameters on {device}")
        if cfg.scorer_optimizer == "natural":
            n_direct = sum(p.numel() for p in direct_step_parameters(cfg, model))
            log(f"scorer optimiser: projected NG (CG{cfg.ng_cg_iterations}), {n_direct:,} direct parameters, "
                f"initial step {cfg.ng_step_size:g}, score cap {cfg.ng_score_cap:g}")
    state.update(split_sha256=data.split_sha256, preprocessing_sha256=digest)
    if not cfg.resume or not config_file.is_file() or state["epoch"] == 0:
        tmp = config_file.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(dataclasses.asdict(cfg), indent=2), encoding="utf-8")
        tmp.replace(config_file)
    if state["stopped"] or state["epoch"] >= cfg.epochs:  # finished; raise epochs to train further
        return _finish(run_dir, state, model, cfg)

    check = (TrainabilityCheck(model, optimizer, cfg.check_steps,
                               direct_step_parameters=direct_step_parameters(cfg, model))
             if state["epoch"] == 0 else None)
    if state["epoch"] == 0:
        first = next(iter(evals["val"])).to(device)
        check_deterministic(model, first.complex, first.x)
    sign = 1.0 if info.higher_is_better else -1.0
    while state["epoch"] < cfg.epochs:
        epoch = state["epoch"]
        _reseed(train, cfg.seed * 100_003 + epoch)
        model.train()
        stats, tick = Stats(), time.time()
        for batch in train:
            batch = batch.to(device, non_blocking=True)
            optimization_step(model, batch, cfg, info, stats, optimizer, check=check)
        row: dict[str, Any] = {"epoch": epoch + 1, "lr": optimizer.param_groups[0]["lr"],
                               **{f"train_{k}": v for k, v in stats.mean().items()}, "train_time": time.time() - tick}
        if (epoch + 1) % cfg.eval_every == 0 or epoch + 1 == cfg.epochs:
            tick = time.time()
            for split, batches in evals.items():
                row.update({f"{split}_{k}": v for k, v in evaluate(model, batches, cfg, info, device).items()})
            row["eval_time"] = time.time() - tick
            val = row["val_metric"]
            if state["best"] is None or sign * val > sign * state["best"]:
                state.update(best=val, best_epoch=epoch + 1,
                             best_metrics={k: v for k, v in row.items() if k.startswith(("val_", "test"))})
                torch.save({"model": model.state_dict(), "epoch": epoch + 1, "config": dataclasses.asdict(cfg),
                            "split_sha256": data.split_sha256, "preprocessing_sha256": digest},
                           os.path.join(run_dir, "best.pt"))
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val)
        if scheduler is not None and not isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step()
        state["epoch"] = epoch + 1
        with open(os.path.join(run_dir, "metrics.jsonl"), "a" if epoch else "w", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        log(_line(row, info))
        state["stopped"] = cfg.scheduler == "plateau" and optimizer.param_groups[0]["lr"] < cfg.min_lr
        _save(last, model, optimizer, scheduler, state, cfg)
        if state["stopped"]:
            log(f"learning rate below {cfg.min_lr}: stopping")
            break
        if cfg.time_limit and (time.time() - started) / 3600 > cfg.time_limit and state["epoch"] < cfg.epochs:
            log(f"time limit reached after epoch {state['epoch']}: run the same command to resume")
            return {"done": False, "run_dir": run_dir, "epoch": state["epoch"]}
    return _finish(run_dir, state, model, cfg)


def resolve_device(name: str) -> torch.device:
    """The requested device; asking for CUDA without CUDA support is an error, not a silent CPU run."""
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        build = "a CPU-only build" if torch.version.cuda is None else f"built for CUDA {torch.version.cuda}"
        raise RuntimeError(f"device={name!r} but torch {torch.__version__} is {build} or sees no GPU. "
                           "Check nvidia-smi and the uv CUDA setup in README.md, or use device=cpu.")
    return device


def _scheduler(cfg: Config, optimizer, info: DatasetInfo, *, last_epoch: int = -1):
    if cfg.scheduler == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max" if info.higher_is_better else "min",
                                                          factor=cfg.factor, patience=cfg.patience)
    if cfg.scheduler == "cosine":
        def factor(epoch: int) -> float:
            if epoch < cfg.warmup_epochs:
                return (epoch + 1) / (cfg.warmup_epochs + 1)
            progress = (epoch - cfg.warmup_epochs) / max(1, cfg.epochs - cfg.warmup_epochs)
            return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
        return torch.optim.lr_scheduler.LambdaLR(optimizer, factor, last_epoch=last_epoch)
    if cfg.scheduler == "none":
        return None
    raise ValueError(f"unknown scheduler {cfg.scheduler!r}")


def _line(row: Mapping[str, Any], info: DatasetInfo) -> str:
    keep = ["epoch", "lr", "train_ng_step_size", "train_loss", "val_metric", "test_metric", "test_sd_metric", "train_time", "eval_time"]
    kept = " ".join(f"kept{i}={row[f'train_kept{i}_0']:.2f}" for i in range(1, 9) if f"train_kept{i}_0" in row)
    parts = [f"{k.replace('_metric', f'_{info.metric}')}={row[k]:.4g}" for k in keep if k in row]
    return " ".join(parts + ([kept] if kept else []))


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _rng() -> dict:
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def _set_rng(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def _reseed(dl: torch.utils.data.DataLoader, seed: int) -> None:
    """Each epoch's shuffle depends only on (seed, epoch), so resumed runs see the same batches."""
    generator = getattr(getattr(dl.sampler, "sampler", None), "generator", None)
    if generator is not None:
        generator.manual_seed(seed)


def _save(path: str, model, optimizer, scheduler, state: dict, cfg: Config) -> None:
    tmp = path + ".tmp"
    torch.save({"config": dataclasses.asdict(cfg), "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": None if scheduler is None else scheduler.state_dict(), "state": state, "rng": _rng()}, tmp)
    os.replace(tmp, path)  # atomic: a job killed while saving keeps the previous checkpoint


def _finish(run_dir: str, state: dict, model, cfg: Config) -> dict:
    summary = {"done": True, "run_dir": run_dir, "epochs": state["epoch"], "stopped_early": state["stopped"],
               "split_sha256": state.get("split_sha256"), "preprocessing_sha256": state.get("preprocessing_sha256"),
               "best_epoch": state["best_epoch"], "best_val": state["best"], **(state["best_metrics"] or {}),
               "parameters": count_parameters(model), "total_parameters": count_parameters(model, trainable=False),
               "message_passing_layers": len(model.encoder.layers) + sum(len(b.layers) for b in model.blocks),
               "readout_stages": len(model.blocks) + 1 if model.jk == "cat" else 1,
               "config": dataclasses.asdict(cfg)}
    with open(os.path.join(run_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary
