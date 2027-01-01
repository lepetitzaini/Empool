"""The network around the pooling layers (notes, Sections 2.3-2.6):

    embedding -> encoder -> [Empool layer -> message passing] x pools -> readout -> head

Built so that no parameter can be re-created or re-initialised during training:
- every module is created in __init__ and registered (ModuleList, ModuleDict, attributes);
  nothing is built in forward and there are no Lazy modules;
- parameter shapes depend only on the settings (dim, channels, vocabularies), never on the size
  of a complex. Pooled complexes change size from batch to batch and epoch to epoch while the
  parameters stay the same tensors;
- the top dimension is fixed per dataset (converters pad empty dimensions) and the readout sums
  over cells, so it works for every size;
- build the model, move it to the device, then create the optimizer once.
TrainabilityCheck and check_deterministic verify all of this during the first steps.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal, NamedTuple, Optional, Union

import torch
from torch import Tensor, nn

from .Backbone import Backbone, CellEmbedding, readout
from .FlowMP import FlowBackbone, FlowState, MessagePassing, check_message_passing
from .FeaturePooling import FeaturePooling, PoolingMode, check_feature_pooling
from .MatchingSampler import MatchingSample, MatchingSampler, ProbabilityRequest
from .MuLefschetzComplex import MuLefschetzComplex
from .OneSample import OneSampleMode
from .PairingGraph import PairingRule
from .Reduction import reduce
from .Scorer import ScoreMode, Scorer, check_span
from .ScoreReplay import ScoreReplay

Features = Union[Sequence[Tensor], Mapping[int, Tensor]]
Inputs = Union[Sequence[Optional[Tensor]], Mapping[int, Optional[Tensor]]]
Mode = Literal["sample", "map"]


class EmpoolLayer(nn.Module):
    """One pooling layer: score every level, draw a Morse matching, reduce along it, pool the features.

    Train mode draws exact samples, with probabilities when the scores are learned (rloo_loss needs
    log P) or the gates need routing probabilities. Eval mode takes the MAP matching. Pass mode
    to override either.

    Args:
        dim, channels: top dimension and feature width.
        gate: "none" (T1: REINFORCE with rloo_loss), "magic" (T2) or "value" (T3); notes, Section 2.6.
        gap, min_margin, span, merge, rule: Scorer and MatchingSampler settings (the same gap for both).
        scorer_layers, pool_layers: Linear layers per MLP of the scorer and of phi_k.
        feature_pooling, relevance_dim: aggregation mode and query/key width.
        sampler_dtype: precision of the sampler's linear algebra.
        learn_scores: False freezes the scorer at its initialisation, the forest distribution with
            equal root scores and merge rate `merge` (ablation: Morse pooling without learned scores).
        sampler_options: other MatchingSampler arguments (check_every, fallback, ...).
    """

    def __init__(
        self,
        dim: int,
        channels: int,
        gate: Literal["none", "magic", "value"] = "none",
        gap: Optional[float] = 4.0,
        span: Optional[float] = 30.0,
        merge: float = 0.0,
        rule: PairingRule = "mu",
        scorer_layers: int = 2,
        pool_layers: int = 2,
        sampler_dtype: torch.dtype = torch.float64,
        learn_scores: bool = True,
        score_mode: ScoreMode = "coupled",
        feature_pooling: PoolingMode = "legacy",
        relevance_dim: int = 16,
        min_margin: Optional[float] = None,
        **sampler_options,
    ) -> None:
        super().__init__()
        check_span(score_mode, span)
        self.scorer = Scorer(dim, channels, layers=scorer_layers, gap=gap, merge=merge,
                             score_mode=score_mode, min_margin=min_margin)
        self.pool = FeaturePooling(dim, channels, layers=pool_layers, gate=gate,
                                   feature_pooling=feature_pooling, relevance_dim=relevance_dim)
        self.sampler = MatchingSampler(gap=gap, span=span, rule=rule, dtype=sampler_dtype,
                                       preserve_margin=min_margin is not None, **sampler_options)
        self.learn_scores = bool(learn_scores)
        if not self.learn_scores:
            self.scorer.requires_grad_(False)

    @property
    def gate(self) -> str:
        return self.pool.gate

    def extra_repr(self) -> str:
        return f"learn_scores={self.learn_scores}, sampler={self.sampler!r}"

    def forward(
        self,
        cx: MuLefschetzComplex,
        h: Features,
        mode: Optional[Mode] = None,
        probabilities: Optional[ProbabilityRequest] = None,
        generator: Optional[torch.Generator] = None,
        *,
        copies: int = 1,
        capture_replay: bool = False,
    ) -> tuple[MuLefschetzComplex, dict[int, Tensor], MatchingSample]:
        if mode is None:
            mode = "sample" if self.training else "map"
        if probabilities is None:
            probabilities = (self.training and self.learn_scores) or self.gate != "none"
        if copies < 1:
            raise ValueError("copies must be at least 1")
        if capture_replay and copies != 1:
            raise ValueError("score replay requires a single trajectory")
        capture_replay = capture_replay and self.learn_scores
        if probabilities in ("rb", "mc") and (self.gate != "none" or mode != "sample" or copies != 1):
            raise ValueError("rb and mc require one ungated sampled trajectory")
        if probabilities in ("rloo", "rloo_entropy") and (self.gate != "none" or mode != "sample"):
            raise ValueError("the RLOO score-only path requires ungated sampled forests")
        top = None
        if copies > 1:
            top = self.sampler.repeat_top(cx, self.scorer.bind(h), copies)
            cx = cx.repeat(copies)
            h = [h[k].repeat(copies, 1) for k in range(cx.dim + 1)]
        sample = self.sampler(cx, self.scorer.bind(h), mode, probabilities, generator, _top=top,
                              capture_replay=capture_replay)
        if capture_replay:
            states = [lv.conditional_scores for lv in sample.levels.values() if lv.conditional_scores is not None]
            sample.score_replay = ScoreReplay(self.scorer, self.sampler, h, states, cx.num_graphs)
        reduction = reduce(sample.matching)
        return reduction.complex, self.pool(reduction, h, sample.log_routing), sample


class Output(NamedTuple):
    """prediction: (copies * num_graphs, out_channels), copy-major (copy s of graph b is row s * B + b).
    samples: the MatchingSample of each pooling layer (log_prob is None without probabilities).
    sizes: num_cells of the whole batch after each stage, including identity stages."""

    prediction: Tensor
    samples: list[MatchingSample]
    sizes: list[list[int]]


class EmpoolNet(nn.Module):
    """Embedding -> encoder -> [Empool layer -> message passing] x pools -> readout -> head.

    The encoder runs once per batch. With copies = S > 1 its output is repeated S times
    (cx.repeat), and each copy draws its own matchings: S independent samples per complex for
    rloo_loss, at the cost of one encoder pass.

    Readout (sum or mean over the cells of each dimension) after the encoder and after every
    block, concatenated (jk="cat"), or after the last block only (jk="last"). The head is an MLP
    with ReLU and dropout; no BatchNorm anywhere after the first pooling layer, since batch
    statistics would make a graph's loss depend on the other graphs' draws and bias rloo_loss.

    Args:
        dim: top dimension d.
        in_channels: input spec per dimension for CellEmbedding (0, a width, or vocabulary sizes).
        out_channels: prediction width.
        channels: feature width everywhere.
        encoder_layers: CellularLayers before the first pooling layer.
        pools: number of stages after the encoder (0: encoder only).
        pooling: reduce before each stage. False keeps the input complex and every backbone block.
        block_layers: CellularLayers after each pooling layer.
        jk: "cat" or "last" (see above).
        readout: "sum" or "mean".
        head_layers: Linear layers of the head.
        dropout: in the backbone's MLPs and the head.
        max_multiplicity: clamp of (mu, |kappa|) in the incidence embeddings.
        message_passing: "cellular" (default), "flow" or "flow_unit" after each pool.
            Both flow modes assume original regular CW inputs and mu-matchings.
        one_sample: "rb" or "mc" uses one main trajectory and auxiliary forests in
            training. Use one_sample_loss on the per-graph losses and output samples.
        gate, gap, min_margin, span, merge, rule, scorer_layers, pool_layers, sampler_dtype, learn_scores,
        feature_pooling, relevance_dim, sampler_options: EmpoolLayer settings, the same for every pooling layer.
    """

    def __init__(
        self,
        dim: int,
        in_channels: Sequence[int | Sequence[int]],
        out_channels: int,
        channels: int = 64,
        encoder_layers: int = 2,
        pools: int = 2,
        block_layers: int = 1,
        jk: Literal["cat", "last"] = "cat",
        readout: Literal["sum", "mean"] = "sum",
        head_layers: int = 2,
        dropout: float = 0.0,
        max_multiplicity: int = 4,
        gate: Literal["none", "magic", "value"] = "none",
        gap: Optional[float] = 4.0,
        span: Optional[float] = 30.0,
        merge: float = 0.0,
        rule: PairingRule = "mu",
        scorer_layers: int = 2,
        pool_layers: int = 2,
        sampler_dtype: torch.dtype = torch.float64,
        learn_scores: bool = True,
        pooling: bool = True,
        score_mode: ScoreMode = "coupled",
        one_sample: Optional[OneSampleMode] = None,
        message_passing: MessagePassing = "cellular",
        feature_pooling: PoolingMode = "legacy",
        relevance_dim: int = 16,
        min_margin: Optional[float] = None,
        **sampler_options,
    ) -> None:
        super().__init__()
        if one_sample is not None:
            if one_sample not in ("rb", "mc") or gate != "none":
                raise ValueError("one_sample requires 'rb' or 'mc' and gate='none'")
            sampler_options["fallback"] = None
        self.one_sample = one_sample
        check_message_passing(message_passing, rule, pools, block_layers)
        self.message_passing = message_passing
        check_feature_pooling(feature_pooling, relevance_dim)
        if jk not in ("cat", "last"):
            raise ValueError(f"unknown jk {jk!r}")
        if readout not in ("sum", "mean"):
            raise ValueError(f"unknown readout {readout!r}")
        if head_layers < 1:
            raise ValueError("the head needs at least one layer")
        self.dim, self.channels, self.jk, self.readout = int(dim), int(channels), jk, readout
        self.embed = CellEmbedding(dim, in_channels, channels)
        self.encoder = Backbone(dim, channels, encoder_layers, max_multiplicity, dropout)
        self.pools = nn.ModuleList([
            EmpoolLayer(dim, channels, gate, gap, span, merge, rule, scorer_layers, pool_layers,
                        sampler_dtype, learn_scores, score_mode, feature_pooling=feature_pooling,
                        relevance_dim=relevance_dim, min_margin=min_margin, **sampler_options)
            for _ in range(pools if pooling else 0)
        ])
        self.blocks = nn.ModuleList([
            Backbone(dim, channels, block_layers, max_multiplicity, dropout)
            if message_passing == "cellular" else
            FlowBackbone(dim, channels, block_layers, dropout, unit=message_passing == "flow_unit")
            for _ in range(pools)
        ])
        stages = pools + 1 if jk == "cat" else 1
        width = stages * (dim + 1) * channels
        widths = [width] + [channels] * (head_layers - 1) + [out_channels]
        head: list[nn.Module] = []
        for i in range(head_layers):
            head.append(nn.Linear(widths[i], widths[i + 1]))
            if i < head_layers - 1:
                head += [nn.ReLU(), nn.Dropout(dropout)]
        self.head = nn.Sequential(*head)

    @property
    def needs_one_sample(self) -> bool:
        return self.one_sample is not None and any(p.learn_scores for p in self.pools)

    @property
    def needs_rloo(self) -> bool:
        """Learned T1 and T3 forests require a score-function term in training."""
        return self.one_sample is None and any(p.learn_scores and p.gate in ("none", "value") for p in self.pools)

    def training_copies(self, requested: int) -> int:
        """T2, frozen ungated forests and models without pooling use one training draw.

        Value gates can also average several draws when their scorer is frozen.
        """
        if self.needs_rloo or any(pool.gate == "value" for pool in self.pools):
            return requested
        return 1

    def forward(
        self,
        cx: MuLefschetzComplex,
        x: Inputs,
        copies: int = 1,
        mode: Optional[Mode] = None,
        generator: Optional[torch.Generator] = None,
        *,
        require_probabilities: ProbabilityRequest = False,
        capture_replay: bool = False,
    ) -> Output:
        """Return copy-major predictions and per-layer samples for the k-cell inputs x[k].

        True requests full forest statistics even for a frozen scorer. "rloo" requests only
        the ungated score-function terms; "rloo_entropy" also measures detached entropy.
        "rb" and "mc" request a single trajectory with auxiliary score differences.
        By default each layer computes the statistics its estimator or gates need.
        capture_replay attaches detached conditional scorer states to learned pools,
        for a single trajectory. It does not change predictions or the loss.
        """
        if copies < 1:
            raise ValueError("copies must be at least 1")
        if capture_replay and copies != 1:
            raise ValueError("score replay requires a single trajectory")
        if cx.dim != self.dim:
            raise ValueError(f"complex of dimension {cx.dim}, model built for {self.dim}")
        h = self.encoder(cx, self.embed(cx, x))
        reads = [readout(cx, h, self.readout)] if self.jk == "cat" else []
        if copies > 1:
            reads = [r.repeat(copies, 1) for r in reads]
            if not self.pools:
                cx = cx.repeat(copies)
                h = [t.repeat(copies, 1) for t in h]
        samples, sizes = [], []
        probabilities = require_probabilities or None
        if probabilities is None and self.training and self.needs_one_sample:
            probabilities = self.one_sample
        flow = None
        if self.message_passing != "cellular" and not self.pools:
            graph = FlowState(cx).graph()
        for i, block in enumerate(self.blocks):
            if self.pools:
                cx, h, sample = self.pools[i](cx, h, mode, probabilities=probabilities, generator=generator,
                                              copies=copies if i == 0 else 1, capture_replay=capture_replay)
                samples.append(sample)
                if self.message_passing != "cellular":
                    # The first sample contains the repeated original batch.
                    if flow is None:
                        flow = FlowState(sample.matching.complex)
                    flow.advance(sample.matching, cx)
                    graph = flow.graph()
            h = block(cx if self.message_passing == "cellular" else graph, h)
            sizes.append(list(cx.num_cells))
            if self.jk == "cat":
                reads.append(readout(cx, h, self.readout))
        if self.jk == "last":
            reads = [readout(cx, h, self.readout)]
        return Output(self.head(torch.cat(reads, dim=1)), samples, sizes)


def count_parameters(model: nn.Module, trainable: bool = True) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable)


class TrainabilityCheck:
    """Catches parameters that are re-created, re-initialised, left out of the optimizer or never trained.

    Use during the first steps of training (it stops checking after `steps` steps):

        check = TrainabilityCheck(model, optimizer)
        ...
        loss.backward()
        check.before_step()
        optimizer.step()
        check.after_step()

    before_step raises at once if
      1. the model's parameters are not the same tensors, with the same storage, as at creation
         (a module was rebuilt and re-registered);
      2. a trainable parameter is missing from both optimizer and direct updates, or is in both;
      3. a gradient is not finite;
      4. a parameter changed since the previous optimizer.step() (forward or backward wrote it).
    after_step raises, at the end of the window, if a trainable parameter never received a
    gradient (its module was replaced by one built in forward, or is never used). A single step
    may legitimately leave a few parameters without a gradient, e.g. phi_k when no k-cell is
    critical in the batch, so this one is checked over the whole window.
    """

    def __init__(self, model: nn.Module, optimizer: torch.optim.Optimizer, steps: int = 20, *,
                 direct_step_parameters: Sequence[Tensor] = ()) -> None:
        self.model, self.optimizer, self.steps = model, optimizer, int(steps)
        self.ids = {n: (id(p), p.data_ptr()) for n, p in model.named_parameters()}
        self.trainable = {n for n, p in model.named_parameters() if p.requires_grad}
        self.direct_ids = {id(p) for p in direct_step_parameters}
        if not self.direct_ids <= {id(p) for p in model.parameters() if p.requires_grad}:
            raise ValueError("direct update parameters must be trainable model parameters")
        self.seen: set[str] = set()
        self.count = 0
        self.snapshot = self._copy()

    @property
    def active(self) -> bool:
        return self.count < self.steps

    def _copy(self) -> dict[str, Tensor]:
        return {n: p.detach().clone() for n, p in self.model.named_parameters()}

    def before_step(self) -> None:
        if not self.active:
            return
        problems = []
        params = dict(self.model.named_parameters())
        now = {n: (id(p), p.data_ptr()) for n, p in params.items()}
        if now != self.ids:
            changed = sorted(set(now) ^ set(self.ids) | {n for n in set(now) & set(self.ids) if now[n] != self.ids[n]})
            problems.append(f"parameters were re-created or re-registered: {changed[:5]}")
        in_optimizer = {id(p) for group in self.optimizer.param_groups for p in group["params"]}
        overlap = sorted(n for n, p in params.items() if id(p) in in_optimizer & self.direct_ids)
        if overlap:
            problems.append(f"parameters in both the optimizer and direct updates: {overlap[:5]}")
        managed = in_optimizer | self.direct_ids
        missing = sorted(n for n in self.trainable if n in params and id(params[n]) not in managed)
        if missing:
            problems.append(f"trainable parameters missing from the optimizer/direct updates: {missing[:5]}")
        for n, p in params.items():
            if p.grad is not None:
                self.seen.add(n)
                if not torch.isfinite(p.grad).all():
                    problems.append(f"non-finite gradient in {n}")
            if n in self.snapshot and not torch.equal(p.detach(), self.snapshot[n]):
                problems.append(f"{n} changed outside optimizer.step()")
        if problems:
            raise RuntimeError(f"trainability check failed at step {self.count}:\n  " + "\n  ".join(problems))

    def after_step(self) -> None:
        if not self.active:
            return
        self.count += 1
        if self.active:
            self.snapshot = self._copy()
            return
        self.snapshot = {}
        never = sorted(self.trainable - self.seen)
        if never:
            raise RuntimeError(f"trainable parameters without a gradient in {self.steps} steps: {never[:8]}")


@torch.no_grad()
def check_deterministic(model: EmpoolNet, cx: MuLefschetzComplex, x: Inputs,
                        rtol: float = 1e-3, atol: float = 1e-4) -> None:
    """Two eval passes (MAP matchings, no dropout) on the same batch must agree.

    Fails if a layer is built, or its weights drawn, inside forward: fresh weights change the
    output by amounts of the order of the output. On GPU, index_add_ sums with atomics in a
    varying order, so the passes differ by float32 rounding (around 1e-6); hence the tolerance,
    relative to the output scale. Restores the train/eval mode.
    """
    was_training = model.training
    model.eval()
    try:
        first = model(cx, x).prediction
        second = model(cx, x).prediction
    finally:
        model.train(was_training)
    scale = max(1.0, first.abs().max().item())
    if not torch.allclose(first, second, rtol=rtol, atol=atol * scale):
        diff = (first - second).abs().max().item()
        raise RuntimeError(f"two eval passes on the same batch differ (max abs difference {diff:.3g}, "
                           f"output scale {scale:.3g}): is a module created or re-initialised in forward()?")
