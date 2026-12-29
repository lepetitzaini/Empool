"""Frozen conditional scorer replay for the pullback of the forest Fisher.

Capture the main trajectory's pairing graphs and the *conditioned* root/link
coordinates, including compact node ordering, not the directed Wilson options.
The auxiliary forests affect the score-gradient estimator, not this metric.
Only the scorer parameters are inputs to the replay: backbone features and
sampled histories are constants. No reductions, random draws or likelihood
evaluations take place in replay. NG-03 will use torch.func.jvp/vjp on scores().
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from .Fisher import FisherMetric

if TYPE_CHECKING:
    from .MatchingSampler import MatchingSampler, _Blocks
    from .PairingGraph import PairingGraph
    from .Scorer import Scorer


@dataclass(frozen=True)
class ConditionalScoreState:
    """One nonempty conditional law, in exactly the layout used by the sampler.

    root_score and link_score are detached conditioned scores; graph retains
    cell IDs while node_cell, e0 and e1s describe the compact score coordinates.
    No state is recorded for a level without any active nodes.
    """

    graph: PairingGraph
    node_cell: Tensor
    node_graph: Tensor
    e0: Tensor
    e1s: Tensor
    inter: Tensor
    num_graphs: int
    blocks: _Blocks
    root_score: Tensor
    link_score: Tensor

    @property
    def size(self) -> int:
        return self.root_score.numel() + self.link_score.numel()

    def observed_scores(self) -> Tensor:
        return torch.cat((self.root_score, self.link_score))

    def fisher(self, **options) -> FisherMetric:
        """Cache this once per solve, not once per Krylov iteration."""
        return FisherMetric.from_blocks(self.blocks, self.root_score, self.link_score,
                                        self.e0, self.e1s, self.inter, **options)


class ScoreReplay:
    """Fixed-history, scorer-only parameter -> conditioned score map for one pool.

    The score vector concatenates nonempty conditional levels in sampling order
    (top-down); each level has [compact roots, unique eligible links].

    The parameter mapping contains trainable scorer parameters only, in their
    registered order. Captured tensors are detached views, not full copies:
    construct and use the replay within the same training step, before any
    mutation of parameters, buffers, features or pairing graphs. A shallow copy
    of the sampler freezes its scalar conditioning settings. The forward's
    autocast configuration is also retained for identical scorer evaluation.

    Example (no explicit Jacobian):
        params = replay.parameters()
        observed, pullback = torch.func.vjp(replay.scores, params)
        _, jv = torch.func.jvp(replay.scores, (params,), (direction,))
        jt_u, = pullback(score_cotangent)
    The same API works on CPU and CUDA.
    """

    def __init__(self, scorer: Scorer, sampler: MatchingSampler,
                 features: Sequence[Tensor] | Mapping[int, Tensor],
                 levels: Sequence[ConditionalScoreState], num_graphs: int) -> None:
        self.scorer = scorer
        self.sampler = copy(sampler)
        self.features = tuple(features[k].detach() for k in range(scorer.dim + 1))
        self.levels = tuple(levels)
        self.num_graphs = num_graphs
        self.sizes = tuple(level.size for level in self.levels)
        self.size = sum(self.sizes)
        self._params = {name: p.detach() for name, p in scorer.named_parameters() if p.requires_grad}
        self._frozen = {name: p.detach() for name, p in scorer.named_parameters() if not p.requires_grad}
        self._buffers = {name: b.detach() for name, b in scorer.named_buffers()}
        self._device_type = self.features[0].device.type
        self._autocast = torch.is_autocast_enabled(self._device_type)
        self._autocast_dtype = torch.get_autocast_dtype(self._device_type)

    def parameters(self) -> dict[str, Tensor]:
        """Detached parameter primals for torch.func; keys are scorer-local names."""
        return dict(self._params)

    def _empty_scores(self) -> Tensor:
        return self.features[0].new_empty((0,), dtype=self.sampler.dtype)

    def observed_scores(self) -> Tensor:
        """The actual conditioned scores used in the main draw."""
        return (torch.cat([level.observed_scores() for level in self.levels])
                if self.levels else self._empty_scores())

    def scores(self, params: Mapping[str, Tensor]) -> Tensor:
        """Pure score replay suitable for both forward- and reverse-mode AD.

        Conditioning is intentionally inside the differentiable map, including
        the sampler's root shift, root span floor, optional margin preservation,
        and link cap. This gives the Jacobian of the law actually sampled.
        """
        if params.keys() != self._params.keys():
            raise ValueError("expected the replay's trainable scorer parameter keys")
        if not self.levels:
            return self._empty_scores()
        all_params = {**self._frozen, **params}
        parts = []
        with torch.autocast(device_type=self._device_type, enabled=self._autocast,
                            dtype=self._autocast_dtype, cache_enabled=False):
            for level in self.levels:
                a, b = torch.func.functional_call(
                    self.scorer, (all_params, self._buffers),
                    (level.graph.level, level.graph, self.features), strict=True)
                a, b = self.sampler._condition(a[level.node_cell], b, level.node_graph,
                                                level.e0, level.e1s, level.num_graphs)
                parts.append(torch.cat((a, b)))
        return torch.cat(parts)

    def split(self, vector: Tensor) -> tuple[Tensor, ...]:
        """Split a packed score vector into the corresponding Fisher coordinates."""
        if vector.shape != (self.size,) or vector.device != self.features[0].device:
            raise ValueError("expected a flat score vector on the replay device")
        return vector.split(self.sizes) if self.sizes else ()

    def fisher_metrics(self, **options) -> tuple[FisherMetric, ...]:
        """One frozen score-space Fisher per captured conditional level."""
        return tuple(level.fisher(**options) for level in self.levels)
