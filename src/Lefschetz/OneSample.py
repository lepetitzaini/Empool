"""Conditional one-trajectory REINFORCE with an independent auxiliary draw per level."""
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal

import torch
from torch import Tensor

if TYPE_CHECKING:
    from .MatchingSampler import MatchingSample

OneSampleMode = Literal["rb", "mc"]


def score_difference(logw: Tensor, main: Tensor, auxiliary: Tensor, root: Tensor | None,
                     node_graph: Tensor, num_graphs: int) -> Tensor:
    """Per-graph S(main) - log sum over rootings of the auxiliary edge set.

    logw begins with N conditioned root scores followed by directed link options.
    Each choice uses one option per node. With root=None keep the sampled auxiliary
    roots for the plain MC control. Otherwise root is the compact auxiliary root
    index for each node, with N denoting the fixed outside root.
    """
    n = main.numel()
    other = logw[auxiliary]
    if root is not None:
        a = logw[:n]
        # A compact root ID already labels each component across the whole batch.
        # Give grounded nodes private scratch slots to avoid a hot shared bucket.
        # None of those slots can be an ordinary component root.
        group = torch.where(root == n, torch.arange(n, device=root.device), root)
        peak = a.new_full((n,), -torch.inf).scatter_reduce_(0, group, a.detach(), "amax")
        mass = a.new_zeros(n).index_add_(0, group, (a - peak[group]).exp())
        # Occupied groups contain an exp(0) term. Empty slots must also have
        # a finite log derivative, even when discarded by where.
        log_z = peak + mass.clamp_min(1).log()
        # Only the unique root option in each ungrounded tree receives log_z.
        # All link choices, including links to the outside, keep their scores.
        other = torch.where(auxiliary < n, log_z, other)
    return logw.new_zeros(num_graphs).index_add_(0, node_graph, logw[main] - other)


def one_sample_loss(loss: Tensor, samples: Sequence[MatchingSample],
                    baseline: Tensor | None = None) -> Tensor:
    """Scalar surrogate for the first derivative of the expected graph loss.

    Use one main trajectory per graph. The default detached baseline averages
    the other graphs' losses (zero for a singleton). This assumes independent
    graph draws and no cross-graph mixing downstream. A supplied per-graph
    baseline must be independent of that graph's draws given the block inputs.
    """
    if loss.ndim != 1 or not loss.numel() or not samples:
        raise ValueError("expected nonempty per-graph losses and pooling samples")
    terms = [sample.score_delta for sample in samples]
    if any(term is None or term.shape != loss.shape for term in terms):
        raise ValueError("each sample needs one rb or mc score difference per graph")
    delta = torch.stack(terms).sum(0)
    advantage = loss.detach()
    if baseline is not None:
        if baseline.shape != loss.shape:
            raise ValueError("baseline must have one entry per graph")
        advantage = advantage - baseline.detach()
    elif loss.numel() > 1:
        advantage = advantage - (advantage.sum() - advantage) / (loss.numel() - 1)
    # Keep the reported value equal to the task loss and differentiate both
    # its direct path and the score correction, with the advantage held fixed.
    return (loss + advantage * (delta - delta.detach())).mean()
