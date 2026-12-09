"""Leave-one-out REINFORCE objective for the pooling layers (notes, Section 2.6)."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal, NamedTuple, Union

import torch
from torch import Tensor

from .MatchingSampler import MatchingSample

Samples = Union[MatchingSample, Sequence[MatchingSample]]


class RLOOLoss(NamedTuple):
    """surrogate: backpropagate this. Its value is not the objective.
    objective: mean over graphs and copies of loss + regularisers: the value to log.
    loss, entropy, ratio: their means, for logging (entropy and ratio unweighted).
    Entropy is None if the sampler did not measure it.
    advantage: (copies, num_graphs), the leave-one-out advantages.
    All but surrogate are detached."""

    surrogate: Tensor
    objective: Tensor
    loss: Tensor
    entropy: Tensor | None
    ratio: Tensor
    advantage: Tensor


def rloo_loss(
    loss: Tensor,
    samples: Samples,
    copies: int,
    entropy_weight: float = 0.0,
    ratio_weight: float = 0.0,
    ratio_target: float | Mapping[int, float] = 0.5,
    reduction: Literal["mean", "sum"] = "mean",
) -> RLOOLoss:
    """Unbiased gradients of E[loss + regularisers] through the sampled matchings (notes, Section 2.6).

    Per graph i, with all its pooling layers' samples:

        J_i = loss_i - entropy_weight * H_i + ratio_weight * sum over layers and levels k of
              (E[#roots_k] / n_k - target_k)^2
        A_i = J_i - mean of J over the other copies of the same complex      (leave-one-out baseline)
        surrogate = mean_i (J_i + stopgrad(A_i) * log P_i)

    The J term carries the pathwise gradients: the network, through the features; the scores,
    through the regularisers. The A * log P term carries the gradient through the draws
    [Kool et al. 2019]. H and the ratio terms of a level depend on the draws above it, so they
    are part of the advantage. The top level's terms are the same for every copy and cancel.

    Args:
        loss: (copies * num_graphs,) per-graph task loss, copy-major, as produced by
            cx.repeat(copies) (the copies of graph b are b, b + B, ...). Use reduction="none"
            in the criterion.
        samples: the MatchingSample of each pooling layer. Full statistics support regularisers.
            Ungated, unregularised T1 may use the reduced RLOO terms with the same copy grouping.
        copies: draws per complex, S >= 2. Use 4 by default, 8 with memory to spare.
        entropy_weight, ratio_weight: lambda_H and lambda_r.
        ratio_target: r*, one value for every level or a mapping level -> value.
        reduction: "mean" or "sum" over graphs and copies.

    Unbiased only if each graph's loss depends on its own draw alone. So use no BatchNorm (or
    any batch statistic) after the first pooling layer, LayerNorm is fine, and do not normalise
    the advantages by batch statistics.
    """
    samples = [samples] if isinstance(samples, MatchingSample) else list(samples)
    if copies < 2:
        raise ValueError("the leave-one-out baseline needs at least 2 copies")
    if loss.dim() != 1 or loss.shape[0] % copies:
        raise ValueError(f"loss must be (copies * num_graphs,), got {tuple(loss.shape)} for {copies} copies")
    if not samples:
        raise ValueError("no samples")
    terms = []
    for s in samples:
        term = s.log_prob
        if getattr(s, "rloo_score", None) is not None:
            if s.rloo_copies is not None and copies != s.rloo_copies:
                raise ValueError("RLOO copies must match the shared top-level draws")
            if entropy_weight or ratio_weight:
                raise ValueError("regularisers need full probabilities")
            term = s.rloo_score
        if term is None:
            raise ValueError("draw the matchings with probabilities=True")
        if term.shape != loss.shape:
            raise ValueError(f"score term has shape {tuple(term.shape)}, loss {tuple(loss.shape)}")
        terms.append(term)
    if reduction not in ("mean", "sum"):
        raise ValueError(f"unknown reduction {reduction!r}")
    B = loss.shape[0] // copies

    score = torch.stack(terms).sum(0).to(loss.dtype)
    J = loss
    entropy = None
    if entropy_weight:
        if any(s.entropy is None for s in samples):
            raise ValueError("entropy regularisation needs full probabilities")
        entropy = torch.stack([s.entropy for s in samples]).sum(0).to(loss.dtype)
        J = J - entropy_weight * entropy
    elif all(s.entropy is not None for s in samples):
        entropy = torch.stack([s.entropy.detach() for s in samples]).sum(0).to(loss.dtype)
    ratio = loss.new_zeros(())
    if ratio_weight:
        for s in samples:
            for k, lv in s.levels.items():
                n = lv.num_nodes
                if lv.expected_roots is None:
                    raise ValueError("ratio regularisation needs expected root counts")
                target = ratio_target[k] if isinstance(ratio_target, Mapping) else ratio_target
                term = (lv.expected_roots.to(loss.dtype) / n.clamp(min=1) - target) ** 2
                ratio = ratio + torch.where(n > 0, term, 0.0)
        J = J + ratio_weight * ratio

    Jd = J.detach().view(copies, B)
    advantage = Jd - (Jd.sum(0, keepdim=True) - Jd) / (copies - 1)
    per_graph = J + advantage.reshape(-1) * score
    surrogate = per_graph.mean() if reduction == "mean" else per_graph.sum()
    return RLOOLoss(surrogate, J.detach().mean(), loss.detach().mean(),
                    entropy.detach().mean() if entropy is not None else None,
                    ratio.detach().mean(), advantage)
