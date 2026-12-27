"""Sparse hard routing and feature aggregation along a Morse reduction."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal, Union, get_args

import torch
from torch import Tensor, nn

from .Reduction import Reduction

PoolingMode = Literal["legacy", "full", "critical", "no_relevance", "no_separation", "sum"]
Gate = Literal["none", "magic", "value"]
Features = Union[Sequence[Tensor], Mapping[int, Tensor]]


def check_feature_pooling(mode: PoolingMode, relevance_dim: int) -> None:
    if mode not in get_args(PoolingMode):
        raise ValueError(f"unknown feature_pooling {mode!r}")
    if type(relevance_dim) is not int or relevance_dim < 1:
        raise ValueError("relevance_dim must be a positive integer")


def sources(d: int) -> dict[int, tuple[int, ...]]:
    """Dimensions whose old cells can be routed to a new k-cell other than itself.

    0 <- every dimension: level-1 trees (0), level-1 links (1), o-tree splits (1..d);
    k <- k - 1, k for k >= 2: the links and nodes of the trees at dual level k;
    1 <- nothing: a 1-cell is never a root, so a critical 1-cell keeps only its own features.
    """
    return {k: tuple(range(d + 1)) if k == 0 and d >= 1 else (k - 1, k) if k >= 2 else () for k in range(d + 1)}


class FeaturePooling(nn.Module):
    """Pool onto each critical cell c of dimension k.

    In full mode, each old j-cell x routed to c contributes the concatenation
    [h_x, g(x,c) h_x] times its routing weight. The sigmoid gate uses the
    scaled dot product of a key for x and a query for c, plus a (j,k) bias.
    The critical cell contributes separately via W_self h_c and the first
    input of phi_k. Bias-free chi maps act after summation by source rank.

    The estimator gates eta ("magic" and "value") are separate from relevance.
    If enabled, they multiply the values and the self feature. Keys and queries
    always use the original features.

    Args:
        dim: top dimension d of the complexes.
        in_channels: feature width of each dimension (one int for all).
        out_channels: output width of each dimension (default: in_channels).
        hidden: hidden width of each phi_k (default: its output width).
        layers: Linear layers per phi_k (>= 1).
        gate: "none", "magic" or "value".
        feature_pooling: "legacy" keeps the previous additive MLP and checkpoints.
            "full" implements both sums. "critical" keeps only the self branches.
            "no_relevance" keeps the additive sum and residual. "no_separation"
            shares sender parameters and sums across ranks before projection.
            "sum" directly sums all routed values, including the critical cell.
        relevance_dim: common key and query width for the two gated modes.
        norm: None, "layer" or "batch" after each hidden Linear of phi_k. In training,
            BatchNorm needs at least two critical cells of each dimension per batch.
        act: activation class for phi_k.
    """

    def __init__(
        self,
        dim: int,
        in_channels: int | Sequence[int],
        out_channels: int | Sequence[int] | None = None,
        hidden: int | Sequence[int] | None = None,
        layers: int = 2,
        gate: Gate = "none",
        norm: Literal["layer", "batch"] | None = None,
        act: type[nn.Module] = nn.ReLU,
        *,
        feature_pooling: PoolingMode = "legacy",
        relevance_dim: int = 16,
    ) -> None:
        super().__init__()
        if gate not in ("none", "magic", "value"):
            raise ValueError(f"unknown gate {gate!r}")
        if layers < 1:
            raise ValueError("phi_k needs at least one layer")
        self.dim = int(dim)
        self.gate = gate
        self.in_channels = _per_dim(in_channels, dim, "in_channels")
        self.out_channels = _per_dim(out_channels, dim, "out_channels") if out_channels is not None else self.in_channels
        hidden = _per_dim(hidden, dim, "hidden") if hidden is not None else self.out_channels
        check_feature_pooling(feature_pooling, relevance_dim)
        self.feature_pooling = feature_pooling
        self.relevance = feature_pooling in ("full", "no_separation")
        self.shared = feature_pooling in ("no_separation", "sum")
        if self.shared and len(set(self.in_channels)) != 1:
            raise ValueError(f"{feature_pooling} requires equal input widths across dimensions")
        if feature_pooling == "sum" and self.in_channels != self.out_channels:
            raise ValueError("sum requires matching input and output widths")

        self.sources = sources(dim)
        self.senders = sorted({j for js in self.sources.values() for j in js})
        if feature_pooling == "sum":
            return  # No projections, residuals or MLPs.
        if feature_pooling == "critical":
            self.sources = {k: () for k in self.sources}
            self.senders = []
        elif self.shared:
            # Index zero denotes the single shared channel for all senders.
            self.sources = {k: (0,) if js else () for k, js in self.sources.items()}

        factor = 2 if self.relevance else 1
        self.chi = nn.ModuleDict({
            _key(j, k): nn.Linear(factor * self.in_channels[j], self.in_channels[k], bias=False)
            for k, js in self.sources.items() for j in js
        })
        self.phi = nn.ModuleList([
            _mlp((1 + len(self.sources[k])) * self.in_channels[k], hidden[k], self.out_channels[k], layers, act, norm)
            for k in range(dim + 1)
        ])
        if feature_pooling != "legacy":
            self.self_proj = nn.ModuleList([
                nn.Linear(a, b, bias=False) for a, b in zip(self.in_channels, self.out_channels)
            ])
        if self.relevance:
            self.scale = relevance_dim ** -0.5
            self.key = nn.ModuleDict({
                str(j): nn.Linear(self.in_channels[j], relevance_dim, bias=False)
                for j in self.senders if not self.shared or j == 0
            })
            self.query = nn.ModuleDict({
                str(k): nn.Linear(self.in_channels[k], relevance_dim, bias=False)
                for k, js in self.sources.items() if js
            })
            self.beta = nn.ParameterDict({
                _key(j, k): nn.Parameter(torch.zeros(()))
                for k, js in self.sources.items() for j in js
            })

    def extra_repr(self) -> str:
        return (f"dim={self.dim}, feature_pooling={self.feature_pooling!r}, gate={self.gate!r}, "
                f"in_channels={self.in_channels}, "
                f"out_channels={self.out_channels}, sources={self.sources}")

    def forward(self, reduction: Reduction, features: Features,
                log_routing: Mapping[int, Tensor] | None = None) -> dict[int, Tensor]:
        """features[j]: (old n_j, in_channels[j]). Returns {k: (new n_k, out_channels[k])}, rows in new-id order."""
        d, old, new = self.dim, reduction.matching.complex, reduction.complex
        if old.dim != d:
            raise ValueError(f"complex of dimension {old.dim}, module built for {d}")
        for j in range(d + 1):
            if tuple(features[j].shape) != (old.num_cells[j], self.in_channels[j]):
                raise ValueError(f"features[{j}] has shape {tuple(features[j].shape)}, "
                                 f"expected {(old.num_cells[j], self.in_channels[j])}")
        if self.gate == "none":
            eta = None
        elif log_routing is None:
            raise ValueError(f"gate {self.gate!r} needs log_routing")
        else:
            eta = {j: self._gate(log_routing[j]).to(features[j].dtype) for j in range(d + 1)}

        # Gather in compact cell order. Only the values receive estimator gates.
        values = [features[j] if eta is None else features[j] * eta[j][:, None] for j in range(d + 1)]
        ids = [_old_ids(reduction.new_id[k], n) for k, n in enumerate(new.num_cells)]
        own = [v.index_select(0, i) for v, i in zip(values, ids)]
        query = None
        if self.relevance and self.senders:
            raw = own if eta is None else [features[k].index_select(0, i) for k, i in enumerate(ids)]
            query = self._queries(raw)
        pooled = self._aggregate(reduction, features, values, query)

        out = {}
        for k, n in enumerate(new.num_cells):
            rows = slice(reduction.offset[k], reduction.offset[k + 1])
            if self.feature_pooling == "sum":
                out[k] = own[k] + pooled[0][rows] if pooled else own[k]
                continue
            if n == 0:
                out[k] = features[k].new_zeros(0, self.out_channels[k])
                continue
            parts = [own[k]] + [self.chi[_key(j, k)](pooled[j][rows]) for j in self.sources[k]]
            out[k] = self.phi[k](torch.cat(parts, dim=1))
            if self.feature_pooling != "legacy":
                out[k] = out[k] + self.self_proj[k](own[k])
        return out

    def _queries(self, raw: list[Tensor]) -> Tensor:
        """One query per receiver, padded to match the reduction's global IDs."""
        rows = [self.query["0"](raw[0])]
        for k in range(1, self.dim + 1):
            # Critical edges have no incoming routes. Their rows only preserve offsets.
            rows.append(self.query[str(k)](raw[k]) if self.sources[k]
                        else rows[0].new_zeros(raw[k].shape[0], rows[0].shape[1]))
        rows.append(rows[0].new_zeros(1, rows[0].shape[1]))  # dump
        return torch.cat(rows)

    def _aggregate(self, reduction: Reduction, features: Features, values: list[Tensor],
                   query: Tensor | None) -> dict[int, Tensor]:
        """Scatter into one buffer per source group without compacting the direct routes."""
        pooled = {}
        counts = reduction.complex.num_cells
        for j in self.senders:
            group = 0 if self.shared else j
            sent = values[j]
            dst = reduction.target[j]
            src, split_dst, weight = reduction.split[j]
            if query is not None:
                key = self.key[str(group)](features[j])
                bias = torch.cat([
                    self.beta[_key(group, k)].expand(n) if group in self.sources[k] else key.new_zeros(n)
                    for k, n in enumerate(counts)
                ] + [key.new_zeros(1)])
                sent = self._with_relevance(sent, key, query, bias, dst)
            if group not in pooled:
                pooled[group] = sent.new_zeros(reduction.dump + 1, sent.shape[1])
            buf = pooled[group]
            buf.index_add_(0, dst, sent)
            if src.numel():
                # Split cells have a distinct gate for each actual recipient.
                part = values[j].index_select(0, src)
                if query is not None:
                    part = self._with_relevance(part, key.index_select(0, src), query, bias, split_dst)
                buf.index_add_(0, split_dst, part * weight.to(part.dtype)[:, None])
        return pooled

    def _with_relevance(self, values: Tensor, key: Tensor, query: Tensor, bias: Tensor, dst: Tensor) -> Tensor:
        dot = (key * query.index_select(0, dst)).sum(dim=1)
        gate = torch.sigmoid(dot * self.scale + bias.index_select(0, dst))
        return torch.cat([values, values * gate.to(values.dtype)[:, None]], dim=1)

    def _gate(self, log_q: Tensor) -> Tensor:
        if self.gate == "magic":
            return torch.exp(log_q - log_q.detach())
        return torch.exp(log_q)


def _old_ids(new_id: Tensor, count: int) -> Tensor:
    """Old index of each new cell, in new-id order, without synchronising (count is known)."""
    old = torch.empty(count + 1, dtype=torch.long, device=new_id.device)
    slot = torch.where(new_id >= 0, new_id, count)
    return old.scatter_(0, slot, torch.arange(new_id.shape[0], device=new_id.device))[:count]


def _key(j: int, k: int) -> str:
    return f"{j}to{k}"


def _per_dim(value, dim: int, name: str) -> list[int]:
    if isinstance(value, int):
        return [value] * (dim + 1)
    value = [int(v) for v in value]
    if len(value) != dim + 1:
        raise ValueError(f"{name} needs {dim + 1} entries, got {len(value)}")
    return value


def _mlp(width_in: int, hidden: int, width_out: int, layers: int, act: type[nn.Module], norm) -> nn.Sequential:
    widths = [width_in] + [hidden] * (layers - 1) + [width_out]
    modules: list[nn.Module] = []
    for i in range(layers):
        modules.append(nn.Linear(widths[i], widths[i + 1]))
        if i < layers - 1:
            if norm == "batch":
                modules.append(nn.BatchNorm1d(widths[i + 1]))
            elif norm == "layer":
                modules.append(nn.LayerNorm(widths[i + 1]))
            elif norm is not None:
                raise ValueError(f"unknown norm {norm!r}")
            modules.append(act())
    return nn.Sequential(*modules)
