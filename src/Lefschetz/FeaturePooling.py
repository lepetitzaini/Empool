"""Feature pooling along a Morse reduction (notes, Section 2.5)."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal, Union

import torch
from torch import Tensor, nn

from .Reduction import Reduction

Gate = Literal["none", "magic", "value"]
Features = Union[Sequence[Tensor], Mapping[int, Tensor]]


def sources(d: int) -> dict[int, tuple[int, ...]]:
    """Dimensions whose old cells can be routed to a new k-cell other than itself.

    0 <- every dimension: level-1 trees (0), level-1 links (1), o-tree splits (1..d);
    k <- k - 1, k for k >= 2: the links and nodes of the trees at dual level k;
    1 <- nothing: a 1-cell is never a root, so a critical 1-cell keeps only its own features.
    """
    return {k: tuple(range(d + 1)) if k == 0 and d >= 1 else (k - 1, k) if k >= 2 else () for k in range(d + 1)}


class FeaturePooling(nn.Module):
    """Features of the critical cells after one Morse reduction (notes, Section 2.5).

    For each critical k-cell c:

        h'_c = phi_k( eta_c h_c  ||  chi_{j->k}( sum of w(x -> c) eta_x h_x  over old j-cells x != c ) for j in S_k )

    - w: the routing of the Reduction. Tree members go to their root with weight 1 (`target`);
      o-tree cells are split evenly over the level-1 roots of their vertices (`split`).
      Without value gates, every old cell sends total weight exactly 1.
    - S_k = sources(d)[k]. The other blocks of the concatenation are identically zero, so they
      are left out.
    - chi_{j->k}: bias-free linear maps, so they are applied after the sum (by linearity), to
      the new cells only.
    - phi_k: MLP; the aggregation is a sum (Deep Sets).

    Gates eta, from log q = MatchingSample.log_routing (notes, Sections 2.5 and 2.6):
    - "none":  eta = 1. Train the scores with REINFORCE (T1).
    - "magic": eta = exp(log q - stopgrad(log q)). It is 1 in the forward pass, with gradient
      d log q (T2). Do not combine with REINFORCE.
    - "value": eta = q (T3). Training differentiates these gates and applies RLOO to learned forests.

    Args:
        dim: top dimension d of the complexes.
        in_channels: feature width of each dimension (one int for all).
        out_channels: output width of each dimension (default: in_channels).
        hidden: hidden width of each phi_k (default: its output width).
        layers: Linear layers per phi_k (>= 1).
        gate: "none", "magic" or "value".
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
        self.sources = sources(dim)
        self.senders = sorted({j for js in self.sources.values() for j in js})
        self.chi = nn.ModuleDict({
            _key(j, k): nn.Linear(self.in_channels[j], self.in_channels[k], bias=False)
            for k, js in self.sources.items() for j in js
        })
        self.phi = nn.ModuleList([
            _mlp((1 + len(self.sources[k])) * self.in_channels[k], hidden[k], self.out_channels[k], layers, act, norm)
            for k in range(dim + 1)
        ])

    def extra_repr(self) -> str:
        return (f"dim={self.dim}, gate={self.gate!r}, in_channels={self.in_channels}, "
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

        # sum the routed features of each source dimension over all new cells at once (global ids, one dump row)
        offset, dump = reduction.offset, reduction.dump
        pooled = {}
        for j in self.senders:
            h = features[j]
            sent = h if eta is None else h * eta[j].unsqueeze(1)
            buf = h.new_zeros(dump + 1, h.shape[1]).index_add(0, reduction.target[j], sent)
            src, dst, w = reduction.split[j]
            if src.numel():
                w = w.to(h.dtype) if eta is None else w.to(h.dtype) * eta[j][src]
                buf = buf.index_add(0, dst, h[src] * w.unsqueeze(1))
            pooled[j] = buf

        out = {}
        for k in range(d + 1):
            n = new.num_cells[k]
            if n == 0:
                out[k] = features[k].new_zeros(0, self.out_channels[k])
                continue
            crit = _old_ids(reduction.new_id[k], n)
            own = features[k][crit] if eta is None else features[k][crit] * eta[k][crit].unsqueeze(1)
            parts = [own] + [self.chi[_key(j, k)](pooled[j][offset[k]:offset[k] + n]) for j in self.sources[k]]
            out[k] = self.phi[k](torch.cat(parts, dim=1))
        return out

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
