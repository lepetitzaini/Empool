"""Message passing on Lefschetz complexes (L, mu): the backbone around the pooling layers."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal, Optional, Union

import torch
from torch import Tensor, nn

from .MuLefschetzComplex import MuLefschetzComplex

Features = Union[Sequence[Tensor], Mapping[int, Tensor]]


class CellularLayer(nn.Module):
    """One round of message passing in every dimension of (L, mu).

    For each k-cell s, with faces t (block mu_index[k]) and cofaces r (block mu_index[k + 1]):

        down(s) = sum over faces t   of relu(W_down h_t + E_down[|mu|, |eps|])
        up(s)   = sum over cofaces r of relu(W_up h_r + E_up[|mu|, |eps|])
        h'(s)   = LayerNorm(h_s + MLP_k((1 + eps_k) h_s || down(s) || up(s)))

    - Boundary and coboundary messages are as expressive as the full cellular WL test. They
      cost one pass over each incidence block, with no pairs of cells sharing a face or coface.
    - Sum aggregation and an MLP (GIN-style), so the layers before a pooling layer are injective.
    - Each incidence carries (|mu|, |eps|) = (mu+ + mu-, |mu+ - mu-|): how many times s runs
      over t, and whether those runs agree or cancel. Both are unchanged when a cell is
      re-oriented, so the output does not depend on the arbitrary orientations of the input.
      After pooling they carry the topology (|eps| = 2 on the 2-cell of a reduced RP^2).
      The embeddings clamp both at max_multiplicity.
    - Parameters depend only on dim, channels and max_multiplicity: complexes of every size,
      before and after pooling, go through the same weights. Each parameter is used whenever
      the batch has cells in the dimensions it connects.
    """

    def __init__(self, dim: int, channels: int, max_multiplicity: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        self.dim, self.channels, self.max_multiplicity = int(dim), int(channels), int(max_multiplicity)
        types = (self.max_multiplicity + 1) ** 2
        # down[k - 1]: faces -> k-cells, k = 1..d;  up[k]: cofaces -> k-cells, k = 0..d-1
        self.down = nn.ModuleList([nn.Linear(channels, channels, bias=False) for _ in range(dim)])
        self.down_type = nn.ModuleList([nn.Embedding(types, channels) for _ in range(dim)])
        self.up = nn.ModuleList([nn.Linear(channels, channels, bias=False) for _ in range(dim)])
        self.up_type = nn.ModuleList([nn.Embedding(types, channels) for _ in range(dim)])
        self.eps = nn.Parameter(torch.zeros(dim + 1))
        self.update = nn.ModuleList([
            nn.Sequential(nn.Linear((1 + (k >= 1) + (k < dim)) * channels, channels), nn.ReLU(),
                          nn.Dropout(dropout), nn.Linear(channels, channels))
            for k in range(dim + 1)
        ])
        self.norm = nn.ModuleList([nn.LayerNorm(channels) for _ in range(dim + 1)])

    def extra_repr(self) -> str:
        return f"dim={self.dim}, channels={self.channels}, max_multiplicity={self.max_multiplicity}"

    def forward(self, cx: MuLefschetzComplex, h: Features) -> list[Tensor]:
        """h[k]: (n_k, channels). Returns the new features, same shapes."""
        d = self.dim
        if cx.dim != d:
            raise ValueError(f"complex of dimension {cx.dim}, layer built for {d}")
        h = [h[k] for k in range(d + 1)]
        for k in range(d + 1):
            if tuple(h[k].shape) != (cx.num_cells[k], self.channels):
                raise ValueError(f"h[{k}] has shape {tuple(h[k].shape)}, expected {(cx.num_cells[k], self.channels)}")
        types = {k: incidence_types(cx, k, self.max_multiplicity) for k in range(1, d + 1)}
        out = []
        for k in range(d + 1):
            parts = [(1 + self.eps[k]) * h[k]]
            if k >= 1:
                rows, cols = cx.mu_index[k]
                msg = torch.relu(self.down[k - 1](h[k - 1])[cols] + self.down_type[k - 1](types[k]))
                parts.append(h[k].new_zeros(h[k].shape).index_add(0, rows, msg))
            if k < d:
                rows, cols = cx.mu_index[k + 1]
                msg = torch.relu(self.up[k](h[k + 1])[rows] + self.up_type[k](types[k + 1]))
                parts.append(h[k].new_zeros(h[k].shape).index_add(0, cols, msg))
            out.append(self.norm[k](h[k] + self.update[k](torch.cat(parts, dim=1))))
        return out


class Backbone(nn.Module):
    """`layers` CellularLayers in a row: the message passing before, between or after pooling."""

    def __init__(self, dim: int, channels: int, layers: int = 2, max_multiplicity: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        self.layers = nn.ModuleList([CellularLayer(dim, channels, max_multiplicity, dropout) for _ in range(layers)])

    def forward(self, cx: MuLefschetzComplex, h: Features) -> list[Tensor]:
        h = [h[k] for k in range(len(cx.num_cells))]
        for layer in self.layers:
            h = layer(cx, h)
        return h


class CellEmbedding(nn.Module):
    """Input features to `channels` in every dimension.

    in_channels[k] says what the k-cells carry (input x[k]):
      0                    nothing (x[k] is None): one learned vector shared by all k-cells;
      c > 0                float features (n_k, c): a Linear map;
      [v_1, ..., v_f]      f categorical columns, a long tensor (n_k, f) with values in [0, v_i):
                           the sum of one embedding per column, as OGB's AtomEncoder. Same function
                           as a Linear map of the one-hot codes, without building them.
    """

    def __init__(self, dim: int, in_channels: Sequence[int | Sequence[int]], channels: int) -> None:
        super().__init__()
        if len(in_channels) != dim + 1:
            raise ValueError(f"in_channels needs {dim + 1} entries, got {len(in_channels)}")
        self.dim, self.channels = int(dim), int(channels)
        self.in_channels: list[int | list[int]] = []
        self.proj = nn.ModuleDict()
        self.embed = nn.ModuleDict()
        self.const = nn.ParameterDict()
        for k, spec in enumerate(in_channels):
            if isinstance(spec, int):
                if spec < 0:
                    raise ValueError(f"in_channels[{k}] = {spec} is negative")
                if spec > 0:
                    self.proj[str(k)] = nn.Linear(spec, channels)
                else:
                    self.const[str(k)] = nn.Parameter(0.1 * torch.randn(channels))
                self.in_channels.append(int(spec))
            else:
                vocab = [int(v) for v in spec]
                if not vocab or min(vocab) < 1:
                    raise ValueError(f"in_channels[{k}] = {spec}: vocabulary sizes must be >= 1")
                table = nn.Embedding(sum(vocab), channels)
                nn.init.xavier_uniform_(table.weight)
                self.embed[str(k)] = table
                start = torch.tensor([0] + vocab[:-1]).cumsum(0)
                self.register_buffer(f"start_{k}", start, persistent=False)  # first row of each column
                self.in_channels.append(vocab)

    def extra_repr(self) -> str:
        return f"dim={self.dim}, in_channels={self.in_channels}, channels={self.channels}"

    def forward(self, cx: MuLefschetzComplex, x: Sequence[Optional[Tensor]] | Mapping[int, Optional[Tensor]]) -> list[Tensor]:
        out = []
        for k in range(self.dim + 1):
            key, spec = str(k), self.in_channels[k]
            if key in self.const:
                out.append(self.const[key].expand(cx.num_cells[k], -1))
                continue
            width = spec if isinstance(spec, int) else len(spec)
            if x[k] is None or tuple(x[k].shape) != (cx.num_cells[k], width):
                got = None if x[k] is None else tuple(x[k].shape)
                raise ValueError(f"x[{k}] has shape {got}, expected {(cx.num_cells[k], width)}")
            if key in self.proj:
                out.append(self.proj[key](x[k].to(self.proj[key].weight.dtype)))
            else:
                out.append(self.embed[key](x[k].long() + getattr(self, f"start_{k}")).sum(1))
        return out


def incidence_types(cx: MuLefschetzComplex, k: int, max_multiplicity: int) -> Tensor:
    """Index of (|mu|, |eps|) for every incidence of block k, both clamped at max_multiplicity."""
    m = max_multiplicity
    return cx.mu_abs(k).clamp(max=m) * (m + 1) + cx.eps(k).abs().clamp(max=m)


def readout(cx: MuLefschetzComplex, h: Features, how: Literal["sum", "mean"] = "sum") -> Tensor:
    """(num_graphs, (dim + 1) * channels): each dimension's features summed (injective) or averaged per graph."""
    parts = []
    for k in range(cx.dim + 1):
        s = h[k].new_zeros(cx.num_graphs, h[k].shape[1]).index_add(0, cx.graph[k], h[k])
        if how == "mean":
            s = s / torch.bincount(cx.graph[k], minlength=cx.num_graphs).clamp(min=1).unsqueeze(1).to(s.dtype)
        elif how != "sum":
            raise ValueError(f"unknown readout {how!r}")
        parts.append(s)
    return torch.cat(parts, dim=1)
