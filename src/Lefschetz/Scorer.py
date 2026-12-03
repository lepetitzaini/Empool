"""Root and link scores of every level, for MatchingSampler (notes, Section 2.3)."""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Literal, Union

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .PairingGraph import PairingGraph

Features = Union[Sequence[Tensor], Mapping[int, Tensor]]


class Scorer(nn.Module):
    """Scores of the forest distribution at each level k (notes, Section 2.3):

        a_k(x)     = w_k^T h_x
        b_k(sigma) = min(a_k(x), a_k(y)) + rho_k(sigma)
        rho_k      = gap - softplus(gap - r_k)                  (smoothly below gap)
        r_k(sigma) = MLP_k( h_sigma || h_x + h_y || (P_k h_x) * (P_k h_y) )

    Here x and y are the ends of the link sigma in Gamma_k. For a ground link, h_y is a learned
    vector o_k and a_k(y) = a_k(x).

    - The link score sees the link cell itself and is symmetric in its ends. The last block
      contains every bilinear form h_x^T W h_y with W symmetric of rank <= rank.
    - Roles are separated. Given a tree's links, its root r has probability proportional to
      e^{a(r)}, so a decides which cell survives. Merging two single cells has odds
      e^rho (1 + e^{-|a_x - a_y|}), so rho decides how much merges. Adding a constant to every
      a changes nothing.
    - b - a <= rho < gap at both ends of every link, up to rounding (rho reaches gap only when
      r >> gap, where its slope vanishes). So the sampler's cap (use the same gap) changes b by
      at most a rounding error, and no gradient is cut.
    - Initialisation: w_k = 0 and the MLPs' last layers are zero with rho = `merge`. Training
      starts from the forest distribution with all root scores equal, which has maximal
      entropy for its pooling rate. On a long chain it keeps a fraction
      1 / sqrt(1 + 4 e^merge) of the cells as roots: 45% for merge = 0, 23% for 1.5.

    Use:  sample = sampler(cx, scorer.bind(features)). Each level is scored when the sampler
    reaches it, since which links are interior or ground depends on the levels above.

    Args:
        dim: top dimension d of the complexes (levels 1..d).
        channels: feature width of each dimension (one int for all).
        hidden: hidden width of the MLPs (default: the node width of the level).
        rank: width of P_k (default: the node width, enough for any symmetric W).
        layers: Linear layers per MLP (>= 1).
        gap: the cap on rho; None for no cap (then rho = r, and the sampler's own gap must keep
            M well-conditioned).
        merge: initial rho, below gap.
        norm: None or "layer", after each hidden Linear of the MLPs.
        act: activation class.

    With DistributedDataParallel: every parameter of a level gets a gradient whenever that
    level has nodes in the batch (o_k receives zeros when there are no ground links). If a
    batch can lack a whole dimension, use find_unused_parameters=True.
    """

    def __init__(
        self,
        dim: int,
        channels: int | Sequence[int],
        hidden: int | None = None,
        rank: int | None = None,
        layers: int = 2,
        gap: float | None = 4.0,
        merge: float = 0.0,
        norm: Literal["layer"] | None = None,
        act: type[nn.Module] = nn.ReLU,
    ) -> None:
        super().__init__()
        if dim < 1:
            raise ValueError("there are no levels below dimension 1")
        if layers < 1:
            raise ValueError("the MLPs need at least one layer")
        if gap is not None and merge >= gap:
            raise ValueError(f"merge = {merge} must be below gap = {gap}")
        self.dim = int(dim)
        self.gap = gap
        self.merge = float(merge)
        self.channels = _per_dim(channels, dim)
        self.root = nn.ModuleList()
        self.proj = nn.ModuleList()
        self.link = nn.ModuleList()
        self.ground = nn.ParameterDict()
        bias = merge if gap is None else gap - _softplus_inverse(gap - merge)
        for k in range(1, dim + 1):
            cn, cl = self.channels[_node_dim(k)], self.channels[_link_dim(k)]
            width = rank or cn
            root = nn.Linear(cn, 1, bias=False)
            nn.init.zeros_(root.weight)
            mlp = _mlp(cl + cn + width, hidden or cn, layers, act, norm)
            nn.init.zeros_(mlp[-1].weight)
            nn.init.constant_(mlp[-1].bias, bias)
            self.root.append(root)
            self.proj.append(nn.Linear(cn, width, bias=False))
            self.link.append(mlp)
            if k >= 2:  # the primal level has no ground links
                self.ground[str(k)] = nn.Parameter(torch.zeros(cn))

    def extra_repr(self) -> str:
        return f"dim={self.dim}, channels={self.channels}, gap={self.gap}, merge={self.merge}"

    def bind(self, features: Features) -> Callable[[int, PairingGraph], tuple[Tensor, Tensor]]:
        """The callable MatchingSampler expects: (k, graph) -> (a over node cells, b over graph.links)."""
        return lambda k, graph: self(k, graph, features)

    def forward(self, k: int, graph: PairingGraph, features: Features) -> tuple[Tensor, Tensor]:
        """Level k: a over all node cells (n_{node dim},), b over graph.links (L,)."""
        if not 1 <= k <= self.dim or graph.level != k:
            raise ValueError(f"level {k} with a graph of level {graph.level}, scorer built for 1..{self.dim}")
        i, nd, ld = k - 1, graph.node_dim, graph.link_dim
        H, S = features[nd], features[ld]
        for j, h in ((nd, H), (ld, S)):
            if h.dim() != 2 or h.shape[1] != self.channels[j]:
                raise ValueError(f"features[{j}] has shape {tuple(h.shape)}, expected width {self.channels[j]}")
        a = self.root[i](H).squeeze(1)
        PH = self.proj[i](H)
        x, y = graph.ends[:, 0], graph.ends[:, 1]
        ground = y < 0
        y = y.clamp(min=0)
        hx, hy, px, py, ax, ay = H[x], H[y], PH[x], PH[y], a[x], a[y]
        if k >= 2:
            o = self.ground[str(k)]
            g = ground.unsqueeze(1)
            hy = torch.where(g, o, hy)
            py = torch.where(g, self.proj[i](o), py)
            ay = torch.where(ground, ax, ay)
        r = self.link[i](torch.cat([S[graph.links], hx + hy, px * py], dim=1)).squeeze(1)
        rho = r if self.gap is None else self.gap - F.softplus(self.gap - r)
        return a, torch.minimum(ax, ay) + rho


def _node_dim(k: int) -> int:
    return 0 if k == 1 else k


def _link_dim(k: int) -> int:
    return 1 if k == 1 else k - 1


def _softplus_inverse(y: float) -> float:
    return y + math.log(-math.expm1(-y))


def _per_dim(value, dim: int) -> list[int]:
    if isinstance(value, int):
        return [value] * (dim + 1)
    value = [int(v) for v in value]
    if len(value) != dim + 1:
        raise ValueError(f"channels needs {dim + 1} entries, got {len(value)}")
    return value


def _mlp(width_in: int, hidden: int, layers: int, act: type[nn.Module], norm) -> nn.Sequential:
    widths = [width_in] + [hidden] * (layers - 1) + [1]
    modules: list[nn.Module] = []
    for i in range(layers):
        modules.append(nn.Linear(widths[i], widths[i + 1]))
        if i < layers - 1:
            if norm == "layer":
                modules.append(nn.LayerNorm(widths[i + 1]))
            elif norm is not None:
                raise ValueError(f"unknown norm {norm!r}")
            modules.append(act())
    return nn.Sequential(*modules)