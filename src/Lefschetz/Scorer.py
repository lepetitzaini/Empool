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


ScoreMode = Literal["coupled", "independent", "absolute_linear", "absolute_sigmoid"]
ABSOLUTE_MODES = ("absolute_linear", "absolute_sigmoid")
ROOT_RADIUS = 2.0
LINK_RADIUS = 1.0
PENALTY = 2.0
MIX = PENALTY / 2 + 2 * math.log(2)  # interaction at c_u = c_v = 1/2 is log(2)


def check_margin(min_margin: float | None, gap: float | None, merge: float, score_mode: str) -> None:
    if score_mode not in ("coupled", "independent", *ABSOLUTE_MODES):
        raise ValueError(f"unknown score_mode {score_mode!r}")
    if score_mode in ABSOLUTE_MODES:
        if merge != 0:
            raise ValueError("absolute scores require merge=0")
        if gap is not None and not gap >= MIX + LINK_RADIUS:
            raise ValueError(f"absolute scores require gap >= {MIX + LINK_RADIUS} or None")
    if min_margin is None:
        return
    if score_mode != "coupled":
        raise ValueError("min_margin requires score_mode='coupled'")
    if not all(type(v) in (int, float) and math.isfinite(v) for v in (min_margin, merge, gap)):
        raise ValueError("min_margin, merge and gap must be finite numbers for two-sided scoring")
    if not min_margin < merge < gap:
        raise ValueError("require min_margin < merge < gap for two-sided scoring")


def check_span(score_mode: str, span: float | None) -> None:
    if score_mode in ABSOLUTE_MODES and span is not None and not span >= 2 * ROOT_RADIUS:
        raise ValueError(f"absolute scores require span >= {2 * ROOT_RADIUS} or None")


class _SmoothUnit(nn.Module):
    """Map each feature vector into the open unit ball, including at zero."""

    def forward(self, x: Tensor) -> Tensor:
        v = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        return (v * torch.rsqrt(1 + v.square().sum(dim=-1, keepdim=True))).to(x.dtype)


def _absolute_links(a: Tensor, x: Tensor, y: Tensor, ground: Tensor, f: Tensor, mode: ScoreMode) -> Tensor:
    # Work with s = c - 1/2 so both calibrations start exactly at zero.
    if mode == "absolute_linear":
        s = a / (2 * ROOT_RADIUS)
    else:
        s = torch.tanh(a / 2) / (2 * math.tanh(ROOT_RADIUS / 2))
    ax, ay, u, v = a[x], a[y], s[x], s[y]
    # softmin(a_x, a_y) - PENALTY*c_x*c_y + MIX*(c_x + c_y - 2*c_x*c_y).
    base = math.log(2) - torch.logaddexp(-ax, -ay)
    interior = base - (PENALTY / 2) * (u + v) - (PENALTY + 2 * MIX) * (u * v)
    # The fixed outside root has no criticality score of its own.
    return torch.where(ground, ax - 2 * u, interior) + f


def _bounded_margin(r: Tensor, lower: float, upper: float) -> Tensor:
    """lower + softplus(r - lower) - softplus(r - upper), stable in both tails."""
    # Reflect the upper half about the midpoint to avoid subtracting two
    # large, nearly equal values and losing the upper limit or its gradient.
    left = r <= (lower + upper) * 0.5
    z = torch.where(left, r - lower, upper - r)
    offset = F.softplus(z) - F.softplus(z - (upper - lower))
    return torch.where(left, lower + offset, upper - offset)


def _bounded_bias(merge: float, lower: float, upper: float) -> float:
    """Invert the two-softplus margin at merge without exponentiating a positive distance."""
    return merge + math.log(-math.expm1(lower - merge)) - math.log(-math.expm1(merge - upper))


class _SymmetricForm(nn.Module):
    """One coefficient per unordered channel pair of a symmetric matrix."""

    def __init__(self, width: int) -> None:
        super().__init__()
        row, col = torch.tril_indices(width, width)
        indices = torch.empty(width, width, dtype=torch.long)
        ids = torch.arange(row.numel())
        indices[row, col] = ids
        indices[col, row] = ids
        self.register_buffer("indices", indices, persistent=False)
        self.weight = nn.Parameter(torch.zeros(row.numel()))

    def forward(self, nodes: Tensor, left: Tensor, right_features: Tensor) -> Tensor:
        projected = nodes @ self.weight[self.indices]
        return (projected[left] * right_features).sum(dim=1)


class Scorer(nn.Module):
    """At code level k, let j = k - 1 be the index of the forest in the paper.
    The default coupled model uses

        a_j(x)     = w_j^T h_x
        b_j(sigma) = min(a_j(x), a_j(y)) + rho_j(sigma)
        rho_j      = gap - softplus(gap - r_j)                  (default)
                   = l + softplus(r_j - l) - softplus(r_j - gap)  (when l = min_margin is set)
        r_j(sigma) = MLP_j( h_sigma || h_x + h_y || (P_j h_x) * (P_j h_y) )

    Here x and y are the ends of the link sigma in Gamma_j. For a ground link, h_y is a learned
    vector o_j and a_j(y) = a_j(x).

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
        min_margin: optional lower bound on rho relative to the smaller endpoint root.
            Requires coupled scores and min_margin < merge < gap. EmpoolLayer also
            preserves this margin when the sampler floors root scores.
        norm: None or "layer", after each hidden Linear of the MLPs.
        act: activation class.
        score_mode: "independent" uses affine root scores and symmetric bilinear endpoint
            scores. Zero link weights and a root bias of -merge give the same initial
            forest law as coupled scores. The sampler still applies its span and gap.
            "absolute_linear" and "absolute_sigmoid" calibrate bounded root scores
            into criticalities and add a symmetric compatibility to the interaction.
            Call project_readouts_() after an external optimizer step. The training
            loop handles both Adam and safeguarded natural updates automatically.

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
        score_mode: ScoreMode = "coupled",
        *,
        min_margin: float | None = None,
    ) -> None:
        super().__init__()
        if dim < 1:
            raise ValueError("there are no levels below dimension 1")
        if layers < 1:
            raise ValueError("the MLPs need at least one layer")
        check_margin(min_margin, gap, merge, score_mode)
        self.min_margin = min_margin
        if gap is not None and merge >= gap:
            raise ValueError(f"merge = {merge} must be below gap = {gap}")
        self.score_mode = score_mode
        self.absolute = score_mode in ABSOLUTE_MODES
        self.unit = _SmoothUnit() if self.absolute else nn.Identity()
        self.readout_bounds: dict[str, float] = {}
        self.dim = int(dim)
        self.gap = gap
        self.merge = float(merge)
        self.channels = _per_dim(channels, dim)
        self.root = nn.ModuleList()
        self.proj = nn.ModuleList()
        self.link = nn.ModuleList()
        self.ground = nn.ParameterDict()
        if min_margin is not None:
            bias = _bounded_bias(merge, min_margin, gap)
        else:
            bias = merge if gap is None else gap - _softplus_inverse(gap - merge)
        for k in range(1, dim + 1):
            cn, cl = self.channels[_node_dim(k)], self.channels[_link_dim(k)]
            width = rank or cn
            root = nn.Linear(cn, 1, bias=score_mode == "independent")
            nn.init.zeros_(root.weight)
            self.root.append(root)
            if k >= 2:
                self.ground[str(k)] = nn.Parameter(torch.zeros(cn))
            if score_mode == "independent":
                nn.init.constant_(root.bias, -merge)
                self.link.append(_SymmetricForm(cn))
                continue
            mlp = _mlp(cl + cn + width, hidden or cn, layers, act, norm, bounded=self.absolute)
            nn.init.zeros_(mlp[-1].weight)
            if self.absolute:
                self.readout_bounds[f"root.{k - 1}.weight"] = ROOT_RADIUS
                self.readout_bounds[f"link.{k - 1}.{len(mlp) - 1}.weight"] = LINK_RADIUS
            else:
                nn.init.constant_(mlp[-1].bias, bias)
            self.proj.append(nn.Linear(cn, width, bias=False))
            self.link.append(mlp)

    @torch.no_grad()
    def project_readouts_(self) -> None:
        """Euclidean projection after Adam. Never mutate parameters during scoring."""
        for name, radius in self.readout_bounds.items():
            w = self.get_parameter(name)
            if w.requires_grad:
                w.div_((w.norm() / radius).clamp_min(1))

    @torch.no_grad()
    def project_step_(self, params: Mapping[str, Tensor], delta: dict[str, Tensor]) -> None:
        """Constrain an NG trial before replay, retaining small feasible increments exactly."""
        for name, radius in self.readout_bounds.items():
            if name in delta:
                w = params[name] + delta[name]
                scale = (w.norm() / radius).clamp_min(1)
                delta[name] = torch.where(scale > 1, w / scale - params[name], delta[name])

    def extra_repr(self) -> str:
        return (f"dim={self.dim}, channels={self.channels}, gap={self.gap}, merge={self.merge}, "
                f"score_mode={self.score_mode!r}, min_margin={self.min_margin}")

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
        H = self.unit(H)
        a = self.root[i](H).squeeze(1)
        x, y = graph.ends[:, 0], graph.ends[:, 1]
        ground = y < 0
        y = y.clamp(min=0)
        hy = H[y]
        if k >= 2:
            o = self.unit(self.ground[str(k)])
            hy = torch.where(ground.unsqueeze(1), o, hy)
        if self.score_mode == "independent":
            return a, self.link[i](H, x, hy)
        PH = self.unit(self.proj[i](H))
        px, py = PH[x], PH[y]
        if k >= 2:
            py = torch.where(ground.unsqueeze(1), self.unit(self.proj[i](o)), py)
        z = torch.cat([self.unit(S[graph.links]), H[x] + hy, px * py], dim=1)
        r = self.link[i](z).squeeze(1)
        if self.absolute:
            return a, _absolute_links(a, x, y, ground, r, self.score_mode)
        ax, ay = a[x], a[y]
        if k >= 2:
            ay = torch.where(ground, ax, ay)
        if self.min_margin is not None:
            rho = _bounded_margin(r, self.min_margin, self.gap)
        else:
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


def _mlp(width_in: int, hidden: int, layers: int, act: type[nn.Module], norm, *,
         bounded: bool = False) -> nn.Sequential:
    widths = [width_in] + [hidden] * (layers - 1) + [1]
    modules: list[nn.Module] = []
    for i in range(layers):
        if bounded and i == layers - 1:
            modules.extend([_SmoothUnit(), nn.Linear(widths[i], 1, bias=False)])
            break
        modules.append(nn.Linear(widths[i], widths[i + 1]))
        if i < layers - 1:
            if norm == "layer":
                modules.append(nn.LayerNorm(widths[i + 1]))
            elif norm is not None:
                raise ValueError(f"unknown norm {norm!r}")
            modules.append(act())
    return nn.Sequential(*modules)
