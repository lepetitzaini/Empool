"""Implicit flow messages on the cumulative matching of a regular CW input.

All cell IDs here are rank-major, then in the complex's existing batch order.
The combinatorial schedule is discrete. Values and elementary arrow weights
are differentiable. No dense face, reachability or flow matrix is built.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn
from torch.autograd.function import once_differentiable

from .Backbone import Features
from .MorseMatching import MorseMatching
from .MuLefschetzComplex import MuLefschetzComplex, gather_rows

MessagePassing = Literal["cellular", "flow", "flow_unit"]


def check_message_passing(mode: MessagePassing, rule: str, pools: int, layers: int) -> None:
    if mode not in ("cellular", "flow", "flow_unit"):
        raise ValueError(f"unknown message_passing {mode!r}")
    if mode != "cellular":
        if rule != "mu":
            raise ValueError("FlowMP requires rule='mu' for cumulative gradient recovery")
        if pools < 1 or layers < 1:
            raise ValueError("FlowMP requires at least one block and one message-passing layer")


def _faces(cx: MuLefschetzComplex):
    """Original facets and all strict faces, each relation once before contraction."""
    counts = cx.num_cells
    offsets = [0]
    for n in counts:
        offsets.append(offsets[-1] + n)
    ranks = torch.cat([torch.full((n,), k, dtype=torch.long, device=cx.device)
                       for k, n in enumerate(counts)])
    # Regularity is an input assumption. This necessary check catches loops
    # and non-unit algebraic inputs, but cannot certify CW regularity.
    if cx.dim and not bool(torch.stack([(cx.mu(k) == 1).all() for k in range(1, cx.dim + 1)]).all()):
        raise ValueError("FlowMP requires original regular CW inputs with unit facet multiplicities")
    facets, other = [], []
    for k in range(1, cx.dim + 1):
        row, col = cx.mu_index[k]
        facets.append(torch.stack([row + offsets[k], col + offsets[k - 1]]))
        for j in range(k - 2, -1, -1):
            if not row.numel():
                break
            # A face can be reached along multiple flags. They give one
            # strict arrow here. Distinct arrows survive later contraction.
            entry, vertex, _ = gather_rows(cx.mu_index[j + 1], col)
            stride = max(1, counts[j])
            key = torch.unique(row[entry] * stride + vertex)
            row, col = key // stride, key % stride
            other.append(torch.stack([row + offsets[k], col + offsets[j]]))
    facet = torch.cat(facets, dim=1) if facets else ranks.new_empty((2, 0))
    strict = torch.cat([facet, *other], dim=1) if other else facet
    return ranks, facet, strict


def _recover(facet: Tensor, upper: Tensor, lower: Tensor, pairs: int):
    """Recover original pairs and sink rounds by parallel degree-one peeling.

    Upper cells are paired down, lower cells up. The matching is unique
    on the original facet graph induced by those roles. Its upper sinks
    have one available lower neighbour each. A stuck or conflicting
    assignment is an error, never an invitation to choose an arbitrary edge.
    """
    n = upper.numel()
    ids = torch.arange(n, device=upper.device)
    if pairs == 0:
        return ids, torch.zeros_like(ids)
    u, v = facet
    keep = (upper[u] & lower[v]).nonzero().flatten()
    u, v = u[keep], v[keep]
    partner = ids.new_full((2 * n,), n)
    discard = ids + n
    depth = torch.zeros_like(ids)
    degree, neighbour = torch.empty_like(ids), torch.empty_like(ids)
    previous = 0
    for i in range(1, pairs + 1):
        free = partner[v] == n
        degree.zero_().index_add_(0, u, free.long())
        neighbour.zero_().index_add_(0, u, torch.where(free, v, 0))
        ready = (degree == 1) & (depth == 0)
        # Non-sinks write to private scratch slots. A collision on a real
        # vertex leaves fewer paired lowers than uppers and fails below.
        partner.scatter_(0, torch.where(ready, neighbour, discard), ids)
        depth.masked_fill_(ready, i)
        if i == pairs or i % 4 == 0 or i == 1:
            done, assigned = torch.stack([(depth > 0).sum(), (partner[:n] < n).sum()]).tolist()
            if done != assigned or done == previous:
                break
            if done == pairs:
                return torch.where(lower, partner[:n], ids), depth
            previous = done
    raise ValueError("no unique acyclic cumulative matching on the original facets")


@dataclass(frozen=True)
class FlowGraph:
    """Sparse quotient DAG. Parallel arrows occupy separate entries in src and dst.

    critical maps pooled rows to singleton blocks. Each successive group
    of 'widths' arrows has sources in one topological wave.
    """
    num_blocks: int
    critical: Tensor
    src: Tensor
    dst: Tensor
    arrow_type: Tensor
    widths: tuple[int, ...]
    out_degree: Tensor

    def messages(self, features: Tensor, weights: Tensor | None = None) -> Tensor:
        """Apply E.T (I-A)^(-1) E - I to a matrix of critical features.

        The default unit weight counts every nonempty directed path.
        Explicit weights follow the arrow order of this graph.
        """
        if features.ndim != 2 or features.shape[0] != self.critical.numel():
            raise ValueError("expected one feature row per critical cell")
        if weights is None:
            weights = features.new_ones(self.src.shape)
        if weights.shape != self.src.shape:
            raise ValueError("expected one scalar weight per flow arrow")
        return _FlowSolve.apply(features, weights.to(features.dtype), self)


class FlowState:
    """Forward-local state. Start with the original (possibly repeated) batch.

    Advance only with successive mu-matchings of this batch, in reduction
    order. A matching on reduced cells may pair cells that were never
    incident originally. Only their roles persist, not those new pairs.
    """

    @torch.no_grad()
    def __init__(self, cx: MuLefschetzComplex):
        self.rank, self.facet, self.strict = _faces(cx)
        self.live = torch.arange(self.rank.numel(), device=cx.device)
        self.upper = torch.zeros_like(self.live, dtype=torch.bool)
        self.lower = torch.zeros_like(self.upper)
        self.counts = list(cx.num_cells)

    @torch.no_grad()
    def advance(self, matching: MorseMatching, reduced: MuLefschetzComplex | None = None):
        """Carry survivors in the same order as Reduction.new_id."""
        if list(matching.complex.num_cells) != self.counts or matching.complex.device != self.live.device:
            raise ValueError("matching does not fit the current flow state")
        critical = [matching.critical(j) for j in range(matching.dim + 1)]
        # Vertices can only be lower. Edges are upper at the primal level.
        # Higher cells are upper exactly when they choose a dual parent.
        high = [torch.zeros_like(critical[0])]
        if matching.dim:
            high.append(matching.used_links(1))
        high.extend(matching.parents[k] >= 0 for k in range(2, matching.dim + 1))
        surviving, upper = torch.cat(critical), torch.cat(high)
        self.upper[self.live] = upper
        self.lower[self.live] = ~surviving & ~upper
        self.live = self.live[surviving]
        self.counts = matching.num_critical() if reduced is None else list(reduced.num_cells)

    @torch.no_grad()
    def graph(self) -> FlowGraph:
        """Build one sparse solve schedule, shared by all layers of this block."""
        n = self.rank.numel()
        pairs = (n - self.live.numel()) // 2
        representative, depth = _recover(self.facet, self.upper, self.lower, pairs)
        # A block is indexed by its upper cell or its critical singleton.
        block = (~self.lower).cumsum(0) - 1
        pi = block[representative]
        x, y = self.strict
        keep = (pi[x] != pi[y]).nonzero().flatten()
        x, y = x[keep], y[keep]
        # Every arrow decreases the maximum rank of its block, or stays
        # in one rank and enters a pair peeled strictly earlier. Critical
        # sources precede all pairs of equal rank. No second DAG traversal.
        priority = self.rank * (n + 2) + torch.where(self.upper, depth, n + 1)
        waves, order = priority[representative[x]].sort(descending=True)
        widths = torch.unique_consecutive(waves, return_counts=True)[1].tolist()
        x, y = x[order], y[order]
        kinds = self.rank[x] * (self.rank[x] - 1) // 2 + self.rank[y]
        src = pi[x]
        degree = src.new_zeros(n - pairs).index_add_(0, src, torch.ones_like(src))
        return FlowGraph(n - pairs, pi[self.live], src, pi[y], kinds, tuple(widths), degree)


class _FlowSolve(torch.autograd.Function):
    """Sparse triangular substitution, with a transposed solve in backward.

    Accumulate nonempty paths separately from the injected values to
    avoid subtracting nearly equal floats. No intermediate activations
    per wave are saved. Each arrow is processed once per direction.
    """
    @staticmethod
    def forward(ctx, h, weight, graph):
        rhs = h.new_zeros((graph.num_blocks, h.shape[1]))
        rhs.index_copy_(0, graph.critical, h)
        messages = torch.zeros_like(rhs)
        start = 0
        for width in graph.widths:
            sl = slice(start, start + width)
            src = graph.src[sl]
            value = messages.index_select(0, src) + rhs.index_select(0, src)
            messages.index_add_(0, graph.dst[sl], value * weight[sl, None])
            start += width
        ctx.graph = graph
        # Only d(weight) needs Z. Reuse the right-hand-side buffer.
        z = rhs.add_(messages) if ctx.needs_input_grad[1] else None
        ctx.save_for_backward(z, weight)
        return messages.index_select(0, graph.critical)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        graph = ctx.graph
        z, weight = ctx.saved_tensors
        rhs = grad.new_zeros((graph.num_blocks, grad.shape[1]))
        rhs.index_copy_(0, graph.critical, grad)
        adj = torch.zeros_like(rhs)
        dw = torch.empty_like(weight) if ctx.needs_input_grad[1] else None
        end = graph.src.numel()
        for width in reversed(graph.widths):
            sl = slice(end - width, end)
            dst = graph.dst[sl]
            incoming = adj.index_select(0, dst) + rhs.index_select(0, dst)
            if dw is not None:
                dw[sl] = (incoming * z.index_select(0, graph.src[sl])).sum(1)
            adj.index_add_(0, graph.src[sl], incoming * weight[sl, None])
            end -= width
        return adj.index_select(0, graph.critical), dw, None


class FlowMP(nn.Module):
    """One projected flow sum followed by a rank-specific residual update.

    Each original strict rank pair has a learned sigmoid gate. Dividing
    by the source block's outgoing arrow count bounds its total outgoing
    weight. Unit mode omits both the gate and normalization.
    """

    def __init__(self, dim: int, channels: int, dropout: float = 0.0, *, unit: bool = False):
        super().__init__()
        self.dim = dim
        # A critical vertex has no outgoing arrows.
        self.project = nn.ModuleList([nn.Identity()] + [
            nn.Linear(channels, channels, bias=False) for _ in range(dim)
        ])
        self.update = nn.ModuleList(nn.Sequential(
            nn.Linear(2 * channels, channels), nn.ReLU(), nn.Dropout(dropout), nn.Linear(channels, channels)
        ) for _ in range(dim + 1))
        self.norm = nn.ModuleList(nn.LayerNorm(channels) for _ in range(dim + 1))
        self.logits = None if unit or not dim else nn.Parameter(torch.zeros(dim * (dim + 1) // 2))

    def forward(self, graph: FlowGraph, h: Features) -> list[Tensor]:
        values = [h[k] for k in range(self.dim + 1)]
        projected = torch.cat([proj(x) for proj, x in zip(self.project, values)])
        weights = None
        if self.logits is not None:
            weights = self.logits.sigmoid()[graph.arrow_type] / graph.out_degree[graph.src]
        msg = graph.messages(projected, weights).split([x.shape[0] for x in values])
        return [self.norm[k](x + self.update[k](torch.cat([x, msg[k]], 1)))
                for k, x in enumerate(values)]


class FlowBackbone(nn.Module):
    def __init__(self, dim: int, channels: int, layers: int, dropout: float, *, unit: bool):
        super().__init__()
        self.layers = nn.ModuleList(FlowMP(dim, channels, dropout, unit=unit) for _ in range(layers))

    def forward(self, graph: FlowGraph, h: Features) -> list[Tensor]:
        for layer in self.layers:
            h = layer(graph, h)
        return h
