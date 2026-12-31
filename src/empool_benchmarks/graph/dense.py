"""Masked DiffPool and MinCutPool for variable-size disjoint graph batches."""
from __future__ import annotations

import math

import torch
from torch_geometric.nn import GCNConv
from torch_geometric.utils import add_self_loops

from .pooling import PoolingOperator, PoolingResult


def _pack(x, edges, batch, weights, sizes, width):
    """Pack unsorted graph IDs, summing parallel directed adjacency entries."""
    offsets = sizes.cumsum(0) - sizes
    rank = batch.argsort(stable=True).argsort()
    local = rank - offsets[batch]
    positions = batch * width + local
    b = sizes.numel()
    features = x.new_zeros(b * width, x.size(1)).index_copy(0, positions, x)
    src, dst = edges
    index = positions[src] * width + local[dst]
    adj = x.new_zeros(b * width * width).index_add(0, index, weights)
    return features.view(b, width, -1), adj.view(b, width, width), positions


def _unpack(features, adj, active, losses):
    # Compact active columns only. An isolated cluster still owns a row.
    graph = active.nonzero(as_tuple=True)[0]
    ids = active.long().flatten().cumsum(0).view_as(active) - 1
    g, src, dst = adj.nonzero(as_tuple=True)
    edges = torch.stack((ids[g, src], ids[g, dst]))
    return PoolingResult(features[active], edges, graph, adj[g, src, dst], aux_losses=losses)


class _AssignmentPool(PoolingOperator):
    """Graph convolution produces logits, with a per-graph active prefix."""

    def __init__(self, channels: int, max_nodes: int, ratio: float = 0.5, *, packed: bool = False):
        super().__init__()
        if not isinstance(max_nodes, int) or max_nodes < 1 or not 0 < ratio < 1:
            raise ValueError("need positive integer max_nodes and 0 < ratio < 1")
        self.max_nodes = max_nodes
        self.ratio = ratio
        self.packed = packed
        self.assign = GCNConv(channels, math.ceil(max_nodes * ratio), add_self_loops=False)
        self.register_buffer("counts", torch.tensor([math.ceil(n * ratio) for n in range(max_nodes + 1)]))

    def _packed_logits(self, features, adj, pos, k):
        """Evaluate the assignment GCN without a [num_edges, max_clusters] tensor."""
        # Rows are sources. PyG uses incoming degrees for both endpoints.
        # Aggregate before the bias-free projection. The extra I is local
        # to this convolution, so genuine loops still enter S^T A S once.
        scale = (1 + adj.sum(dim=1)).rsqrt().unsqueeze(-1)
        scaled = features * scale
        messages = (adj.transpose(1, 2) @ scaled + scaled) * scale
        real = messages.flatten(0, 1).index_select(0, pos)
        return torch.nn.functional.linear(real, self.assign.lin.weight[:k], self.assign.bias[:k])

    def forward(self, x, edge_index, batch, edge_weight=None, *, state=None, graph_ids=None):
        if not batch.numel():
            raise ValueError("empty batch")
        sizes = torch.bincount(batch)
        width = int(sizes.max())
        if width > self.max_nodes or bool((sizes == 0).any()):
            raise ValueError("each graph must have 1..max_nodes nodes")
        k = math.ceil(width * self.ratio)
        active = torch.arange(k, device=x.device)[None, :] < self.counts[sizes, None]
        weights = x.new_ones(edge_index.size(1)) if edge_weight is None else edge_weight.to(x.dtype)
        features, adj, pos = _pack(x, edge_index, batch, weights, sizes, width)
        if self.packed:
            logits = self._packed_logits(features, adj, pos, k)
        else:
            edges, w = add_self_loops(edge_index, weights, num_nodes=x.size(0))
            logits = self.assign(x, edges, w)[:, :k]
        prob = logits.masked_fill(~active[batch], -torch.inf).softmax(-1)
        s = x.new_zeros(len(sizes) * width, k).index_copy(0, pos, prob).view(-1, width, k)
        st = s.transpose(1, 2)
        pooled = st @ features
        coarse = (st @ adj) @ s
        coarse, losses = self._regularize(s, adj, coarse, sizes, active)
        return _unpack(pooled, coarse, active, losses)


class DiffPool(_AssignmentPool):
    """DiffPool with per-graph PyG link normalization and mean node entropy."""

    def _regularize(self, s, adj, coarse, sizes, active):
        residual = adj - s @ s.transpose(1, 2)
        link = torch.linalg.vector_norm(residual, dim=(1, 2)) / sizes.square()
        entropy = -(s * (s + 1e-15).log()).sum((1, 2)) / sizes
        return coarse, {"link": link.mean(), "entropy": entropy.mean()}


class MinCutPool(_AssignmentPool):
    """MinCutPool with a zero cut term for graphs of zero total degree."""

    def _regularize(self, s, adj, coarse, sizes, active):
        numerator = coarse.diagonal(dim1=1, dim2=2).sum(1)
        denominator = (adj.sum(-1) * s.square().sum(-1)).sum(-1)
        cut = -numerator / denominator.masked_fill(denominator == 0, 1)
        gram = s.transpose(1, 2) @ s
        target = torch.diag_embed(active.to(s.dtype)) / active.sum(1)[:, None, None].to(s.dtype).sqrt()
        unit = gram / torch.linalg.vector_norm(gram, dim=(1, 2), keepdim=True)
        ortho = torch.linalg.vector_norm(unit - target, dim=(1, 2))
        eye = torch.eye(s.size(-1), dtype=torch.bool, device=s.device)
        off = coarse.masked_fill(eye, 0.)
        degree = off.sum(-1)
        # Never differentiate sqrt at zero, even in padded columns.
        scale = degree.masked_fill(degree == 0, 1).sqrt() + 1e-15
        normalized = (off / scale.unsqueeze(1)) / scale.unsqueeze(2)
        return normalized, {"cut": cut.mean(), "orthogonality": ortho.mean()}


def make_dense_pools(method: str, channels: int, stages: int, *, max_nodes: int,
                     ratio: float, packed: bool = False):
    operators = {"diffpool": DiffPool, "mincut": MinCutPool}
    if method not in operators or stages < 1:
        raise ValueError("expected diffpool or mincut and at least one stage")
    pools = []
    for _ in range(stages):
        pools.append(operators[method](channels, max_nodes, ratio, packed=packed))
        max_nodes = math.ceil(max_nodes * ratio)
    return pools
