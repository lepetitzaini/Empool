"""ASAP for small graphs, with differentiable weighted coarsening."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch_geometric.nn import ASAPooling
from torch_geometric.utils import add_remaining_self_loops, softmax

from .pooling import PoolingOperator, PoolingResult


def _coarsen(edges, weights, attention, batch, sizes, width, perm):
    """Compute S^T A S per graph, with one column per selected centre."""
    # Use local input rows even when the input graphs are interleaved.
    offsets = sizes.cumsum(0) - sizes
    local = batch.argsort(stable=True).argsort() - offsets[batch]
    src, dst = edges
    row = batch[src] * width + local[src]
    adj = weights.new_zeros(sizes.numel() * width * width)
    adj = adj.index_add(0, row * width + local[dst], weights).view(-1, width, width)

    # PyG SelectTopK returns centres grouped by graph. Map each selected
    # input node to its column in that graph, preserving the selection order.
    pooled_batch = batch[perm]
    counts = torch.bincount(pooled_batch, minlength=sizes.numel())
    starts = counts.cumsum(0) - counts
    k = int(counts.max())
    columns = torch.arange(perm.numel(), device=batch.device) - starts[pooled_batch]
    lookup = batch.new_full(batch.shape, -1).index_copy(0, perm, columns)
    col = lookup[dst]
    keep = col >= 0
    assignment = attention.new_zeros(sizes.numel() * width * k)
    assignment = assignment.index_add(0, row[keep] * k + col[keep], attention[keep])
    s = assignment.view(-1, width, k)
    coarse = s.transpose(1, 2) @ (adj @ s)
    # Padded columns are zero. The shared GCN adds its own unit diagonal.
    coarse = coarse.masked_fill(torch.eye(k, dtype=torch.bool, device=batch.device), 0.)
    graph, i, j = coarse.nonzero(as_tuple=True)
    edges = torch.stack((starts[graph] + i, starts[graph] + j))
    return edges, coarse[graph, i, j], pooled_batch


class ASAPPool(PoolingOperator):
    """Use PyG's default ASAP modules with explicit unit input weights.

    Keep PyG's local attention, LEConv fitness and selection. Replace the
    sparse-sparse product with small batched dense products so gradients
    through pooled weights reach both attention and the previous stage.
    """

    def __init__(self, channels: int, ratio: float = 0.5, max_nodes: int = 64):
        super().__init__()
        if not isinstance(max_nodes, int) or max_nodes < 1 or not 0 < ratio < 1:
            raise ValueError("need positive integer max_nodes and 0 < ratio < 1")
        self.max_nodes = max_nodes
        self.pool = ASAPooling(channels, ratio=float(ratio), dropout=0., add_self_loops=False)

    def forward(self, x, edge_index, batch, edge_weight=None, *, state=None, graph_ids=None):
        if not batch.numel():
            raise ValueError("empty batch")
        sizes = torch.bincount(batch)
        width = int(sizes.max())
        if width > self.max_nodes or bool((sizes == 0).any()):
            raise ValueError("each graph must have 1..max_nodes nodes")
        n = x.size(0)
        weights = x.new_ones(edge_index.size(1)) if edge_weight is None else edge_weight.to(x.dtype)
        edges, weights = add_remaining_self_loops(edge_index, weights, fill_value=1., num_nodes=n)
        src, dst = edges
        neighbors = x[src]
        context = x.new_zeros(x.shape).scatter_reduce(
            0, dst[:, None].expand_as(neighbors), neighbors, reduce="amax", include_self=False,
        )
        query = self.pool.lin(context)[dst]
        logits = self.pool.att(torch.cat((query, neighbors), dim=-1)).flatten()
        attention = softmax(F.leaky_relu(logits, self.pool.negative_slope), dst, num_nodes=n)
        features = x.new_zeros(x.shape).index_add(0, dst, neighbors * attention[:, None])
        fitness = self.pool.gnn_score(features, edges).sigmoid().flatten()
        perm = self.pool.select(fitness, batch).node_index
        pooled = features[perm] * fitness[perm, None]
        edges, weights, pooled_batch = _coarsen(edges, weights, attention, batch, sizes, width, perm)
        return PoolingResult(pooled, edges, pooled_batch, weights)
