"""SpreadEdgePool (Limbeck et al., 2025), Algorithm 1 with full edge scores.

Compute the hierarchy once from CPU topology. The model only needs the
per-stage hard assignments, indexed by dataset ID and local vertex number.
"""
from __future__ import annotations

import math
import random

import networkx as nx
import numpy as np
import torch
from scipy.sparse import issparse
from torch_geometric.utils import coalesce

from .pooling import PoolingOperator, PoolingResult
from .spread_incremental import incremental_scores
from .spread_sparse import DEFAULT_BLOCK_ROWS, simple_adjacency, sparse_scores


# Preserve the original vectorized reference for the frozen ZINC protocol.
_DENSE_LIMIT = 64


def _spread(adjacency):
    """Unit-scale spread of connected simple graphs, shape [..., n, n]."""
    # L = U diag(lambda) U^T. Right multiplication by U^T preserves
    # distances between rows of U diag(lambda), avoiding an eigensolve.
    degree = adjacency.sum(axis=-1)
    inv = 1.0 / np.sqrt(degree.clip(min=1))
    lap = np.eye(adjacency.shape[-1]) - adjacency * inv[..., :, None] * inv[..., None, :]
    gram = lap @ lap.swapaxes(-1, -2)
    diag = gram.diagonal(axis1=-2, axis2=-1)
    d2 = diag[..., :, None] + diag[..., None, :] - 2 * gram
    similarity = np.exp(-np.sqrt(d2.clip(min=0)))
    return (1.0 / similarity.sum(axis=-1)).sum(axis=-1)


def _scores(adj):
    """Return (absolute spread change, u, v) for each possible contraction."""
    # Components have infinite cross-distances. Unchanged components
    # cancel in the difference. A singleton has no candidates.
    result = []
    for component in nx.connected_components(nx.from_numpy_array(adj)):
        if len(component) < 2:
            continue
        ids = np.array(sorted(component))
        block = adj[np.ix_(ids, ids)]
        u, v = np.triu(block, 1).nonzero()
        n = len(ids)
        # One candidate per edge. Delete v, union its neighbourhood into
        # u (u < v), then drop the diagonal. All candidates are connected.
        keep = np.arange(n - 1)[None, :]
        keep = keep + (keep >= v[:, None])
        candidates = block[keep[:, :, None], keep[:, None, :]]
        rows = np.arange(len(u))
        merged = (block[u] | block[v])[rows[:, None], keep]
        merged[rows, u] = False
        candidates[rows, u, :] = merged
        candidates[rows, :, u] = merged
        scores = np.abs(_spread(block) - _spread(candidates))
        result.extend(zip(scores.tolist(), ids[u].tolist(), ids[v].tolist()))
    return sorted(result)


def _contract(adj, ratio, rng, *, block_rows=DEFAULT_BLOCK_ROWS, incremental=False):
    """Share matching, rescoring and tie handling across score backends."""
    sparse = issparse(adj)
    score_csr = incremental_scores if incremental else sparse_scores
    labels = np.arange(adj.shape[0])
    target = math.ceil(adj.shape[0] * ratio)
    while adj.shape[0] > target:
        candidates = score_csr(adj, block_rows) if sparse else _scores(adj)
        if not candidates:
            break
        parent = np.arange(adj.shape[0])
        remaining = adj.shape[0] - target
        while remaining and candidates:
            best = candidates[0][0]
            ties = 1
            while ties < len(candidates) and candidates[ties][0] <= best * (1 + 1e-8) + 1e-12:
                ties += 1
            _, u, v = candidates[rng.randrange(ties)]
            parent[v] = u
            remaining -= 1
            candidates = [e for e in candidates if u not in e[1:] and v not in e[1:]]
        _, group = np.unique(parent, return_inverse=True)
        labels = group[labels]
        src, dst = adj.nonzero()
        if sparse:
            upper = src < dst
            adj = simple_adjacency(group.max() + 1, group[src[upper]], group[dst[upper]])
        else:
            adj = np.zeros((group.max() + 1,) * 2, dtype=bool)
            adj[group[src], group[dst]] = True
            np.fill_diagonal(adj, False)
    return labels, adj


def prepare_spread(store, seed, stages, *, ratio, max_nodes, ids=None,
                   backend="auto", block_rows=DEFAULT_BLOCK_ROWS):
    """Precompute assignments. Auto chooses once per original graph, before both stages.

    Auto retains dense scoring through 64 vertices and uses incremental CSR
    above 64. The "sparse" backend remains the full-recomputation reference.
    """
    if backend not in ("auto", "dense", "sparse", "incremental"):
        raise ValueError("backend must be auto, dense, sparse or incremental")
    if type(block_rows) is not int or block_rows < 1:
        raise ValueError("block_rows must be a positive integer")
    if store.dim != 1 or stages < 1 or not 0 < ratio < 1:
        raise ValueError("expected graphs, positive stages and a fractional ratio")
    sizes = store.num_cells[:, 0].numpy()
    width = int(sizes.max())
    if sizes.min() < 1 or width > max_nodes:
        raise ValueError("each graph must have 1..max_nodes nodes")
    tables = np.full((stages, len(store), width), -1, dtype=np.int64)
    ptr = store.inc_ptr[1].numpy()
    incidence = store.mu_index[1].numpy()
    selected = range(len(store)) if ids is None else sorted(set(ids.tolist()))
    for idx in selected:
        rows = graph_assignments(idx, int(sizes[idx]), incidence[:, ptr[idx]:ptr[idx + 1]],
                                 seed, stages, ratio=ratio, backend=backend, block_rows=block_rows)
        for stage, labels in enumerate(rows):
            tables[stage, idx, :len(labels)] = labels
    return [torch.from_numpy(t) for t in tables]


def graph_assignments(idx, n, incidence, seed, stages, *, ratio, backend, block_rows):
    """One independent graph. Incidences are grouped by edge, loops have one entry."""
    edges, nodes = incidence
    pair = edges[1:] == edges[:-1]
    u, v = nodes[:-1][pair], nodes[1:][pair]
    rows = []
    incremental = backend == "incremental" or (backend == "auto" and n > _DENSE_LIMIT)
    if incremental or backend == "sparse":
        adj = simple_adjacency(n, u, v)
    else:
        if n > _DENSE_LIMIT:
            raise ValueError("dense reference supports at most 64 vertices; use sparse or auto")
        adj = np.zeros((n, n), dtype=bool)
        adj[u, v] = adj[v, u] = True
        np.fill_diagonal(adj, False)
    for stage in range(stages):
        # Independent of training RNG, batch order and smoke subset.
        rng = random.Random(f"spread-v1/{seed}/{idx}/{stage}")
        labels, adj = _contract(adj, ratio, rng, block_rows=block_rows, incremental=incremental)
        rows.append(labels)
    return rows


class SpreadEdgePool(PoolingOperator):
    """Mean features over each cluster and coalesce remapped arcs as in PyG."""

    def __init__(self, labels):
        super().__init__()
        # Dataset metadata stays on CPU with Batch.ids. It is bound to the
        # run by digest, outside the trainable model and its checkpoints.
        self.labels = labels

    def forward(self, x, edge_index, batch, edge_weight=None, *, state=None, graph_ids=None):
        if graph_ids is None:
            raise ValueError("SpreadEdgePool requires graph_ids")
        rows = self.labels.index_select(0, graph_ids.cpu())
        counts = rows.amax(1) + 1
        if (counts < 1).any():
            raise ValueError("missing SpreadEdgePool assignment")
        starts = counts.cumsum(0) - counts
        packed = (rows + starts[:, None])[rows >= 0]
        if packed.numel() != x.size(0):
            raise ValueError("assignment size differs from the current graph batch")
        # Within each graph preserve local vertex order, including for
        # interleaved inputs. Repeated dataset IDs get distinct offsets.
        rank = batch.argsort(stable=True).argsort()
        cluster = packed.to(x.device)[rank]
        pooled_batch = torch.arange(len(rows)).repeat_interleave(counts).to(x.device)
        n = pooled_batch.numel()
        total = x.new_zeros(n, x.size(1)).index_add(0, cluster, x)
        pooled = total / packed.bincount(minlength=n).to(x.device, x.dtype)[:, None]
        edges, weight = coalesce(cluster[edge_index], edge_weight, num_nodes=n, reduce="sum")
        return PoolingResult(pooled, edges, pooled_batch, weight)
