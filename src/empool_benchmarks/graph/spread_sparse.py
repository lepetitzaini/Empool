"""Exact, memory-bounded CPU scoring for SpreadEdgePool.

Topology is a symmetric Boolean CSR matrix of a simple graph. Each candidate
is scored in isolation. Only the selected rows of its Gram matrix and kernel
are materialized, including similarities for pairs with zero inner product.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


DEFAULT_BLOCK_ROWS = 128


def simple_adjacency(n, src, dst):
    """Build a simple undirected topology, including any isolated vertices."""
    keep = src != dst
    src, dst = src[keep], dst[keep]
    rows = np.concatenate((src, dst))
    cols = np.concatenate((dst, src))
    # Boolean COO -> CSR coalesces duplicate edges, including common
    # neighbours of a merged pair. No integer multiplicities or weights.
    return csr_matrix((np.ones(rows.size, dtype=bool), (rows, cols)), shape=(n, n))


def normalized_laplacian(adj):
    """I - D^(-1/2) A D^(-1/2) for canonical loop-free Boolean CSR input."""
    degree = np.diff(adj.indptr)
    inv = 1.0 / np.sqrt(np.maximum(degree, 1).astype(np.float64))
    lap = adj.astype(np.float64)
    lap.data[:] = -np.repeat(inv, degree) * inv[lap.indices]
    lap.setdiag(1.0)
    lap.sort_indices()
    return lap


def similarity_rows(lap, norm2, rows):
    """Compute exp(-||L_i-L_j||) for selected rows i and every column j."""
    # L is symmetric. Slice BEFORE multiplying: a sparse star has dense L^2.
    values = (lap[rows] @ lap).toarray()
    values *= -2.0
    values += norm2[rows, None]
    values += norm2[None, :]
    np.maximum(values, 0.0, out=values)
    # Self-distance is exactly zero, independent of sparse reduction order.
    values[np.arange(len(rows)), rows] = 0.0
    np.sqrt(values, out=values)
    np.negative(values, out=values)
    return np.exp(values, out=values)


def similarity_sums(lap, block_rows=DEFAULT_BLOCK_ROWS):
    """Return exact kernel row sums with O(block_rows * n) block workspace."""
    if type(block_rows) is not int or block_rows < 1:
        raise ValueError("block_rows must be a positive integer")
    n = lap.shape[0]
    norm2 = np.asarray(lap.multiply(lap).sum(axis=1)).ravel()
    sums = np.empty(n, dtype=np.float64)
    for start in range(0, n, block_rows):
        rows = np.arange(start, min(start + block_rows, n))
        sums[rows] = similarity_rows(lap, norm2, rows).sum(axis=1)
    return sums


def component_spread(adj, block_rows=DEFAULT_BLOCK_ROWS):
    """Unit-scale spread of one connected component (including a singleton)."""
    sums = similarity_sums(normalized_laplacian(adj), block_rows)
    return float(np.reciprocal(sums).sum())


def sparse_scores(adj, block_rows=DEFAULT_BLOCK_ROWS):
    """Return sorted (absolute spread change, u, v) for all undirected edges."""
    count, labels = connected_components(adj, directed=False)
    order = np.argsort(labels, kind="stable")
    boundaries = np.bincount(labels, minlength=count).cumsum()
    result = []
    for ids in np.split(order, boundaries[:-1]):
        if len(ids) < 2:
            continue
        block = adj if count == 1 else adj[ids][:, ids]
        base = component_spread(block, block_rows)
        src, dst = block.nonzero()
        upper = src < dst
        src, dst = src[upper], dst[upper]
        n = len(ids)
        vertices = np.arange(n)
        for u, v in zip(src, dst):
            # Match the dense reference: keep u, delete v, shift IDs above v.
            group = vertices - (vertices > v)
            group[v] = u
            reduced = simple_adjacency(n - 1, group[src], group[dst])
            score = abs(base - component_spread(reduced, block_rows))
            result.append((score, int(ids[u]), int(ids[v])))
    return sorted(result)
