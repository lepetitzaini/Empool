"""Exact SpreadEdgePool scores from changes to normalized Laplacian rows.

Each component is fixed for one matching round. Candidate contractions
are independent and never modify the shared row sums.
"""
from __future__ import annotations

import numpy as np

from .spread_sparse import (
    DEFAULT_BLOCK_ROWS, component_spread, components, normalized_laplacian,
    quotient, row_norms_squared, similarity_rows, similarity_sums, upper_edges,
)


def _neighbors(adj, vertex):
    return adj.indices[adj.indptr[vertex]:adj.indptr[vertex + 1]]


def affected_rows(adj, u, v):
    """Superset of changed surviving rows, expressed in the original indices."""
    # Contract v into u. Only the endpoints and their common neighbors
    # can change degree. All neighbors of these vertices may change
    # normalization, even those two hops away from both endpoints.
    left, right = _neighbors(adj, u), _neighbors(adj, v)
    common = np.intersect1d(left, right, assume_unique=True)
    touched = np.zeros(adj.shape[0], dtype=bool)
    touched[left] = touched[right] = True  # also includes u and v
    for w in common:
        touched[_neighbors(adj, w)] = True
    touched[v] = False
    return np.flatnonzero(touched)


class _Round:
    """Read-only geometry shared by the candidate edges of one component."""

    def __init__(self, adj, block_rows):
        self.adj = adj
        self.vertices = np.arange(adj.shape[0])
        self.src, self.dst = upper_edges(adj)
        self.block_rows = block_rows
        self.lap = normalized_laplacian(adj)
        self.norm2 = row_norms_squared(self.lap)
        self.sums = similarity_sums(self.lap, block_rows, norm2=self.norm2)
        self.base = float(np.reciprocal(self.sums).sum())

    def contracted_spread(self, u, v):
        """Compute Sp(G/e) for u < v, keeping all unaffected pair contributions."""
        reduced = quotient(self.vertices, self.src, self.dst, u, v)
        changed = affected_rows(self.adj, u, v)
        n = reduced.shape[0]
        # Computing old and new affected rows plus the deleted row would
        # cost at least a complete kernel pass. Hubs often hit this case.
        if 2 * len(changed) + 1 >= n:
            return component_spread(reduced, self.block_rows)

        keep = self.vertices[self.vertices != v]
        lap = normalized_laplacian(reduced)
        norm2 = row_norms_squared(lap)
        # Symmetry gives the deleted column from one row. Off the changed
        # set only this column and the changed columns need replacing.
        deleted = similarity_rows(self.lap, self.norm2, np.array([v]))[0]
        sums = (self.sums - deleted)[keep]
        direct = np.empty(len(changed), dtype=np.float64)
        new_ids = changed - (changed > v)
        for start in range(0, len(changed), self.block_rows):
            chunk = slice(start, start + self.block_rows)
            new = similarity_rows(lap, norm2, new_ids[chunk])
            direct[chunk] = new.sum(axis=1)
            old = similarity_rows(self.lap, self.norm2, changed[chunk])
            new -= old[:, keep]
            sums += new.sum(axis=0)
        # The affected rows themselves changed everywhere. Overwrite
        # them once, after all column updates, to avoid double counting.
        sums[new_ids] = direct
        return float(np.reciprocal(sums).sum())


def incremental_scores(adj, block_rows=DEFAULT_BLOCK_ROWS):
    """Return full sorted scores. All choices and tie-breaking remain in _contract."""
    result = []
    for ids, block in components(adj):
        state = _Round(block, block_rows)
        degree = np.diff(block.indptr)
        leaf_scores = {}
        for u, v in zip(state.src, state.dst):
            # Deleting any one leaf at a given parent yields isomorphic
            # quotients. Retain every edge in the returned candidate list.
            parent = v if degree[u] == 1 else u if degree[v] == 1 else None
            if parent is not None and parent in leaf_scores:
                score = leaf_scores[parent]
            else:
                score = abs(state.base - state.contracted_spread(u, v))
                if parent is not None:
                    leaf_scores[parent] = score
            result.append((score, int(ids[u]), int(ids[v])))
    return sorted(result)
