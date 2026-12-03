"""From graphs and simplicial complexes to Lefschetz complexes (L, mu) (notes, Section 2.1).

Orientations come from vertex indices, so every conversion is deterministic:
- an edge {u, v} with u < v runs u -> v: mu(e, v) = (1, 0) and mu(e, u) = (0, 1). A self-loop at v
  gets mu(e, v) = (1, 1): a loop is attached to v at both ends, with opposite signs.
- a ring starts at its smallest vertex and turns towards the smaller of its two neighbours. Each of
  its edges gets (1, 0) if the edge runs the same way as this traversal, (0, 1) otherwise.
- a simplex [v_0 < ... < v_k] gives its facet without v_i the value (1, 0) for even i and (0, 1)
  for odd i.
The outputs satisfy (M1)-(M3) and their homology is that of the graph, the 2-complex or the
simplicial complex (checked in the tests against MANTRA's integral homology). Rings and simplices
are regular cells (|mu| = 1 on every face); pooling makes higher multiplicities appear later.

Everything here runs once per dataset, on CPU, before caching (Datasets.py).
"""
from __future__ import annotations

import itertools
from collections.abc import Iterable, Sequence

import numpy as np
import torch
from torch import Tensor

from .MuLefschetzComplex import MuLefschetzComplex, coalesce_mu


# ------------------------------------------------------------------ graphs and rings


def graph_complex(num_nodes: int, edges: Tensor | np.ndarray) -> MuLefschetzComplex:
    """A graph as a 1-dimensional complex. edges: (m, 2) pairs, in any order; edge i is 1-cell i.

    Multi-edges and self-loops are allowed (both are valid cells of a Lefschetz complex).
    """
    e = torch.as_tensor(np.asarray(edges), dtype=torch.long).reshape(-1, 2)
    m = e.shape[0]
    if m and (int(e.min()) < 0 or int(e.max()) >= num_nodes):
        raise ValueError("edge endpoint out of range")
    lo, hi = e.min(1).values, e.max(1).values
    rows = torch.arange(m).repeat_interleave(2)
    cols = torch.stack([lo, hi], 1).reshape(-1)  # tail, then head: sorted within each row
    plus = torch.tensor([0, 1]).repeat(m)
    minus = torch.tensor([1, 0]).repeat(m)
    index = torch.stack([rows, cols])
    if bool((lo == hi).any()):  # a self-loop's two entries merge into (1, 1)
        index, plus, minus = coalesce_mu(index, plus, minus, num_nodes)
    return MuLefschetzComplex([num_nodes, m], {1: index}, {1: plus}, {1: minus})


def canonical_cycle(cycle: Iterable[int]) -> tuple[int, ...]:
    """Rotate a cycle to start at its smallest vertex, then go towards the smaller neighbour."""
    c = [int(v) for v in cycle]
    i = c.index(min(c))
    c = c[i:] + c[:i]
    if len(c) > 2 and c[-1] < c[1]:
        c = [c[0]] + c[:0:-1]
    return tuple(c)


def chordless_cycles(num_nodes: int, edges: Tensor | np.ndarray, max_ring: int | None = 8) -> list[tuple[int, ...]]:
    """Chordless (induced) cycles with 3..max_ring vertices, in canonical form, sorted.

    max_ring=None lists all of them, which can be exponentially many on general graphs.
    """
    import networkx as nx

    g = nx.Graph()
    g.add_nodes_from(range(num_nodes))
    g.add_edges_from(map(tuple, np.asarray(edges).reshape(-1, 2).tolist()))
    found = {canonical_cycle(c) for c in nx.chordless_cycles(g, length_bound=max_ring) if len(c) >= 3}
    return sorted(found)


def ring_complex(num_nodes: int, edges: Tensor | np.ndarray,
                 max_ring: int | None = 8) -> tuple[MuLefschetzComplex, list[tuple[int, ...]]]:
    """A simple graph with its chordless cycles of length <= max_ring as 2-cells (CWN's ring lifting).

    Edge i is 1-cell i. Returns the complex and its rings (2-cell r is rings[r], a vertex
    sequence in traversal order). The top dimension is 2 even without rings.
    """
    e = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    lo, hi = e.min(1), e.max(1)
    if np.any(lo == hi):
        raise ValueError("ring lifting needs a simple graph (found a self-loop)")
    key = lo * num_nodes + hi
    order = np.argsort(key, kind="stable")
    if np.any(key[order][1:] == key[order][:-1]):
        raise ValueError("ring lifting needs a simple graph (found a multi-edge)")
    base = graph_complex(num_nodes, e)
    rings = chordless_cycles(num_nodes, e, max_ring)
    if rings:
        a = np.concatenate([np.asarray(r) for r in rings])
        b = np.concatenate([np.roll(np.asarray(r), -1) for r in rings])  # next vertex along the ring
        rows = np.repeat(np.arange(len(rings)), [len(r) for r in rings])
        want = np.minimum(a, b) * num_nodes + np.maximum(a, b)
        cols = order[np.searchsorted(key[order], want).clip(max=len(e) - 1)]
        if not np.array_equal(key[cols], want):
            raise AssertionError("a ring uses a pair of vertices that is not an edge")
        agrees = (a < b).astype(np.int64)  # traversal a -> b against the edge's min -> max
        index, plus, minus = coalesce_mu(torch.from_numpy(np.stack([rows, cols])),
                                         torch.from_numpy(agrees), torch.from_numpy(1 - agrees), len(e))
    else:
        index = torch.zeros((2, 0), dtype=torch.long)
        plus = minus = torch.zeros(0, dtype=torch.long)
    cx = MuLefschetzComplex([num_nodes, len(e), len(rings)], {1: base.mu_index[1], 2: index},
                            {1: base.mu_plus[1], 2: plus}, {1: base.mu_minus[1], 2: minus})
    return cx, rings


# ------------------------------------------------------------------ simplicial complexes


def simplicial_complex(simplices: Sequence[Sequence[int]] | np.ndarray,
                       dim: int | None = None) -> tuple[MuLefschetzComplex, list[np.ndarray]]:
    """The simplicial complex generated by `simplices` (all their faces are added).

    Vertices may carry any integer labels; 0-cell i is the i-th smallest label. The k-cells are
    the k-simplices in lexicographic order of their (sorted) labels. dim pads the top dimension
    (e.g. to batch complexes of different dimensions); default: the largest simplex.

    Returns the complex and, per dimension k, an (n_k, k + 1) array of the cells' vertex labels.
    """
    groups: dict[int, list[np.ndarray]] = {}
    if isinstance(simplices, np.ndarray) and simplices.ndim == 2:
        groups[simplices.shape[1] - 1] = [np.sort(simplices.astype(np.int64), axis=1)]
    else:
        for s in simplices:
            s = np.sort(np.asarray(s, dtype=np.int64))
            groups.setdefault(len(s) - 1, []).append(s[None])
        groups = {k: [np.concatenate(v)] for k, v in groups.items()}
    if not groups:
        raise ValueError("no simplices")
    tops = {k: v[0] for k, v in groups.items()}
    for k, s in tops.items():
        if k < 0 or np.any(s[:, 1:] == s[:, :-1]):
            raise ValueError("a simplex has a repeated vertex")
    d = max(tops)
    if dim is not None:
        if dim < d:
            raise ValueError(f"dim={dim} is below the largest simplex dimension {d}")
        d = dim

    # faces of every dimension: all (j + 1)-subsets of the columns of every simplex of dimension >= j
    faces: list[np.ndarray] = []
    for j in range(d + 1):
        parts = [s[:, list(cols)] for k, s in tops.items() if k >= j for cols in itertools.combinations(range(k + 1), j + 1)]
        faces.append(np.unique(np.concatenate(parts), axis=0) if parts else np.zeros((0, j + 1), dtype=np.int64))

    index, plus, minus = {}, {}, {}
    for k in range(1, d + 1):
        cells, n = faces[k], len(faces[k])
        if n == 0:
            index[k] = torch.zeros((2, 0), dtype=torch.long)
            plus[k] = minus[k] = torch.zeros(0, dtype=torch.long)
            continue
        facets = np.concatenate([np.delete(cells, i, axis=1) for i in range(k + 1)])  # facet i of every cell
        cols = _lookup(faces[k - 1], facets)
        rows = np.tile(np.arange(n), k + 1)
        even = np.repeat((np.arange(k + 1) % 2 == 0).astype(np.int64), n)
        order = np.lexsort((cols, rows))
        index[k] = torch.from_numpy(np.stack([rows[order], cols[order]]))
        plus[k] = torch.from_numpy(even[order])
        minus[k] = torch.from_numpy(1 - even[order])
    return MuLefschetzComplex([len(f) for f in faces], index, plus, minus), faces


def barycentric_subdivision(simplices: Sequence[Sequence[int]] | np.ndarray) -> np.ndarray:
    """Top simplices of the barycentric subdivision of the complex generated by `simplices`.

    All simplices must have the same dimension k. Each one splits into (k + 1)! simplices, one per
    chain of faces v_{p(0)} < {v_{p(0)}, v_{p(1)}} < ... ; the new vertices are the faces of the
    complex, numbered by dimension, then in lexicographic order (as in simplicial_complex).
    """
    s = np.sort(np.asarray(simplices, dtype=np.int64), axis=1)
    if s.ndim != 2:
        raise ValueError("all simplices must have the same dimension")
    k = s.shape[1] - 1
    _, faces = simplicial_complex(s)
    offset = np.cumsum([0] + [len(f) for f in faces])
    out = []
    for perm in itertools.permutations(range(k + 1)):
        chain = [offset[j] + _lookup(faces[j], s[:, sorted(perm[:j + 1])]) for j in range(k + 1)]
        out.append(np.stack(chain, axis=1))
    return np.concatenate(out)


def _lookup(table: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Position of each row of `rows` in `table` (unique rows, lexicographically sorted)."""
    if len(rows) == 0:
        return np.zeros(0, dtype=np.int64)
    both = np.concatenate([table, rows])
    unique, inverse = np.unique(both, axis=0, return_inverse=True)
    if len(unique) != len(table):
        raise KeyError("a row is not in the table")
    return inverse.reshape(-1)[len(table):]
