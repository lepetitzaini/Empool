"""Morse reduction of a complex along a matching (notes, Section 2.4), with routing maps (Section 2.5)."""

from __future__ import annotations

import torch
from torch import Tensor

from .MorseMatching import MorseMatching
from .MuLefschetzComplex import MuLefschetzComplex


class Reduction:
    """The result of reducing a complex along a Morse matching.

    complex:  the reduced complex, on the critical cells.
    matching: the matching it was reduced along (keeps the old complex).
    new_id:   new_id[j] = (old num_cells[j],) new id of each critical j-cell, -1 otherwise.
              A critical cell becomes a new cell of the same dimension.

    Routing of the other cells, for feature pooling and provenance. New cells are
    indexed globally across dimensions: new i-cell c has global id offset[i] + c;
    the extra id `dump` = offset[-1] receives nothing.
    target:   target[j] = (old num_cells[j],) global id of the new cell that absorbs
              each old j-cell with weight 1 (tree members); `dump` for critical
              cells and for split cells.
    split:    split[j] = (src, dst, weight): old j-cells of o-trees, spread over the
              level-1 roots of their vertices, each distinct vertex with an equal
              share (dst are global ids; weights sum to 1 per src).

    Every old cell is accounted for exactly once: by new_id, target or split.
    """

    __slots__ = ("complex", "matching", "new_id", "offset", "target", "split")

    def __init__(self, complex, matching, new_id, offset, target, split) -> None:
        self.complex = complex
        self.matching = matching
        self.new_id = new_id
        self.offset = offset
        self.target = target
        self.split = split

    @property
    def dump(self) -> int:
        return self.offset[-1]

    def routing(self, j: int, dtype: torch.dtype = torch.float32) -> tuple[Tensor, Tensor, Tensor]:
        """All the routing of old j-cells as one COO (src, global dst, weight).
        Synchronises: for tests, provenance and inspection, not for pooling."""
        crit = (self.new_id[j] >= 0).nonzero().squeeze(1)
        absorbed = (self.target[j] != self.dump).nonzero().squeeze(1)
        s_src, s_dst, s_w = self.split[j]
        ones = torch.ones(crit.shape[0] + absorbed.shape[0], dtype=dtype, device=crit.device)
        src = torch.cat([crit, absorbed, s_src])
        dst = torch.cat([self.offset[j] + self.new_id[j][crit], self.target[j][absorbed], s_dst])
        return src, dst, torch.cat([ones, s_w.to(dtype)])

    def __repr__(self) -> str:
        return f"Reduction({self.matching.complex.num_cells} -> {self.complex.num_cells})"


def reduce(matching: MorseMatching, weight_dtype: torch.dtype = torch.float32) -> Reduction:
    """Reduce matching.complex along the matching.

    Host synchronisations: one for the new sizes, one per block for the coalesced
    incidences, and a few per dimension that has o-trees (their vertex sets).
    """
    cx, d = matching.complex, matching.dim
    counts = matching.num_critical()
    offset = [0]
    for c in counts:
        offset.append(offset[-1] + c)

    new_id = {}
    for j in range(d + 1):
        critical = matching.critical(j)
        new_id[j] = torch.where(critical, critical.cumsum(0) - 1, -1)
    graph = {j: _compact(cx.graph[j], new_id[j], counts[j]) for j in range(d + 1)}

    index, plus, minus = {}, {}, {}
    for k in range(1, d + 1):
        index[k], plus[k], minus[k] = _transport(matching, new_id, counts, k)
    reduced = MuLefschetzComplex(counts, index, plus, minus, graph, cx.num_graphs)

    target, o_tree = _targets(matching, new_id, offset)
    split = {
        j: _split(matching, new_id, offset, j, o_tree[j], weight_dtype) for j in range(d + 1)
    }
    return Reduction(reduced, matching, new_id, offset, target, split)


# ---------------------------------------------------------------- transport


def _transport(matching: MorseMatching, new_id: dict, counts: list[int], k: int):
    """Block k of the reduced complex (notes, Section 2.4).

    k = 1: critical edges keep their row; each vertex column becomes its level-1 root.
    k >= 2: each row moves to the root of its tree at level k, swapping mu+ and mu-
    where the orientation flips; o-tree cells and cells matched at level k + 1 are
    dropped; only critical columns are kept (a link inside a tree would otherwise
    show up as a phantom (1, 1) incidence).
    """
    cx = matching.complex
    rows, cols = cx.mu_index[k]
    plus, minus = cx.mu_plus[k], cx.mu_minus[k]
    if k == 1:
        r = new_id[1][rows]
        c = new_id[0][matching.root(1)[cols]]
    else:
        root = matching.root(k)[rows]
        r = torch.where(root >= 0, new_id[k][root.clamp(min=0)], -1)
        c = new_id[k - 1][cols]
        flip = matching.flip(k)[rows]
        plus, minus = torch.where(flip, minus, plus), torch.where(flip, plus, minus)
    return _coalesce_kept(r, c, plus, minus, (r >= 0) & (c >= 0), counts[k], counts[k - 1])


def _coalesce_kept(r, c, plus, minus, keep, num_rows: int, num_cols: int):
    """Canonical block from mapped entries: drop the others, sum repeated pairs.

    Dropped entries get a sentinel key that sorts last, and one sentinel entry is
    always appended, so the last group is the sentinel and is sliced off without
    another synchronisation. One host synchronisation (the number of groups).
    """
    device = r.device
    if num_rows == 0 or num_cols == 0:
        empty = torch.zeros(0, dtype=torch.long, device=device)
        return torch.zeros((2, 0), dtype=torch.long, device=device), empty, empty
    sentinel = num_rows * num_cols
    key = torch.where(keep, r * num_cols + c, sentinel)
    key = torch.cat([key, key.new_full((1,), sentinel)])
    plus = torch.cat([plus, plus.new_zeros(1)])
    minus = torch.cat([minus, minus.new_zeros(1)])
    key, perm = torch.sort(key)
    unique, group = torch.unique_consecutive(key, return_inverse=True)
    n = unique.shape[0]
    p = torch.zeros(n, dtype=torch.long, device=device).index_add_(0, group, plus[perm])
    m = torch.zeros(n, dtype=torch.long, device=device).index_add_(0, group, minus[perm])
    unique, p, m = unique[:-1], p[:-1], m[:-1]
    return torch.stack([unique // num_cols, unique % num_cols]), p, m


def _compact(values: Tensor, new_id: Tensor, count: int) -> Tensor:
    """values[new_id >= 0], in new-id order, without synchronising (spare slot for the rest)."""
    out = values.new_empty(count + 1)
    out.scatter_(0, torch.where(new_id >= 0, new_id, count), values)
    return out[:count]


# ---------------------------------------------------------------- routing


def _targets(matching: MorseMatching, new_id: dict, offset: list[int]):
    """Absorbing cell of every tree member, and masks of the o-tree cells. Sync-free."""
    cx, d = matching.complex, matching.dim
    dump, device = offset[-1], cx.device
    target = {j: torch.full((n,), dump, dtype=torch.long, device=device) for j, n in enumerate(cx.num_cells)}
    o_tree = {j: torch.zeros(n, dtype=torch.bool, device=device) for j, n in enumerate(cx.num_cells)}
    for k in range(1, d + 1):
        g, p = matching.graphs[k], matching.parents[k]
        if g.num_links == 0:
            continue
        child = g.node_mask & (p >= 0)  # non-root nodes, each with its parent link
        link_cell = g.links[p.clamp(min=0)]
        if g.primal:  # vertices and the edges of their trees go to the root vertex
            dest = offset[0] + new_id[0][matching.root(1)]
            target[0] = torch.where(child, dest, target[0])
            target[1] = _scatter_where(target[1], link_cell, dest, child)
        else:  # k-cells and their links go to the critical root; o-trees are split later
            root = matching.root(k)
            in_tree = child & (root >= 0)
            dest = offset[k] + new_id[k][root.clamp(min=0)]
            target[k] = torch.where(in_tree, dest, target[k])
            target[k - 1] = _scatter_where(target[k - 1], link_cell, dest, in_tree)
            in_o_tree = child & (root < 0)
            o_tree[k] |= in_o_tree
            o_tree[k - 1] = _scatter_where(o_tree[k - 1], link_cell, in_o_tree, in_o_tree)
    return target, o_tree


def _scatter_where(base: Tensor, index: Tensor, values: Tensor, mask: Tensor) -> Tensor:
    """base with base[index[mask]] = values[mask], without synchronising (spare slot)."""
    n = base.shape[0]
    out = torch.cat([base, base.new_empty(1)])
    out.scatter_(0, torch.where(mask, index, n), values)
    return out[:n]


def _split(matching: MorseMatching, new_id: dict, offset: list[int], j: int, mask: Tensor, dtype):
    """o-tree j-cells spread over the level-1 roots of their vertices, by vertex."""
    cx = matching.complex
    device = cx.device
    src = mask.nonzero().squeeze(1)
    if src.numel() == 0:
        empty = torch.zeros(0, dtype=torch.long, device=device)
        return empty, empty, torch.zeros(0, dtype=dtype, device=device)
    owner, cell = src, src
    for i in range(j, 0, -1):  # descend to the vertices, one block at a time
        owner, cell = _faces(cx, i, owner, cell)
        key = torch.unique(owner * cx.num_cells[i - 1] + cell)
        owner, cell = key // cx.num_cells[i - 1], key % cx.num_cells[i - 1]
    sink = offset[0] + new_id[0][matching.root(1)[cell]]
    num_vertices = torch.zeros(cx.num_cells[j], dtype=dtype, device=device)
    num_vertices.index_add_(0, owner, torch.ones(owner.shape[0], dtype=dtype, device=device))
    share = 1.0 / num_vertices[owner]
    key, group = torch.unique(owner * (offset[-1] + 1) + sink, return_inverse=True)
    weight = torch.zeros(key.shape[0], dtype=dtype, device=device).index_add_(0, group, share)
    return key // (offset[-1] + 1), key % (offset[-1] + 1), weight


def _faces(cx: MuLefschetzComplex, i: int, owner: Tensor, cell: Tensor):
    """For pairs (owner, i-cell), all pairs (owner, face) over the faces of the cell.
    Rows of block i are contiguous (sorted), so faces are a gather; one synchronisation."""
    rows, cols = cx.mu_index[i]
    ptr = torch.searchsorted(rows, torch.arange(cx.num_cells[i] + 1, device=rows.device))
    start = ptr[cell]
    reps = ptr[cell + 1] - start
    total = int(reps.sum())
    which = torch.repeat_interleave(torch.arange(cell.shape[0], device=rows.device), reps, output_size=total)
    base = torch.repeat_interleave(start - (reps.cumsum(0) - reps), reps, output_size=total)
    return owner[which], cols[base + torch.arange(total, device=rows.device)]