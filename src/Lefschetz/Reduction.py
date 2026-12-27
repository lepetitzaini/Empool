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

    Both the positive and negative incidence counts and the sparse vertex supports are carried
    to the critical cells. Support is used only for feature routing.
    """
    cx, d = matching.complex, matching.dim
    # Count grounded pairs in the same host transfer as the critical sizes.
    # Each pair contributes one outside cell to each of its two dimensions.
    totals = [matching.critical(j).sum() for j in range(d + 1)]
    totals.extend(((matching.root(k) < 0) & matching.graphs[k].node_mask).sum()
                  for k in range(2, d + 1))
    sizes = torch.stack(totals).tolist()
    counts = sizes[:d + 1]
    outside = [0] * (d + 1)
    for k, pairs in enumerate(sizes[d + 1:], start=2):
        outside[k] += pairs
        outside[k - 1] += pairs
    offset = [0]
    for c in counts:
        offset.append(offset[-1] + c)

    new_id = {}
    for j in range(d + 1):
        critical = matching.critical(j)
        new_id[j] = torch.where(critical, critical.cumsum(0) - 1, -1)
    graph = {j: _compact(cx.graph[j], new_id[j], counts[j]) for j in range(d + 1)}

    sink = new_id[0][matching.root(1)] if d else new_id[0]
    index, plus, minus = {}, {}, {}
    for k in range(1, d + 1):
        index[k], plus[k], minus[k] = _transport(matching, new_id, counts, k, sink)
    target = _targets(matching, new_id, offset, sink)
    vertex_index = {k: _pooled_support(cx, k, new_id[k], target, offset, sink) for k in range(2, d + 1)}
    reduced = MuLefschetzComplex(counts, index, plus, minus, graph, cx.num_graphs, vertex_index=vertex_index)
    # Primal graphs and closed forests need no outside routing at all.
    empty = sink.new_empty(0)
    no_split = (empty, empty, empty.new_empty(0, dtype=weight_dtype))
    split = {}
    for j, n in enumerate(outside):
        if n:
            # Every noncritical cell with no direct destination is in an o-tree.
            mask = (new_id[j] < 0) & (target[j] == offset[-1])
            split[j] = _split(cx, j, mask, sink, counts[0], n, weight_dtype)
        else:
            split[j] = no_split
    return Reduction(reduced, matching, new_id, offset, target, split)


# ---------------------------------------------------------------- transport


def _transport(matching: MorseMatching, new_id: dict, counts: list[int], k: int, sink: Tensor):
    """Block k of the reduced complex (notes, Section 2.4).

    At level 1, critical edges keep their row and each vertex column moves to its
    root. At higher levels, rows move to their critical roots and only critical
    columns survive. Both cases swap mu+ and mu- when the basis sign flips.

    The difference of the counts gives the integer Morse boundary. The mu
    rule transports multiplicities along alternating paths in the current
    complex. After several reductions these may overcount paths in the
    original complex. The kappa ablation only requires an integer unit pivot.
    """
    cx = matching.complex
    rows, cols = cx.mu_index[k]
    plus, minus = cx.mu_plus[k], cx.mu_minus[k]
    if k == 1:
        r = new_id[1][rows]
        c = sink[cols]
        flip = matching.flip(1)[cols]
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
    key, perm = torch.sort(key)
    # Append after sorting. The sentinel needs no dummy signed counts.
    key = torch.cat([key, key.new_full((1,), sentinel)])
    unique, group = torch.unique_consecutive(key, return_inverse=True)
    group = group[:-1]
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


def _targets(matching: MorseMatching, new_id: dict, offset: list[int], sink: Tensor):
    """Write a destination for each absorbed cell, leaving all others at dump."""
    cx, dump = matching.complex, offset[-1]
    # A spare row absorbs masked scatter writes. A cell can be matched at
    # only one level, so earlier destinations survive later writes.
    buffers = {j: sink.new_full((n + 1,), dump) for j, n in enumerate(cx.num_cells)}
    for k in range(1, cx.dim + 1):
        g, p = matching.graphs[k], matching.parents[k]
        if not g.num_links:
            continue
        child = p >= 0
        link_cell = g.links[p.clamp_min(0)]
        if g.primal:
            dest = sink
        else:
            root = matching.root(k)
            child = child & (root >= 0)
            dest = offset[k] + new_id[k][root.clamp_min(0)]
        # Ascending order visits each node dimension before it can receive
        # link destinations from the level above.
        buffers[g.node_dim][:-1] = torch.where(child, dest, dump)
        skip = cx.num_cells[g.link_dim]
        buffers[g.link_dim].scatter_(0, torch.where(child, link_cell, skip), dest)
    return {j: buf[:-1] for j, buf in buffers.items()}


def _pooled_support(cx: MuLefschetzComplex, k: int, new_id: Tensor, target: dict,
                    offset: list[int], sink: Tensor) -> Tensor:
    """Union the supports of a critical k-cell, its dual tree nodes and its used links.

    Each vertex is pushed to its new primal root. A sink occurs once per new
    cell, even when several old members or vertices reach it.
    """
    if offset[k] == offset[k + 1]:
        return sink.new_empty((2, 0))
    cell, vertex = cx.vertex_support(k)
    link, link_vertex = cx.vertex_support(k - 1)
    owner = torch.where(new_id >= 0, offset[k] + new_id, target[k])
    dest = torch.cat([owner[cell], target[k - 1][link]])
    vertices = torch.cat([vertex, link_vertex])
    # One discarded key saves a separate variable-length nonzero selection.
    stride = max(1, offset[1])
    keep = (dest >= offset[k]) & (dest < offset[k + 1])
    key = torch.where(keep, (dest - offset[k]) * stride + sink[vertices], -1)
    key = torch.unique(torch.cat([key.new_full((1,), -1), key]))[1:]
    return torch.stack([key // stride, key % stride])


def _split(cx: MuLefschetzComplex, j: int, mask: Tensor, sink: Tensor, num_sinks: int,
           expected: int, dtype):
    """Count distinct current vertices, preserving their votes when sinks coincide."""
    cell, vertex = cx.vertex_support(j)
    stride = max(1, num_sinks)
    key = torch.where(mask[cell], cell * stride + sink[vertex], -1)
    keys, votes = torch.unique(torch.cat([key.new_full((1,), -1), key]), return_counts=True)
    keys, votes = keys[1:], votes[1:]
    row = keys // stride
    if torch.unique_consecutive(row).numel() != expected:
        raise ValueError(f"o-tree {j}-cell has no vertex support; supply its geometric incidence or vertex_index")
    degree = sink.new_zeros(mask.numel()).index_add_(0, row, votes)
    precision = torch.float64 if dtype == torch.float64 else torch.float32
    weight = votes.to(precision) / degree[row]
    return row, keys % stride, weight.to(dtype)
