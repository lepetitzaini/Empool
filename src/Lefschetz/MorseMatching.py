"""Morse matchings in forest form: one rooted spanning forest per pairing graph (notes, Section 2.2)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

import torch
from torch import Tensor

from .MuLefschetzComplex import MuLefschetzComplex
from .PairingGraph import PairingGraph


class MorseMatching:
    """The matching chosen by one pooling layer on a complex (possibly a batch).

    Stored in forest form: for each level k = 1..d, the pairing graph Gamma_k it
    was chosen on and one parent pointer per node, i.e. per node_dim-cell:

        parents[k][x] = index into graphs[k].links of the link from x to its
                        parent, or -1 if x is a root or not a node of Gamma_k.

    A non-root node is paired with its parent link: (sigma, tau) = (link, x) at
    dual levels, (x, link) at level 1. A node whose parent link is a ground link
    belongs to an o-tree: its tree has no critical cell. By the Forest lemma the
    matching is mu-acyclic, provided each Gamma_k was built from this complex
    with the cells matched at level k + 1 marked unavailable (validate() checks it).

    A matching only makes sense relative to its complex, so it keeps a reference
    to it. Instances are immutable; derived quantities are computed once, on the
    complex's device, without host synchronisation (except counts and pairs).
    """

    __slots__ = ("complex", "graphs", "parents", "_root", "_flip", "_critical")

    def __init__(
        self,
        complex: MuLefschetzComplex,
        graphs: Mapping[int, PairingGraph],
        parents: Mapping[int, Tensor],
    ) -> None:
        levels = set(range(1, complex.dim + 1))
        if set(graphs) != levels or set(parents) != levels:
            raise ValueError(f"need a pairing graph and parents for every level 1..{complex.dim}")
        self.complex = complex
        self.graphs = dict(graphs)
        self.parents = dict(parents)
        self._root: dict[int, Tensor] = {}
        self._flip: dict[int, Tensor] = {}
        self._critical: dict[int, Tensor] | None = None

    @property
    def dim(self) -> int:
        return self.complex.dim

    # ------------------------------------------------------------ trees

    def root(self, k: int) -> Tensor:
        """(num_nodes,) cell id of the critical root of each node's tree at level k;
        -1 if the tree is attached to the ground (o-tree) or the cell is not a node."""
        if k not in self._root:
            self._trees(k)
        return self._root[k]

    def flip(self, k: int) -> Tensor:
        """(num_nodes,) bool: whether a node's orientation is reversed relative to its
        root, i.e. g(tau) = t in the transport rule. Always False at level 1."""
        if k not in self._flip:
            self._trees(k)
        return self._flip[k]

    def _trees(self, k: int) -> None:
        """Roots and orientations by pointer jumping: ceil(log2 n) rounds of gathers."""
        g, p = self.graphs[k], self.parents[k]
        n, device = g.num_nodes, p.device
        nodes = torch.arange(n, device=device)
        ground = n  # virtual node: the parent of every node attached through a ground link
        has_parent = p >= 0
        if g.num_links == 0:
            self._root[k] = torch.where(g.node_mask, nodes, -1)
            self._flip[k] = torch.zeros(n, dtype=torch.bool, device=device)
            return
        link = p.clamp(min=0)
        side = (g.ends[link, 1] == nodes).long()  # which end of its parent link the node is
        other = g.ends[link, 1 - side]  # the parent node, -1 for the ground
        jump = torch.where(has_parent, torch.where(other >= 0, other, ground), nodes)

        if g.primal:
            step = torch.zeros(n, dtype=torch.bool, device=device)
        else:  # g = g(parent) mu^(parent, sigma) t mu^(node, sigma): flips iff both signs agree
            minus = self.complex.mu_minus[k]
            mine = g.entry[link, side]
            theirs = g.entry[link, 1 - side]
            same_sign = (minus[mine] > 0) == (minus[theirs.clamp(min=0)] > 0)
            step = has_parent & (theirs >= 0) & same_sign

        jump = torch.cat([jump, jump.new_tensor([ground])])
        acc = torch.cat([step, step.new_zeros(1)])
        for _ in range(max(1, n.bit_length())):
            acc = acc ^ acc[jump]
            jump = jump[jump]
        root = jump[:n]
        self._root[k] = torch.where(g.node_mask & (root != ground), root, -1)
        self._flip[k] = acc[:n]

    # ------------------------------------------------------------ matched cells

    def used_links(self, k: int) -> Tensor:
        """(num_cells[link_dim],) bool: the links of Gamma_k used by the forest
        (including ground links), i.e. the link cells matched at level k."""
        g = self.graphs[k]
        return used_links(g, self.parents[k], self.complex.num_cells[g.link_dim])

    def critical(self, j: int) -> Tensor:
        """(num_cells[j],) bool: the j-cells left unmatched by every level."""
        if self._critical is None:
            matched = {
                j: torch.zeros(n, dtype=torch.bool, device=self.complex.device)
                for j, n in enumerate(self.complex.num_cells)
            }
            for k, g in self.graphs.items():
                matched[g.node_dim] |= g.node_mask & (self.parents[k] >= 0)
                matched[g.link_dim] |= self.used_links(k)
            self._critical = {j: ~m for j, m in matched.items()}
        return self._critical[j]

    def num_critical(self) -> list[int]:
        """Number of critical cells per dimension (one host synchronisation)."""
        return torch.stack([self.critical(j).sum() for j in range(self.dim + 1)]).tolist()

    def pairs(self, k: int) -> Tensor:
        """(2, n) pairs (sigma, tau) matched at level k, as cell ids of dimension k-1 and k.
        Data-dependent size: synchronises (meant for tests and debugging)."""
        g, p = self.graphs[k], self.parents[k]
        x = (g.node_mask & (p >= 0)).nonzero().squeeze(1)
        link = g.links[p[x]]
        return torch.stack([x, link]) if g.primal else torch.stack([link, x])

    # ------------------------------------------------------------ validation

    def validate(self, rule: Literal["mu", "eps"] = "mu") -> None:
        """Raise ValueError unless this is a forest matching of its complex.

        Checks, per level: shapes; parents only on nodes; every non-root node is an
        end of its parent link; every link has at most one child; no cycle in the
        parent pointers; and Gamma_k equals the pairing graph rebuilt from the
        complex, with the cells matched at level k + 1 unavailable. Together these
        make the matching mu-acyclic (Forest lemma). Finally, every cell is matched
        at most once. Synchronises: meant for tests and debug mode.
        """
        cx = self.complex
        available = None
        for k in range(self.dim, 0, -1):
            g, p = self.graphs[k], self.parents[k]
            _check(g.level == k, f"graphs[{k}] is for level {g.level}")
            _check(
                p.dtype == torch.long and tuple(p.shape) == (g.num_nodes,),
                f"parents[{k}] must be a long tensor of shape ({g.num_nodes},)",
            )
            rebuilt = PairingGraph.build(cx, k, available, rule)
            _check(
                torch.equal(rebuilt.node_mask, g.node_mask)
                and torch.equal(rebuilt.links, g.links)
                and torch.equal(rebuilt.ends, g.ends)
                and torch.equal(rebuilt.entry, g.entry),
                f"graphs[{k}] is not the pairing graph of the complex at level {k}",
            )
            if p.numel():
                _check(int(p.min()) >= -1 and int(p.max()) < g.num_links, f"parents[{k}]: out of range")
                _check(not bool((p[~g.node_mask] >= 0).any()), f"parents[{k}]: parent on a non-node")
            nodes = torch.arange(g.num_nodes, device=p.device)
            child = p >= 0
            if bool(child.any()):
                ends = g.ends[p[child]]
                _check(
                    bool(((ends[:, 0] == nodes[child]) | (ends[:, 1] == nodes[child])).all()),
                    f"parents[{k}]: a node is not an end of its parent link",
                )
                children = torch.bincount(p[child], minlength=g.num_links)
                _check(bool((children <= 1).all()), f"parents[{k}]: a link has two children")
                root = self.root(k)
                is_root = g.node_mask & ~child
                ends_ok = (root == -1) | is_root[root.clamp(min=0)]
                _check(bool(ends_ok[g.node_mask].all()), f"parents[{k}]: cycle in the parent pointers")
            if k >= 2:
                available = ~self.used_links(k)
        counts = {
            j: torch.zeros(n, dtype=torch.long, device=cx.device) for j, n in enumerate(cx.num_cells)
        }
        for k, g in self.graphs.items():
            counts[g.node_dim] += (g.node_mask & (self.parents[k] >= 0)).long()
            counts[g.link_dim] += self.used_links(k).long()
        for j, c in counts.items():
            _check(bool((c <= 1).all()), f"a {j}-cell is matched twice")

    def __repr__(self) -> str:
        pairs = [int((self.graphs[k].node_mask & (self.parents[k] >= 0)).sum()) for k in range(1, self.dim + 1)]
        return f"MorseMatching(pairs per level={pairs}, critical={self.num_critical()})"


def used_links(graph: PairingGraph, parent: Tensor, num_link_cells: int) -> Tensor:
    """(num_link_cells,) bool: the link cells used by a forest on `graph`.

    Standalone so that a sampler can mark them unavailable for the level below
    before the whole matching exists. Sync-free.
    """
    if graph.num_links == 0:
        return torch.zeros(num_link_cells, dtype=torch.bool, device=parent.device)
    hits = torch.zeros(num_link_cells, dtype=torch.long, device=parent.device)
    hits.index_add_(0, graph.links[parent.clamp(min=0)], (parent >= 0).long())
    return hits > 0


def _check(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)