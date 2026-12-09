"""Pairing graphs Gamma_k: where one level of a pooling layer may pair cells (notes, Section 2.2)."""

from __future__ import annotations

from typing import Literal

import torch
from torch import Tensor

from .MuLefschetzComplex import MuLefschetzComplex


class PairingGraph:
    """Gamma_k for one level of one pooling layer, over a whole batch.

    Level k pairs (k-1)-cells with k-cells. Cells keep their ids in the complex;
    nothing is renumbered.

    - Dual (k >= 2): nodes are the k-cells, links are (k-1)-cells. A (k-1)-cell is
      an interior link x - y if its available cofaces are exactly two cells x != y,
      each with |mu| = 1, and a ground link x - o if its only available coface is x,
      with |mu| = 1. Other (k-1)-cells (branching, glued twice to one cell, or with
      no available coface) are not links.
    - Primal (k = 1): nodes are the 0-cells, links are the available 1-cells with
      two distinct endpoints, each with |mu| = 1. Loops are not links, and there
      are no ground links.

    A k-cell is available unless it was matched at level k + 1. With the default
    mu rule, rooted spanning forests taken top-down give a mu-acyclic matching
    (Forest lemma). The eps rule tests eligibility on the integer boundary.

    Attributes
    ----------
    level:     k.
    primal:    True iff k == 1.
    node_dim:  dimension of the nodes (0 if primal, else k).
    link_dim:  dimension of the links (1 if primal, else k - 1).
    num_nodes: number of node_dim-cells in the complex.
    node_mask: (num_nodes,) bool; False for k-cells matched at level k + 1, which
               are not nodes of Gamma_k.
    links:     (L,) cell ids of the links, increasing.
    ends:      (L, 2) node ids of each link's endpoints, with ends[:, 0] < ends[:, 1];
               ends[:, 1] = -1 for a ground link.
    entry:     (L, 2) positions, in complex.mu_index[k], of the incidences between
               each link and its endpoints (-1 for the ground); signs and counts
               of an endpoint are read from there.
    """

    __slots__ = (
        "level",
        "primal",
        "node_dim",
        "link_dim",
        "num_nodes",
        "node_mask",
        "links",
        "ends",
        "entry",
    )

    def __init__(
        self,
        level: int,
        num_nodes: int,
        node_mask: Tensor,
        links: Tensor,
        ends: Tensor,
        entry: Tensor,
    ) -> None:
        self.level = int(level)
        self.primal = self.level == 1
        self.node_dim = 0 if self.primal else self.level
        self.link_dim = 1 if self.primal else self.level - 1
        self.num_nodes = int(num_nodes)
        self.node_mask = node_mask
        self.links = links
        self.ends = ends
        self.entry = entry

    @classmethod
    def build(
        cls,
        cx: MuLefschetzComplex,
        k: int,
        available: Tensor | None = None,
        rule: Literal["mu", "eps"] = "mu",
    ) -> PairingGraph:
        """Gamma_k of cx, on cx's device.

        available: (num_cells[k],) bool, False for the k-cells matched at level
                   k + 1; None if all are available.
        rule:      'mu' (ours) counts incidences by |mu|. 'eps' (ablation) ignores
                   incidences with eps = 0 and counts the others by |eps|.
                   This choice affects matching eligibility. Message passing
                   still uses both |mu| and |eps| on the stored incidences.

        Cost: O(nnz of block k), and one host synchronisation (the number of links).
        """
        if not 1 <= k <= cx.dim:
            raise ValueError(f"level {k} is outside 1..{cx.dim}")
        rows, cols = cx.mu_index[k]
        device = rows.device
        if available is None:
            available = torch.ones(cx.num_cells[k], dtype=torch.bool, device=device)
        present = available[rows]
        if rule == "mu":
            weight = cx.mu_abs(k)
        elif rule == "eps":
            eps = cx.eps(k)
            present = present & (eps != 0)
            weight = eps.abs()
        else:
            raise ValueError(f"unknown rule {rule!r}")

        primal = k == 1
        if primal:  # links are 1-cells (rows), nodes are 0-cells (cols)
            links, ends, entry = _links(rows, cols, present, weight, cx.num_cells[1], ground=False)
            node_mask = torch.ones(cx.num_cells[0], dtype=torch.bool, device=device)
            return cls(k, cx.num_cells[0], node_mask, links, ends, entry)
        # links are (k-1)-cells (cols), nodes are k-cells (rows)
        links, ends, entry = _links(cols, rows, present, weight, cx.num_cells[k - 1], ground=True)
        return cls(k, cx.num_cells[k], available, links, ends, entry)

    @property
    def num_links(self) -> int:
        return int(self.links.shape[0])

    def repeat(self, cx: MuLefschetzComplex, copies: int) -> PairingGraph:
        """Lift this graph to cx.repeat(copies), keeping ground and missing-entry sentinels."""
        if copies < 1:
            raise ValueError("copies must be positive")
        if copies == 1:
            return self
        offsets = torch.arange(copies, device=self.links.device)
        links = self.links + offsets[:, None] * cx.num_cells[self.link_dim]

        def endpoints(values: Tensor, stride: int) -> Tensor:
            shifted = values + offsets[:, None, None] * stride
            return torch.where(values < 0, values, shifted).reshape(-1, 2)

        return PairingGraph(self.level, copies * self.num_nodes, self.node_mask.repeat(copies),
                            links.flatten(), endpoints(self.ends, self.num_nodes),
                            endpoints(self.entry, cx.mu_index[self.level].shape[1]))

    def is_ground(self) -> Tensor:
        """(L,) bool: which links join a node to the ground."""
        return self.ends[:, 1] < 0

    def signs(self, cx: MuLefschetzComplex) -> Tensor:
        """(L, 2) eps between each link and its endpoints (0 for the ground)."""
        eps = cx.eps(self.level)
        return torch.where(self.entry >= 0, eps[self.entry.clamp(min=0)], 0)

    def __repr__(self) -> str:
        kind = "primal" if self.primal else "dual"
        ground = int(self.is_ground().sum())
        return (
            f"PairingGraph(level={self.level}, {kind}, nodes={int(self.node_mask.sum())}, "
            f"links={self.num_links} ({ground} ground))"
        )


def _links(
    link_of: Tensor,
    node_of: Tensor,
    present: Tensor,
    weight: Tensor,
    num_link_cells: int,
    ground: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    """Classify cells as links from the incidence entries, and find their endpoints.

    link_of / node_of: for each entry of the block, the cell on the link side and
    on the node side. present: whether the entry counts. weight: its multiplicity.
    A link has exactly two present entries of weight 1 (interior) or exactly one
    (ground, if allowed); its endpoints are the first and last present entries,
    found with scatter-min/max instead of a sort.
    """
    m = link_of.shape[0]
    device = link_of.device
    zeros = torch.zeros(num_link_cells, dtype=torch.long, device=device)
    count = zeros.index_add(0, link_of, present.long())
    total = zeros.index_add(0, link_of, weight * present)
    interior = (count == 2) & (total == 2)
    is_link = interior | ((count == 1) & (total == 1)) if ground else interior

    pos = torch.arange(m, device=device)
    first = torch.full((num_link_cells,), m, dtype=torch.long, device=device)
    first.scatter_reduce_(0, link_of, torch.where(present, pos, m), reduce="amin")
    last = torch.full((num_link_cells,), -1, dtype=torch.long, device=device)
    last.scatter_reduce_(0, link_of, torch.where(present, pos, -1), reduce="amax")

    links = is_link.nonzero().squeeze(1)  # the only host synchronisation
    e0 = first[links]
    e1 = torch.where(interior[links], last[links], -1)
    n0 = node_of[e0]
    n1 = torch.where(e1 >= 0, node_of[e1.clamp(min=0)], -1)
    return links, torch.stack([n0, n1], dim=1), torch.stack([e0, e1], dim=1)
