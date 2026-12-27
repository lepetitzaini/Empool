"""Integer Lefschetz complexes enriched with incidence multiplicities."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable, Mapping

import torch
from torch import Tensor


class MuLefschetzComplex:
    """A mu-enriched Lefschetz complex over Z, or a batch of such complexes.

    Raw incidence counts may use either basis sign for each cell, including a
    vertex. Reversing a cell swaps the two counts on every incidence with it,
    both as a face and as a coface.

    Cells are numbered within their dimension: the k-cells are 0, ..., num_cells[k] - 1.
    For each k = 1..d, mu_index[k] is a (2, nnz) tensor listing the pairs (tau, sigma)
    of a k-cell tau and a (k-1)-cell sigma with mu(tau, sigma) > 0, sorted by
    (tau, sigma) and without repeats; mu_plus[k] and mu_minus[k] hold the two counts.
    The multiplicity mu = mu+ + mu- and signed incidence kappa = mu+ - mu-
    are derived from these counts. Even if kappa vanishes, a pair with positive
    multiplicity stays in the support. The mod-two boundary is kappa_mod2.

    vertex_support(k) lists distinct (k-cell, current vertex) pairs in sorted COO
    order. Vertices support themselves and edges use mu_index[1], so a loop
    contributes its base vertex once. For k >= 2, regular inputs derive
    support from their faces on first use. Supply vertex_index[k] when the
    incidence blocks alone cannot recover it, as happens after Morse reduction.

    A batch is the disjoint union of its complexes: graph[k] gives the graph of each
    k-cell, and the cells of each graph are contiguous, in increasing graph order.
    A single complex is a batch of one.

    Sizes (num_cells, num_graphs) are Python ints on purpose: they are needed on the
    host to allocate tensors, so reading them never waits for the GPU. Computing
    new sparse support blocks and validating the complex can synchronise.

    Instances are treated as immutable: operations return new complexes.
    """

    __slots__ = ("num_cells", "mu_index", "mu_plus", "mu_minus", "graph", "num_graphs", "vertex_index")

    def __init__(
        self,
        num_cells: Iterable[int],
        mu_index: Mapping[int, Tensor],
        mu_plus: Mapping[int, Tensor],
        mu_minus: Mapping[int, Tensor],
        graph: Mapping[int, Tensor] | None = None,
        num_graphs: int = 1,
        *,
        vertex_index: Mapping[int, Tensor] | None = None,
    ) -> None:
        self.num_cells = [int(n) for n in num_cells]
        self.mu_index = dict(mu_index)
        self.mu_plus = dict(mu_plus)
        self.mu_minus = dict(mu_minus)
        if graph is None:
            device = next(iter(self.mu_index.values())).device if self.mu_index else None
            graph = {
                k: torch.zeros(n, dtype=torch.long, device=device)
                for k, n in enumerate(self.num_cells)
            }
            num_graphs = 1
        self.graph = dict(graph)
        self.num_graphs = int(num_graphs)
        self.vertex_index = {} if vertex_index is None else dict(vertex_index)

    def __setstate__(self, state) -> None:
        """Restore slotted complexes, including inputs saved before vertex_index existed."""
        attributes, slots = state
        self.vertex_index = {}
        for name, value in slots.items():
            setattr(self, name, value)
        if attributes:
            vars(self).update(attributes)

    # ----------------------------------------------------------------- basics

    @property
    def dim(self) -> int:
        """Top dimension d (fixed per dataset; a dimension may have no cells)."""
        return len(self.num_cells) - 1

    @property
    def device(self) -> torch.device:
        return self.graph[0].device

    def __repr__(self) -> str:
        nnz = [int(self.mu_index[k].shape[1]) for k in range(1, self.dim + 1)]
        return (
            f"MuLefschetzComplex(num_cells={self.num_cells}, nnz={nnz}, "
            f"num_graphs={self.num_graphs}, device={self.device})"
        )

    # ----------------------------------------------------------- derived maps

    def mu(self, k: int) -> Tensor:
        """Incidence multiplicities mu+ + mu- in the order of mu_index[k]."""
        return self.mu_plus[k] + self.mu_minus[k]

    def kappa(self, k: int) -> Tensor:
        """Signed integer incidences mu+ - mu-. Use kappa_mod2 for parity."""
        return self.mu_plus[k] - self.mu_minus[k]

    def kappa_mod2(self, k: int) -> Tensor:
        """Incidences over Z/2, including zeros on the stored support."""
        return self.kappa(k) % 2

    def mu_abs(self, k: int) -> Tensor:
        """Deprecated alias for mu(k)."""
        warnings.warn("Use mu(k) instead of mu_abs(k)", DeprecationWarning, stacklevel=2)
        return self.mu(k)

    def eps(self, k: int) -> Tensor:
        """Deprecated alias for kappa(k)."""
        warnings.warn("Use kappa(k) instead of eps(k)", DeprecationWarning, stacklevel=2)
        return self.kappa(k)

    def sparse(self, k: int, values: Tensor) -> Tensor:
        """Values aligned with mu_index[k], as a sparse (num_cells[k], num_cells[k-1]) matrix."""
        size = (self.num_cells[k], self.num_cells[k - 1])
        return torch.sparse_coo_tensor(
            self.mu_index[k], values, size, check_invariants=False, is_coalesced=True
        )

    def vertex_support(self, k: int) -> Tensor:
        """Sorted (2, nnz) long tensor of cell IDs and their distinct vertex IDs."""
        if not 0 <= k <= self.dim:
            raise ValueError(f"dimension {k} outside 0..{self.dim}")
        if k == 0:
            vertices = torch.arange(self.num_cells[0], device=self.device)
            return torch.stack([vertices, vertices])
        if k == 1:
            return self.mu_index[1]
        if k not in self.vertex_index:
            cell, face = self.mu_index[k]
            entry, vertex, _ = gather_rows(self.vertex_support(k - 1), face)
            self.vertex_index[k] = vertex_pairs(cell[entry], vertex, self.num_cells[0])
        return self.vertex_index[k]

    # ---------------------------------------------------------------- batches

    def ptr(self, k: int) -> Tensor:
        """Offsets of the graphs' k-cells: graph g owns cells ptr[g], ..., ptr[g + 1] - 1."""
        bounds = torch.arange(self.num_graphs + 1, device=self.device)
        return torch.searchsorted(self.graph[k], bounds)

    @classmethod
    def disjoint_union(cls, complexes: Iterable[MuLefschetzComplex]) -> MuLefschetzComplex:
        """Batch complexes (each may itself be a batch), keeping their order.

        Runs once per batch, normally in the DataLoader workers on CPU. Offsets are
        built from host ints and added with one repeat_interleave per dimension.
        """
        complexes = list(complexes)
        if not complexes:
            raise ValueError("nothing to batch")
        d = complexes[0].dim
        if any(c.dim != d for c in complexes):
            raise ValueError("all complexes in a batch must have the same top dimension")
        device = complexes[0].device

        cells = torch.tensor([c.num_cells for c in complexes], dtype=torch.long)  # (n, d + 1)
        cell_offset = cells.cumsum(0) - cells
        graphs = torch.tensor([c.num_graphs for c in complexes], dtype=torch.long)
        graph_offset = graphs.cumsum(0) - graphs

        graph = {
            k: torch.cat([c.graph[k] for c in complexes])
            + torch.repeat_interleave(graph_offset, cells[:, k]).to(device)
            for k in range(d + 1)
        }
        def join(blocks: list[Tensor], k: int, lower: int) -> Tensor:
            nnz = torch.tensor([b.shape[1] for b in blocks], dtype=torch.long)
            shift = torch.repeat_interleave(cell_offset[:, [k, lower]].T, nnz, dim=1).to(device)
            return torch.cat(blocks, dim=1) + shift

        index, plus, minus = {}, {}, {}
        for k in range(1, d + 1):
            index[k] = join([c.mu_index[k] for c in complexes], k, k - 1)
            plus[k] = torch.cat([c.mu_plus[k] for c in complexes])
            minus[k] = torch.cat([c.mu_minus[k] for c in complexes])
        vertex_index = {k: join([c.vertex_support(k) for c in complexes], k, 0)
                        for k in range(2, d + 1) if any(k in c.vertex_index for c in complexes)}
        return cls(cells.sum(0).tolist(), index, plus, minus, graph, int(graphs.sum()), vertex_index=vertex_index)

    # ---------------------------------------------------------------- devices

    def repeat(self, copies: int) -> MuLefschetzComplex:
        """`copies` copies of this batch, copy-major. Copy s of graph b is graph s * num_graphs + b,
        and in every dimension its cells follow all cells of copy s - 1. Equal to
        disjoint_union([self] * copies), but built on the device by broadcasting, without
        synchronisation for already materialised blocks.

        Per-cell features follow with h.repeat(copies, 1) and per-graph targets with
        y.repeat(copies). Per-graph results of the copies view as (copies, num_graphs). This is
        how several matchings are drawn per complex (RLOO, notes Section 2.6).
        """
        if copies < 1:
            raise ValueError("copies must be at least 1")
        if copies == 1:
            return self
        steps = torch.arange(copies, device=self.device)
        graph = {k: (g.unsqueeze(0) + steps.unsqueeze(1) * self.num_graphs).reshape(-1) for k, g in self.graph.items()}

        def duplicate(block: Tensor, k: int, lower: int) -> Tensor:
            shift = torch.stack([steps * self.num_cells[k], steps * self.num_cells[lower]])
            return (block.unsqueeze(1) + shift.unsqueeze(2)).reshape(2, -1)

        index, plus, minus = {}, {}, {}
        for k in range(1, self.dim + 1):
            index[k] = duplicate(self.mu_index[k], k, k - 1)
            plus[k] = self.mu_plus[k].repeat(copies)
            minus[k] = self.mu_minus[k].repeat(copies)
        # Build support once on the original batch before expanding independent draws.
        vertex_index = {k: duplicate(self.vertex_support(k), k, 0) for k in range(2, self.dim + 1)}
        num_cells = [n * copies for n in self.num_cells]
        return type(self)(num_cells, index, plus, minus, graph, self.num_graphs * copies, vertex_index=vertex_index)

    def to(self, device, non_blocking: bool = False) -> MuLefschetzComplex:
        """Copy to `device`; with pinned memory and non_blocking=True the copy is asynchronous."""
        return self._apply(lambda t: t.to(device, non_blocking=non_blocking))

    def pin_memory(self) -> MuLefschetzComplex:
        """Copy into page-locked host memory. torch's DataLoader calls this on each batch
        when pin_memory=True, so that to(device, non_blocking=True) does not block."""
        return self._apply(lambda t: t.pin_memory())

    def _apply(self, fn: Callable[[Tensor], Tensor]) -> MuLefschetzComplex:
        def each(tensors: dict[int, Tensor]) -> dict[int, Tensor]:
            return {k: fn(v) for k, v in tensors.items()}

        return type(self)(
            self.num_cells,
            each(self.mu_index),
            each(self.mu_plus),
            each(self.mu_minus),
            each(self.graph),
            self.num_graphs,
            vertex_index=each(self.vertex_index),
        )

    # ------------------------------------------------------------- validation

    def validate(self) -> None:
        """Validate the sparse incidence data and the integer chain condition.

        Nonnegative counts imply mu >= abs(kappa) and mu = kappa modulo two.
        Check positive multiplicity on stored pairs, canonical indices, graph
        membership and kappa_{k+1} kappa_k = 0. This synchronises the device.
        """
        d, n = self.dim, self.num_cells
        _check(d >= 0, "num_cells is empty")
        _check(set(self.graph) == set(range(d + 1)), "graph needs one entry per dimension 0..d")
        for name in ("mu_index", "mu_plus", "mu_minus"):
            _check(
                set(getattr(self, name)) == set(range(1, d + 1)),
                f"{name} needs one entry per dimension 1..d",
            )
        for k in range(d + 1):
            g = self.graph[k]
            _check(
                g.dtype == torch.long and tuple(g.shape) == (n[k],),
                f"graph[{k}] must be a long tensor of shape ({n[k]},)",
            )
            if n[k]:
                _check(
                    int(g.min()) >= 0 and int(g.max()) < self.num_graphs,
                    f"graph[{k}]: id out of range",
                )
                _check(bool((g[1:] >= g[:-1]).all()), f"graph[{k}] must be non-decreasing")
        for k in range(1, d + 1):
            idx, p, m = self.mu_index[k], self.mu_plus[k], self.mu_minus[k]
            _check(
                idx.dtype == torch.long and idx.dim() == 2 and idx.shape[0] == 2,
                f"mu_index[{k}] must be a long tensor of shape (2, nnz)",
            )
            nnz = idx.shape[1]
            _check(
                p.dtype == torch.long
                and m.dtype == torch.long
                and tuple(p.shape) == tuple(m.shape) == (nnz,),
                f"mu_plus[{k}] and mu_minus[{k}] must be long tensors of shape ({nnz},)",
            )
            if nnz == 0:
                continue
            rows, cols = idx
            _check(int(rows.min()) >= 0 and int(rows.max()) < n[k], f"mu_index[{k}]: row out of range")
            _check(
                int(cols.min()) >= 0 and int(cols.max()) < n[k - 1],
                f"mu_index[{k}]: column out of range",
            )
            _check(bool((p >= 0).all() and (m >= 0).all()), f"mu[{k}]: negative count")
            _check(bool((p + m > 0).all()), f"mu[{k}]: stored entry with mu = 0")
            key = rows * n[k - 1] + cols
            _check(bool((key[1:] > key[:-1]).all()), f"mu_index[{k}] must be sorted, without repeats")
            _check(
                bool((self.graph[k][rows] == self.graph[k - 1][cols]).all()),
                f"mu[{k}]: incidence between cells of different graphs",
            )
        for k in range(1, d):
            _check(self._boundary_squared_is_zero(k), f"integer boundary fails: kappa_{k + 1} kappa_{k} != 0")
        for k, block in self.vertex_index.items():
            _check(2 <= k <= d, f"unexpected vertex_index dimension {k}")
            _check(block.dtype == torch.long and block.device == self.device and block.ndim == 2
                   and block.shape[0] == 2, f"vertex_index[{k}] must be a (2, nnz) long tensor on {self.device}")
            cell, vertex = block
            _check(bool(((cell >= 0) & (cell < n[k]) & (vertex >= 0) & (vertex < n[0])).all()),
                   f"vertex_index[{k}]: cell or vertex out of range")
            key = cell * n[0] + vertex
            _check(bool((key[1:] > key[:-1]).all()), f"vertex_index[{k}] must be sorted, without repeats")
            _check(bool((self.graph[k][cell] == self.graph[0][vertex]).all()),
                   f"vertex_index[{k}]: cell and vertex belong to different graphs")

    def _boundary_squared_is_zero(self, k: int) -> bool:
        """Check the chain condition for blocks k+1 and k over Z.

        Joins every entry (a, b) of block k+1 with the entries (b, c) of block k,
        which are contiguous because blocks are sorted by row, then sums the
        products kappa(a, b) kappa(b, c) per pair (a, c).
        """
        up, low = self.mu_index[k + 1], self.mu_index[k]
        counts = torch.bincount(low[0], minlength=self.num_cells[k])
        start = torch.cat([counts.new_zeros(1), counts.cumsum(0)])[up[1]]
        reps = counts[up[1]]
        total = int(reps.sum())
        if total == 0:
            return True
        arange = torch.arange(total, device=up.device)
        i = torch.repeat_interleave(torch.arange(up.shape[1], device=up.device), reps)
        j = torch.repeat_interleave(start, reps) + arange - torch.repeat_interleave(
            reps.cumsum(0) - reps, reps
        )
        key = up[0][i] * self.num_cells[k - 1] + low[1][j]
        _, group = torch.unique(key, return_inverse=True)
        sums = torch.zeros(int(group.max()) + 1, dtype=torch.long, device=up.device)
        sums.index_add_(0, group, self.kappa(k + 1)[i] * self.kappa(k)[j])
        return bool((sums == 0).all())


def gather_rows(index: Tensor, rows: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Gather row-sorted COO entries, returning (index into rows, column, row lengths)."""
    start = torch.searchsorted(index[0], rows)
    lengths = torch.searchsorted(index[0], rows, right=True) - start
    which = torch.arange(rows.numel(), device=rows.device).repeat_interleave(lengths)
    entry = torch.arange(which.numel(), device=rows.device) + (start - (lengths.cumsum(0) - lengths))[which]
    return which, index[1, entry], lengths


def vertex_pairs(cell: Tensor, vertex: Tensor, num_vertices: int) -> Tensor:
    """Canonical Boolean COO of a cell-to-vertex relation."""
    stride = max(1, num_vertices)
    key = torch.unique(cell * stride + vertex)
    return torch.stack([key // stride, key % stride])


def coalesce_mu(
    index: Tensor, plus: Tensor, minus: Tensor, num_cols: int
) -> tuple[Tensor, Tensor, Tensor]:
    """Canonical form of one block: sort by (row, col), sum repeated pairs, drop mu = 0.

    For building blocks from unsorted data (input conversion, transport).
    num_cols is the number of (k-1)-cells. The output size depends on the data,
    so this synchronises once with the device.
    """
    if index.shape[1] == 0:
        return index, plus, minus
    key, perm = torch.sort(index[0] * num_cols + index[1])
    unique, inverse = torch.unique_consecutive(key, return_inverse=True)
    p = torch.zeros(len(unique), dtype=plus.dtype, device=plus.device).index_add_(0, inverse, plus[perm])
    m = torch.zeros(len(unique), dtype=minus.dtype, device=minus.device).index_add_(0, inverse, minus[perm])
    keep = p + m > 0
    unique, p, m = unique[keep], p[keep], m[keep]
    return torch.stack([unique // num_cols, unique % num_cols]), p, m


def _check(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)
