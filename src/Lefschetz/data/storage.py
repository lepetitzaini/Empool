"""Flat, CPU-resident stores and vectorised batching for all adapters."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Optional

import torch
from torch import Tensor

from ..MuLefschetzComplex import MuLefschetzComplex


@dataclass
class DatasetInfo:
    """What the model and the training loop need to know about a dataset.

    in_channels: CellEmbedding spec per dimension (0, a float width, or vocabulary sizes).
    task: "regression", "binary", "multilabel" or "multiclass".
    loss: "l1", "mse", "bce" or "ce".  metric: "mae", "rocauc", "ap", "accuracy", "balanced_accuracy" or "betti_accuracy".
    """

    name: str
    dim: int
    in_channels: list
    out_channels: int
    task: str
    loss: str
    metric: str
    higher_is_better: bool
    classes: list = field(default_factory=list)
    options: dict = field(default_factory=dict)


class Batch:
    """complex: the batched MuLefschetzComplex; x: per-dimension inputs (None where there are none);
    y: (num_graphs, targets); ids: graph ids; pos: optional vertex positions, separate from model inputs."""

    __slots__ = ("complex", "x", "y", "ids", "pos")

    def __init__(self, complex: MuLefschetzComplex, x: list[Optional[Tensor]], y: Tensor, ids: Tensor,
                 pos: Optional[Tensor] = None) -> None:
        self.pos = pos
        self.complex, self.x, self.y, self.ids = complex, x, y, ids

    def to(self, device, non_blocking: bool = False) -> Batch:
        move = lambda t: None if t is None else t.to(device, non_blocking=non_blocking)  # noqa: E731
        return Batch(self.complex.to(device, non_blocking), [move(t) for t in self.x],
                     move(self.y), self.ids, move(self.pos))

    def pin_memory(self) -> Batch:
        """Called by the DataLoader (pin_memory=True), so that to(device, non_blocking=True) overlaps."""
        pin = lambda t: None if t is None else t.pin_memory()  # noqa: E731
        return Batch(self.complex.pin_memory(), [pin(t) for t in self.x], pin(self.y), self.ids, pin(self.pos))

    def __len__(self) -> int:
        return self.complex.num_graphs

    def __repr__(self) -> str:
        return f"Batch({self.complex!r}, y={tuple(self.y.shape)})"


class ComplexStore:
    """Many single complexes with inputs and targets, stored flat.

    num_cells: (G, d + 1). Block k: mu_index[k] (2, nnz) local indices (int16, or int32 for complexes
    with 2^15 cells or more in a dimension), mu_plus[k] and mu_minus[k] (int8), inc_ptr[k] (G + 1,)
    offsets. Inputs x[k]: (total k-cells, width) in a compact
    dtype, or None. Targets y: (G, targets). Materialised higher-cell vertex
    supports use the same local COO layout and their own per-graph offsets.
    Raw input caches may omit them and derive support from the incidence blocks.
    """

    def __init__(self, num_cells: Tensor, mu_index: dict, mu_plus: dict, mu_minus: dict, inc_ptr: dict,
                 x: list[Optional[Tensor]], y: Tensor, vertex_index: Optional[dict] = None,
                 vertex_ptr: Optional[dict] = None, pos: Optional[Tensor] = None) -> None:
        self.pos = pos
        self.num_cells, self.mu_index, self.mu_plus, self.mu_minus = num_cells, mu_index, mu_plus, mu_minus
        self.inc_ptr, self.x, self.y = inc_ptr, x, y
        self.vertex_index = {} if vertex_index is None else vertex_index
        self.vertex_ptr = {} if vertex_ptr is None else vertex_ptr
        zero = torch.zeros(1, 1, dtype=torch.long)
        self.cell_ptr = torch.cat([zero.expand(1, num_cells.shape[1]), num_cells.cumsum(0)])  # (G + 1, d + 1)

    def __setstate__(self, state: dict) -> None:
        """Also accept whole stores pickled before sparse supports were added."""
        self.vertex_index, self.vertex_ptr, self.pos = {}, {}, None
        vars(self).update(state)

    @property
    def dim(self) -> int:
        return self.num_cells.shape[1] - 1

    def __len__(self) -> int:
        return self.num_cells.shape[0]

    @classmethod
    def build(cls, complexes: Sequence[MuLefschetzComplex], x: Sequence[Sequence[Optional[Tensor]]],
              y: Tensor) -> ComplexStore:
        """From single complexes (all of the same top dimension), their inputs x[i][k], and targets y."""
        if not complexes:
            raise ValueError("no complexes")
        d = complexes[0].dim
        if any(c.dim != d or c.num_graphs != 1 for c in complexes):
            raise ValueError("expected single complexes of the same top dimension")
        num_cells = torch.tensor([c.num_cells for c in complexes], dtype=torch.long)
        index, plus, minus, ptr = {}, {}, {}, {}
        for k in range(1, d + 1):
            nnz = torch.tensor([c.mu_index[k].shape[1] for c in complexes], dtype=torch.long)
            ptr[k] = _offsets(nnz)
            index[k] = _index_dtype(torch.cat([c.mu_index[k] for c in complexes], 1))
            p = torch.cat([c.mu_plus[k] for c in complexes])
            m = torch.cat([c.mu_minus[k] for c in complexes])
            if p.numel() and max(int(p.max()), int(m.max())) > 127:
                raise ValueError("multiplicities above 127 do not fit the int8 store")
            plus[k], minus[k] = p.to(torch.int8), m.to(torch.int8)
        feats: list[Optional[Tensor]] = []
        for k in range(d + 1):
            parts = [item[k] for item in x]
            if all(t is None for t in parts):
                feats.append(None)
                continue
            if any(t is None for t in parts):
                raise ValueError(f"inputs of dimension {k} are missing for some complexes")
            feats.append(_compact(torch.cat([t if t.dim() == 2 else t.unsqueeze(1) for t in parts])))
        vertex_index, vertex_ptr = {}, {}
        for k in sorted({k for c in complexes for k in c.vertex_index}):
            blocks = [c.vertex_support(k) for c in complexes]
            vertex_index[k] = _index_dtype(torch.cat(blocks, dim=1))
            vertex_ptr[k] = _offsets(torch.tensor([b.shape[1] for b in blocks], dtype=torch.long))
        return cls(num_cells, index, plus, minus, ptr, feats, y, vertex_index, vertex_ptr)

    def batch(self, ids: Sequence[int] | Tensor) -> Batch:
        """The batch of the graphs `ids`, in that order."""
        ids = torch.as_tensor(ids, dtype=torch.long)
        B, d = ids.shape[0], self.dim
        cells = self.num_cells[ids]  # (B, d + 1)
        totals = cells.sum(0).tolist()
        start = cells.cumsum(0) - cells  # each graph's first cell in the batch
        graph = {k: torch.repeat_interleave(torch.arange(B), cells[:, k], output_size=totals[k]) for k in range(d + 1)}

        def gather(block: Tensor, ptr: Tensor, k: int, lower: int) -> tuple[Tensor, Tensor]:
            sel, count = _ranges(ptr, ids)
            shift = torch.repeat_interleave(start[:, [k, lower]].T, count, dim=1, output_size=sel.numel())
            return block[:, sel].long() + shift, sel

        index, plus, minus = {}, {}, {}
        for k in range(1, d + 1):
            index[k], sel = gather(self.mu_index[k], self.inc_ptr[k], k, k - 1)
            plus[k] = self.mu_plus[k][sel].long()
            minus[k] = self.mu_minus[k][sel].long()
        x = []
        for k in range(d + 1):
            if self.x[k] is None:
                x.append(None)
                continue
            t = self.x[k][_ranges(self.cell_ptr[:, k], ids)[0]]
            x.append(t.float() if t.is_floating_point() else t.long())
        vertex_index = {k: gather(block, self.vertex_ptr[k], k, 0)[0] for k, block in self.vertex_index.items()}
        cx = MuLefschetzComplex(totals, index, plus, minus, graph, B, vertex_index=vertex_index)
        pos = None if self.pos is None else self.pos[_ranges(self.cell_ptr[:, 0], ids)[0]]
        return Batch(cx, x, self.y[ids], ids, pos)

    def state(self) -> dict:
        state = {"num_cells": self.num_cells, "mu_index": self.mu_index, "mu_plus": self.mu_plus,
                 "mu_minus": self.mu_minus, "inc_ptr": self.inc_ptr, "x": self.x, "y": self.y}
        if self.pos is not None:
            state["pos"] = self.pos
        if self.vertex_index:
            state.update(vertex_index=self.vertex_index, vertex_ptr=self.vertex_ptr)
        return state

    @classmethod
    def from_state(cls, state: dict) -> ComplexStore:
        return cls(**state)

    @classmethod
    def concat(cls, stores: Sequence[ComplexStore]) -> ComplexStore:
        """Graphs of the stores one after the other (same dimension and input widths)."""
        d = stores[0].dim
        index, plus, minus, ptr = {}, {}, {}, {}
        for k in range(1, d + 1):
            index[k] = _index_dtype(torch.cat([s.mu_index[k].long() for s in stores], 1))
            plus[k] = torch.cat([s.mu_plus[k] for s in stores])
            minus[k] = torch.cat([s.mu_minus[k] for s in stores])
            nnz = torch.cat([s.inc_ptr[k].diff() for s in stores])
            ptr[k] = _offsets(nnz)
        vertex_index, vertex_ptr = {}, {}
        for k in sorted({k for s in stores for k in s.vertex_index}):
            parts = [s._local_vertex_support(k) for s in stores]
            vertex_index[k] = _index_dtype(torch.cat([block for block, _ in parts], dim=1))
            vertex_ptr[k] = _offsets(torch.cat([nnz for _, nnz in parts]))
        x = [None if stores[0].x[k] is None else _compact(torch.cat([s.x[k] for s in stores])) for k in range(d + 1)]
        if any((s.pos is None) != (stores[0].pos is None) for s in stores):
            raise ValueError("cannot concatenate stores with and without vertex positions")
        pos = None if stores[0].pos is None else torch.cat([s.pos for s in stores])
        return cls(torch.cat([s.num_cells for s in stores]), index, plus, minus, ptr, x,
                   torch.cat([s.y for s in stores]), vertex_index, vertex_ptr, pos)

    def _local_vertex_support(self, k: int) -> tuple[Tensor, Tensor]:
        """Local support and per-graph lengths for concatenation with an explicitly supported store."""
        if k in self.vertex_index:
            return self.vertex_index[k], self.vertex_ptr[k].diff()
        # Derive a missing raw block in bounded batches, then undo the batch offsets.
        blocks, sizes = [], []
        for first in range(0, len(self), 256):
            ids = torch.arange(first, min(first + 256, len(self)))
            cx = self.batch(ids).complex
            cell, vertex = cx.vertex_support(k)
            graph = cx.graph[k][cell]
            start = self.cell_ptr[ids] - self.cell_ptr[first]
            blocks.append(_index_dtype(torch.stack([cell - start[graph, k], vertex - start[graph, 0]])))
            sizes.append(torch.bincount(graph, minlength=len(ids)))
        if not blocks:
            return self.mu_index[k][:, :0], self.num_cells[:, k]
        return torch.cat(blocks, dim=1), torch.cat(sizes)


@dataclass
class Data:
    """store: all graphs; splits: {"train", "val", "test", ...: graph ids}; info: DatasetInfo."""

    store: ComplexStore
    splits: dict[str, Tensor]
    info: DatasetInfo
    split_sha256: str | None = None

    def __repr__(self) -> str:
        sizes = {k: len(v) for k, v in self.splits.items()}
        mean = (self.store.num_cells.float().mean(0) * 10).round().div(10).tolist()
        return f"Data({self.info.name}: {len(self.store)} complexes, splits {sizes}, mean cells per dimension {mean})"


class _Batches(torch.utils.data.Dataset):
    def __init__(self, store: ComplexStore) -> None:
        self.store = store

    def __len__(self) -> int:
        return len(self.store)

    def __getitem__(self, ids) -> Batch:
        return self.store.batch(ids)


def loader(data: Data, split: str, batch_size: int, shuffle: bool = False, drop_last: bool = False,
           num_workers: int = 0, pin_memory: bool = False, seed: Optional[int] = None) -> torch.utils.data.DataLoader:
    """A DataLoader of Batches over one split. Batches are built whole (batch_size=None + a BatchSampler)."""
    ids = data.splits[split].tolist()
    if shuffle:
        generator = None if seed is None else torch.Generator().manual_seed(seed)
        sampler = torch.utils.data.SubsetRandomSampler(ids, generator=generator)
    else:
        sampler = ids
    batches = torch.utils.data.BatchSampler(sampler, batch_size, drop_last)
    return torch.utils.data.DataLoader(_Batches(data.store), batch_size=None, sampler=batches, num_workers=num_workers,
                                       pin_memory=pin_memory, persistent_workers=num_workers > 0)


def _offsets(lengths: Tensor) -> Tensor:
    return torch.cat([lengths.new_zeros(1), lengths.cumsum(0)])


def _ranges(ptr: Tensor, ids: Tensor) -> tuple[Tensor, Tensor]:
    """Concatenation of the index ranges [ptr[i], ptr[i + 1]) over i in ids, and their lengths."""
    start = ptr[ids]
    count = ptr[ids + 1] - start
    total = int(count.sum())
    base = torch.repeat_interleave(start - (count.cumsum(0) - count), count, output_size=total)
    return base + torch.arange(total), count


def _index_dtype(index: Tensor) -> Tensor:
    """Local cell indices as int16 when they fit, int32 otherwise."""
    if index.numel() == 0 or int(index.max()) < 2**15:
        return index.to(torch.int16)
    return index.to(torch.int32)


def _compact(t: Tensor) -> Tensor:
    """Integers in the smallest dtype that holds them; floats as float32."""
    if t.is_floating_point():
        return t.float()
    if t.numel() == 0:
        return t.to(torch.uint8)
    lo, hi = int(t.min()), int(t.max())
    for dtype in (torch.uint8, torch.int16, torch.int32):
        info = torch.iinfo(dtype)
        if info.min <= lo and hi <= info.max:
            return t.to(dtype)
    return t.long()


def _pack(cx: MuLefschetzComplex, x: Sequence[Optional[Tensor]]) -> tuple:
    """A single complex and its inputs as numpy arrays: worker processes return these, since
    returning many small tensors through shared memory runs out of file descriptors."""
    blocks = [(cx.mu_index[k].numpy(), cx.mu_plus[k].numpy(), cx.mu_minus[k].numpy()) for k in range(1, cx.dim + 1)]
    item = (cx.num_cells, blocks, [None if t is None else t.numpy() for t in x])
    if cx.vertex_index:
        return (*item, {k: v.numpy() for k, v in cx.vertex_index.items()})
    return item


def _unpack_all(packed: list) -> tuple[list[MuLefschetzComplex], list[list[Optional[Tensor]]]]:
    complexes, inputs = [], []
    for num_cells, blocks, x, *support in packed:
        index = {k + 1: torch.from_numpy(b[0]) for k, b in enumerate(blocks)}
        plus = {k + 1: torch.from_numpy(b[1]) for k, b in enumerate(blocks)}
        minus = {k + 1: torch.from_numpy(b[2]) for k, b in enumerate(blocks)}
        vertex_index = {k: torch.from_numpy(v) for k, v in support[0].items()} if support else {}
        complexes.append(MuLefschetzComplex(num_cells, index, plus, minus, vertex_index=vertex_index))
        inputs.append([None if t is None else torch.from_numpy(t) for t in x])
    return complexes, inputs


def _map(fn: Callable, jobs: list, workers: int) -> list:
    if workers <= 0:
        return [fn(j) for j in jobs]
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(fn, jobs, chunksize=max(1, len(jobs) // (workers * 16))))
