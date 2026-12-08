"""Benchmarks as Lefschetz complexes: convert once, cache, batch fast (notes, Section 2.1).

    data = load("zinc", root="data")                       # Data(store, splits, info)
    for batch in loader(data, "train", batch_size=128, shuffle=True):
        batch = batch.to(device, non_blocking=True)
        out = model(batch.complex, batch.x, copies=4)

Datasets (standard splits, so that baselines run on identical data):
  zinc, zinc-full             PyG ZINC (12k subset / 250k), ring lifting; regression, MAE.
  molhiv                      OGB ogbg-molhiv, scaffold split, ring lifting; binary, ROC-AUC.
  peptides-func, -struct      PyG LRGBDataset, ring lifting; multilabel AP / regression MAE.
  mantra-2, mantra-3          MANTRA surfaces / 3-manifolds (GitHub release), simplicial, no lifting;
                              task = orientability (binary), betti (regression, as MANTRA: MSE, rounded)
                              or name (multiclass); stratified 60/20/20 split from split_seed.
Ring sizes default to the CWN / CIN++ settings (ZINC 18, MolHIV 6, Peptides 8), so that comparisons
with them use the same complexes; pass max_ring to change it.

Inputs per dimension (CellEmbedding specs in info.in_channels): molecules carry the atom features
(categorical), the bond features (categorical) and the ring size (categorical). MANTRA has no
features: "none" gives every cell a learned constant per dimension, "degree" gives log(1 + number of
faces) and log(1 + number of cofaces).

Storage: one flat store per dataset (all splits), as PyG's InMemoryDataset: concatenated local
incidences, cells and features with per-graph offsets, in compact dtypes. A batch is built from a
list of graph ids by a few vectorised gathers, never from per-graph Python objects.

Compute nodes may have no internet: run load() once on a machine that has (lab PC, login node),
then copy root/ over. The processed cache is root/processed/<name>-<options>.pt.
"""
from __future__ import annotations

import contextlib
import gzip
import json
import os
import time
import urllib.request
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np
import torch
from torch import Tensor

from .Lifting import barycentric_subdivision, ring_complex, simplicial_complex
from .MuLefschetzComplex import MuLefschetzComplex

CONVERTER_VERSION = 1  # bump when a conversion changes: invalidates the caches
RING_DEFAULTS = {"zinc": 18, "zinc-full": 18, "molhiv": 6, "peptides-func": 8, "peptides-struct": 8}
MANTRA_URL = "https://github.com/aidos-lab/MANTRA/releases/{}/{}_manifolds.json.gz"


@dataclass
class DatasetInfo:
    """What the model and the training loop need to know about a dataset.

    in_channels: CellEmbedding spec per dimension (0, a float width, or vocabulary sizes).
    task: "regression", "binary", "multilabel" or "multiclass".
    loss: "l1", "mse", "bce" or "ce".  metric: "mae", "rocauc", "ap", "accuracy" or "betti_accuracy".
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
    y: (num_graphs, targets); ids: the graphs' ids in the store."""

    __slots__ = ("complex", "x", "y", "ids")

    def __init__(self, complex: MuLefschetzComplex, x: list[Optional[Tensor]], y: Tensor, ids: Tensor) -> None:
        self.complex, self.x, self.y, self.ids = complex, x, y, ids

    def to(self, device, non_blocking: bool = False) -> Batch:
        move = lambda t: None if t is None else t.to(device, non_blocking=non_blocking)  # noqa: E731
        return Batch(self.complex.to(device, non_blocking), [move(t) for t in self.x], move(self.y), self.ids)

    def pin_memory(self) -> Batch:
        """Called by the DataLoader (pin_memory=True), so that to(device, non_blocking=True) overlaps."""
        pin = lambda t: None if t is None else t.pin_memory()  # noqa: E731
        return Batch(self.complex.pin_memory(), [pin(t) for t in self.x], pin(self.y), self.ids)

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
                 vertex_ptr: Optional[dict] = None) -> None:
        self.num_cells, self.mu_index, self.mu_plus, self.mu_minus = num_cells, mu_index, mu_plus, mu_minus
        self.inc_ptr, self.x, self.y = inc_ptr, x, y
        self.vertex_index = {} if vertex_index is None else vertex_index
        self.vertex_ptr = {} if vertex_ptr is None else vertex_ptr
        zero = torch.zeros(1, 1, dtype=torch.long)
        self.cell_ptr = torch.cat([zero.expand(1, num_cells.shape[1]), num_cells.cumsum(0)])  # (G + 1, d + 1)

    def __setstate__(self, state: dict) -> None:
        """Also accept whole stores pickled before sparse supports were added."""
        self.vertex_index, self.vertex_ptr = {}, {}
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
        return Batch(cx, x, self.y[ids], ids)

    def state(self) -> dict:
        state = {"num_cells": self.num_cells, "mu_index": self.mu_index, "mu_plus": self.mu_plus,
                 "mu_minus": self.mu_minus, "inc_ptr": self.inc_ptr, "x": self.x, "y": self.y}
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
        return cls(torch.cat([s.num_cells for s in stores]), index, plus, minus, ptr, x,
                   torch.cat([s.y for s in stores]), vertex_index, vertex_ptr)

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


# ------------------------------------------------------------------------- loading


def load(name: str, root: str = "data", max_ring: Optional[int] = None, task: Optional[str] = None,
         features: str = "none", split_seed: int = 0, subdivide_test: bool = False, min_class: int = 50,
         verify: int = 1000, workers: int = 0, force: bool = False, version: str = "latest") -> Data:
    """Load a dataset as Lefschetz complexes, converting and caching it on first use.

    max_ring: ring lifting bound for molecules (default: RING_DEFAULTS).
    task, features, split_seed, subdivide_test, min_class, version: MANTRA only. subdivide_test adds
        a split "test_sd": the test complexes after one barycentric subdivision (MANTRA's experiment).
        Names with fewer than min_class triangulations form the class "other".
    verify: check the homology of this many converted complexes against the labels (MANTRA; all: -1).
    workers: processes for the conversion (0: this process).
    """
    name = name.lower()
    if name in RING_DEFAULTS:
        options = {"max_ring": max_ring or RING_DEFAULTS[name]}
    elif name in ("mantra-2", "mantra-3"):
        if task not in ("orientability", "betti", "name"):
            raise ValueError("MANTRA needs task = 'orientability', 'betti' or 'name'")
        if features not in ("none", "degree"):
            raise ValueError(f"unknown MANTRA features {features!r}")
        options = {"task": task, "features": features, "split_seed": split_seed,
                   "subdivide_test": bool(subdivide_test), "min_class": min_class, "version": version}
    else:
        raise ValueError(f"unknown dataset {name!r}")
    tag = "-".join(f"{k}={v}" for k, v in sorted(options.items()))
    path = os.path.join(root, "processed", f"{name}-{tag}-v{CONVERTER_VERSION}.pt")
    if os.path.exists(path) and not force:
        saved = torch.load(path, weights_only=False)  # our own file
        return Data(ComplexStore.from_state(saved["store"]), saved["splits"], DatasetInfo(**saved["info"]))
    start = time.time()
    if name in RING_DEFAULTS:
        data = _molecules(name, root, options["max_ring"], workers)
    else:
        data = _mantra(int(name[-1]), root, workers=workers, verify=verify, **options)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"store": data.store.state(), "splits": data.splits, "info": asdict(data.info)}, path)
    print(f"{name}: converted {len(data.store)} complexes in {time.time() - start:.0f}s -> {path}")
    return data


# ------------------------------------------------------------------------- molecules


def molecule(num_nodes: int, edge_index: Tensor, x: Tensor, edge_attr: Optional[Tensor],
             max_ring: Optional[int]) -> tuple[MuLefschetzComplex, list[Optional[Tensor]]]:
    """A molecular graph in PyG form (directed edge_index with both directions) as its ring complex.

    1-cells are the distinct undirected bonds, ordered by (min end, max end), each with the
    attributes of its first occurrence; self-loops are dropped. Inputs: x for atoms, edge_attr for
    bonds, ring size - 3 for rings.
    """
    lo, hi = edge_index.min(0).values, edge_index.max(0).values
    keep = (lo != hi).nonzero().squeeze(1)
    key = lo[keep] * num_nodes + hi[keep]
    unique, inverse = torch.unique(key, return_inverse=True)
    first = torch.full((unique.shape[0],), key.shape[0], dtype=torch.long)
    first = first.scatter_reduce(0, inverse, torch.arange(key.shape[0]), "amin")
    edges = torch.stack([unique // num_nodes, unique % num_nodes], 1)
    cx, rings = ring_complex(num_nodes, edges.numpy(), max_ring)
    bond = None
    if edge_attr is not None:
        attr = edge_attr if edge_attr.dim() == 2 else edge_attr.unsqueeze(1)
        bond = attr[keep][first]
    size = torch.tensor([len(r) - 3 for r in rings], dtype=torch.long).reshape(-1, 1)
    return cx, [x if x.dim() == 2 else x.unsqueeze(1), bond, size]


def _molecule_item(args):
    num_nodes, edge_index, x, edge_attr, y, max_ring = args
    cx, feats = molecule(num_nodes, edge_index, x, edge_attr, max_ring)
    return _pack(cx, feats), y.numpy()


def _molecules(name: str, root: str, max_ring: int, workers: int) -> Data:
    graphs, splits = [], {}
    if name in ("zinc", "zinc-full"):
        from torch_geometric.datasets import ZINC

        for split in ("train", "val", "test"):
            part = ZINC(os.path.join(root, "zinc"), subset=name == "zinc", split=split)
            splits[split] = torch.arange(len(graphs), len(graphs) + len(part))
            graphs += [part[i] for i in range(len(part))]
        y = lambda g: g.y.reshape(1, -1).float()  # noqa: E731
        info = DatasetInfo(name, 2, [], 1, "regression", "l1", "mae", False)
        atom, bond = [28], [4]
    elif name == "molhiv":
        from ogb.graphproppred import PygGraphPropPredDataset
        from ogb.utils.features import get_atom_feature_dims, get_bond_feature_dims

        with _trusted_torch_load():
            ds = PygGraphPropPredDataset("ogbg-molhiv", root=root)
            idx = ds.get_idx_split()
        graphs = [ds[i] for i in range(len(ds))]
        splits = {"train": idx["train"], "val": idx["valid"], "test": idx["test"]}
        y = lambda g: g.y.reshape(1, -1).float()  # noqa: E731
        info = DatasetInfo(name, 2, [], 1, "binary", "bce", "rocauc", True)
        atom, bond = get_atom_feature_dims(), get_bond_feature_dims()
    else:  # peptides-func, peptides-struct
        from ogb.utils.features import get_atom_feature_dims, get_bond_feature_dims
        from torch_geometric.datasets import LRGBDataset

        lrgb = "Peptides-func" if name == "peptides-func" else "Peptides-struct"
        for split in ("train", "val", "test"):
            part = LRGBDataset(os.path.join(root, "lrgb"), name=lrgb, split=split)
            splits[split] = torch.arange(len(graphs), len(graphs) + len(part))
            graphs += [part[i] for i in range(len(part))]
        y = lambda g: g.y.reshape(1, -1).float()  # noqa: E731
        width = graphs[0].y.numel()
        info = (DatasetInfo(name, 2, [], width, "multilabel", "bce", "ap", True) if name == "peptides-func"
                else DatasetInfo(name, 2, [], width, "regression", "l1", "mae", False))
        atom, bond = get_atom_feature_dims(), get_bond_feature_dims()

    jobs = [(g.num_nodes, g.edge_index, g.x, g.edge_attr, y(g), max_ring) for g in graphs]
    items = _map(_molecule_item, jobs, workers)
    store = ComplexStore.build(*_unpack_all([packed for packed, _ in items]),
                               torch.from_numpy(np.concatenate([t for _, t in items])))
    # vocabularies: the fixed OGB / ZINC ones, widened if the data has more values
    seen = [None if t is None or t.numel() == 0 else (t.long().amax(0) + 1).tolist() for t in store.x]
    if len(seen[0]) != len(atom) or (seen[1] is not None and len(seen[1]) != len(bond)):
        raise ValueError(f"expected {len(atom)} atom and {len(bond)} bond feature columns")
    atom = [max(a, s) for a, s in zip(atom, seen[0])]
    bond = 0 if store.x[1] is None else [max(b, s) for b, s in zip(bond, seen[1] or bond)]
    info.in_channels = [atom, bond, [max(max_ring - 2, (seen[2] or [1])[0])]]
    info.options = {"max_ring": max_ring}
    return Data(store, {k: torch.as_tensor(v, dtype=torch.long) for k, v in splits.items()}, info)


@contextlib.contextmanager
def _trusted_torch_load():
    """OGB 1.3.x calls torch.load on its own processed files without weights_only=False, which
    torch >= 2.6 refuses for PyG objects. Allow it for the duration of the call."""
    original = torch.load

    def load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original(*args, **kwargs)

    torch.load = load
    try:
        yield
    finally:
        torch.load = original


# ------------------------------------------------------------------------- MANTRA


def mantra_raw(dim: int, root: str, version: str = "latest") -> list[dict]:
    """The MANTRA triangulations of dimension 2 or 3 (downloaded once from the GitHub release)."""
    path = os.path.join(root, "mantra", version, f"{dim}_manifolds.json.gz")
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        url = MANTRA_URL.format("latest/download" if version == "latest" else f"download/{version}", dim)
        print(f"downloading {url}")
        urllib.request.urlretrieve(url, path + ".part")
        os.replace(path + ".part", path)
    with gzip.open(path, "rt") as f:
        return json.load(f)


def parse_torsion(text: str) -> list[int]:
    """MANTRA's torsion strings ('', 'Z_2', 'Z_3', 'Z_2^2', '2 * Z_2', ...) as orders, sorted."""
    out = []
    for part in text.replace(" ", "").split("+") if text else []:
        mult = 1
        if "*" in part:
            mult, part = part.split("*")
            mult = int(mult)
        power = 1
        if "^" in part:
            part, power = part.split("^")
            power = int(power)
        out += [int(part.split("_")[1])] * (mult * power)
    return sorted(out)


def _mantra_item(args):
    triangulation, dim, features, subdivide = args
    top = np.asarray(triangulation, dtype=np.int64) - 1
    if subdivide:
        top = barycentric_subdivision(top)
    cx, _ = simplicial_complex(top, dim=dim)
    x: list[Optional[Tensor]] = [None] * (dim + 1)
    if features == "degree":
        for k in range(dim + 1):
            faces = torch.zeros(cx.num_cells[k])
            cofaces = torch.zeros(cx.num_cells[k])
            if k >= 1:
                faces.index_add_(0, cx.mu_index[k][0], cx.mu_abs(k).float())
            if k < dim:
                cofaces.index_add_(0, cx.mu_index[k + 1][1], cx.mu_abs(k + 1).float())
            x[k] = torch.stack([faces, cofaces], 1).log1p()
    return _pack(cx, x)


def _mantra(dim: int, root: str, task: str, features: str, split_seed: int, subdivide_test: bool,
            min_class: int, version: str, verify: int, workers: int) -> Data:
    raw = mantra_raw(dim, root, version)
    classes: list[str] = []
    if task == "orientability":
        y = torch.tensor([[float(e["betti_numbers"][dim])] for e in raw])  # orientable iff beta_d = 1
        strata = [int(e["betti_numbers"][dim]) for e in raw]
        info = DatasetInfo(f"mantra-{dim}", dim, [], 1, "binary", "bce", "rocauc", True)
    elif task == "betti":
        y = torch.tensor([e["betti_numbers"] for e in raw], dtype=torch.float)
        strata = [tuple(e["betti_numbers"]) for e in raw]
        info = DatasetInfo(f"mantra-{dim}", dim, [], dim + 1, "regression", "mse", "betti_accuracy", True)
    else:
        counts = Counter(e["name"] for e in raw)
        classes = sorted(n for n, c in counts.items() if c >= min_class)
        if len(classes) < len(counts):
            classes.append("other")
        label = {n: classes.index(n) if n in classes else len(classes) - 1 for n in counts}
        y = torch.tensor([[label[e["name"]]] for e in raw], dtype=torch.long)
        strata = [label[e["name"]] for e in raw]
        info = DatasetInfo(f"mantra-{dim}", dim, [], len(classes), "multiclass", "ce", "accuracy", True, classes)
    info.in_channels = [0 if features == "none" else 2] * (dim + 1)
    info.options = {"task": task, "features": features, "split_seed": split_seed, "version": version}

    complexes, x = _unpack_all(_map(_mantra_item, [(e["triangulation"], dim, features, False) for e in raw], workers))
    if verify:
        _verify_mantra(raw, complexes, verify, split_seed)
    store = ComplexStore.build(complexes, x, y)
    splits = _stratified(strata, (0.6, 0.2, 0.2), split_seed)
    if subdivide_test:
        test = splits["test"].tolist()
        sd = _unpack_all(_map(_mantra_item, [(raw[i]["triangulation"], dim, features, True) for i in test], workers))
        extra = ComplexStore.build(*sd, y[test])
        splits["test_sd"] = torch.arange(len(store), len(store) + len(extra))
        store = ComplexStore.concat([store, extra])
    return Data(store, splits, info)


def _verify_mantra(raw: list[dict], complexes: list[MuLefschetzComplex], count: int, seed: int) -> None:
    """Betti numbers over Q and Z_2-torsion of converted complexes against MANTRA's integral labels."""
    from .Homology import betti_numbers, torsion_counts

    picked = range(len(raw)) if count < 0 else np.random.default_rng(seed).permutation(len(raw))[:count]
    for i in picked:
        e, cx = raw[i], complexes[i]
        torsion = [parse_torsion(t) for t in e["torsion_coefficients"]]
        if betti_numbers(cx) != e["betti_numbers"] or \
                torsion_counts(cx, 2) != [sum(t % 2 == 0 for t in tor) for tor in torsion]:
            raise AssertionError(f"homology of {e['id']} does not match its labels")


def _stratified(strata: Sequence, fractions: tuple[float, ...], seed: int) -> dict[str, Tensor]:
    """Split ids into train/val/test, each stratum in the given proportions (rounded), from a seed."""
    rng = np.random.default_rng(seed)
    groups: dict = {}
    for i, s in enumerate(strata):
        groups.setdefault(s, []).append(i)
    out: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    for s in sorted(groups, key=str):
        ids = rng.permutation(groups[s])
        n_train = int(round(fractions[0] * len(ids)))
        n_val = int(round((fractions[0] + fractions[1]) * len(ids))) - n_train
        out["train"] += ids[:n_train].tolist()
        out["val"] += ids[n_train:n_train + n_val].tolist()
        out["test"] += ids[n_train + n_val:].tolist()
    return {k: torch.tensor(sorted(v), dtype=torch.long) for k, v in out.items()}


# ------------------------------------------------------------------------- helpers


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
