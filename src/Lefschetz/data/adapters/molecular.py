"""PyG and OGB molecules with official indices in source order."""
import contextlib
import os
from typing import Optional

import torch
from torch import Tensor

from ...Lifting import graph_complex, ring_complex
from ...MuLefschetzComplex import MuLefschetzComplex
from ..storage import ComplexStore, Data, DatasetInfo, _map, _pack, _unpack_all


def molecule(num_nodes: int, edge_index: Tensor, x: Tensor, edge_attr: Optional[Tensor],
             max_ring: Optional[int], *, lifting: str = "ring") -> tuple[MuLefschetzComplex, list[Optional[Tensor]]]:
    """A molecular graph in PyG form (directed edge_index with both directions) as a ring or vertex-only graph input.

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
    if lifting == "graph":
        return graph_complex(num_nodes, edges), [x if x.dim() == 2 else x.unsqueeze(1), None]
    if lifting != "ring":
        raise ValueError(f"unknown molecular lifting {lifting!r}")
    cx, rings = ring_complex(num_nodes, edges.numpy(), max_ring)
    bond = None
    if edge_attr is not None:
        attr = edge_attr if edge_attr.dim() == 2 else edge_attr.unsqueeze(1)
        bond = attr[keep][first]
    size = torch.tensor([len(r) - 3 for r in rings], dtype=torch.long).reshape(-1, 1)
    return cx, [x if x.dim() == 2 else x.unsqueeze(1), bond, size]


def _molecule_item(args):
    num_nodes, edge_index, x, edge_attr, max_ring, lifting = args
    attr = None if edge_attr is None else torch.from_numpy(edge_attr)
    cx, feats = molecule(num_nodes, torch.from_numpy(edge_index), torch.from_numpy(x), attr,
                         max_ring, lifting=lifting)
    return _pack(cx, feats)


def convert(spec, root, workers, verify) -> Data:
    name, max_ring = spec.name, spec.max_ring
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

    # Ship NumPy views in both directions. Sending thousands of tiny tensors
    # through a process pool would allocate shared-memory handles per storage.
    jobs = [(g.num_nodes, g.edge_index.numpy(), g.x.numpy(),
             g.edge_attr.numpy() if spec.lifting == "ring" and g.edge_attr is not None else None,
             max_ring, spec.lifting) for g in graphs]
    items = _map(_molecule_item, jobs, workers)
    store = ComplexStore.build(*_unpack_all(items), torch.cat([y(g) for g in graphs]))
    # vocabularies: the fixed OGB / ZINC ones, widened if the data has more values
    seen = [None if t is None or t.numel() == 0 else (t.long().amax(0) + 1).tolist() for t in store.x]
    if len(seen[0]) != len(atom) or (seen[1] is not None and len(seen[1]) != len(bond)):
        raise ValueError(f"expected {len(atom)} atom and {len(bond)} bond feature columns")
    atom = [max(a, s) for a, s in zip(atom, seen[0])]
    bond = 0 if store.x[1] is None else [max(b, s) for b, s in zip(bond, seen[1] or bond)]
    info.dim = store.dim
    if spec.lifting == "graph":
        info.in_channels = [atom, 0]
        info.options = {"lifting": "graph"}
    else:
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
