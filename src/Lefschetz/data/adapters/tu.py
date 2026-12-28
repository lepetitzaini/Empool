"""TU graph classification in original graph order. External features live on vertices only."""
from __future__ import annotations

import hashlib
import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from filelock import FileLock

from ...Lifting import graph_complex
from ..cache import atomic_path
from ..splits import partition, validate_splits
from ..storage import ComplexStore, Data, DatasetInfo, _map, _pack, _unpack_all

# Errica et al., A Fair Comparison of Graph Neural Networks for Graph Classification.
SPLIT_REVISION = "c524e97193e31195370efc2c3c344dd1d8f5c460"


@dataclass(frozen=True)
class Source:
    archive_sha256: str
    split_path: str
    split_sha256: str
    graphs: int
    features: tuple[str, ...]


SOURCES = {
    "proteins": Source(
        "2da8de15284b88edabca2888ce5444d62f364ed41159260977088c4e53d4d848",
        "CHEMICAL/PROTEINS_full",
        "785c4225474a5467427b704e424602e6a4b88ebd3463cf152d3ec82d2422cd6a",
        1113, ("native", "labels", "constant", "degree")),
    "nci1": Source(
        "10e1458f3bd9224f14e6d7627e74dcfd13e48d376d73935e7bd2900590ef1d82",
        "CHEMICAL/NCI1",
        "1c961b85422fb557edade036f614869bb996323efd21dbfa4b40ff1b80304924",
        4110, ("native", "constant", "degree")),
    "reddit-binary": Source(
        "982dc64ddade42a6365ba9c93f5080d0b9d315df0df492b57fd9fbb7e40dbe16",
        "COLLABORATIVE_1/REDDIT-BINARY",
        "d7d1f34723d9c8ca54976619c63c4c31d656db114837afb28599647503efa293",
        2000, ("constant", "degree")),
}


def _download(path: Path, url: str, expected: str) -> Path:
    def check(file):
        if hashlib.sha256(file.read_bytes()).hexdigest() != expected:
            raise ValueError(f"checksum mismatch for {path.name}")

    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(path) + ".lock"):
            if not path.exists():
                with atomic_path(path) as tmp:
                    urllib.request.urlretrieve(url, str(tmp))
                    check(tmp)
                return path
    check(path)
    return path


def _published_folds(rows, size):
    """Preserve both the outer test split and the published inner validation split."""
    if not isinstance(rows, list) or len(rows) != 10:
        raise ValueError("expected ten published folds")
    folds = []
    for row in rows:
        selection, = row["model_selection"]
        parts = {"train": selection["train"], "val": selection["validation"], "test": row["test"]}
        if any(not isinstance(v, list) or any(type(i) is not int for i in v) for v in parts.values()):
            raise ValueError("published indices must be integer lists")
        splits = {k: torch.tensor(v, dtype=torch.long) for k, v in parts.items()}
        validate_splits(splits, size)
        folds.append(splits)
    tests = torch.cat([fold["test"] for fold in folds])
    if not torch.equal(tests.sort().values, torch.arange(size)):
        raise ValueError("outer test folds must cover each graph exactly once")
    return folds


def splits(spec, y, root):
    if spec.split_protocol != "published":
        return partition(spec, y, root)
    source = SOURCES[spec.name]
    url = (f"https://raw.githubusercontent.com/diningphil/gnn-comparison/{SPLIT_REVISION}/"
           f"data_splits/{source.split_path}_splits.json")
    path = Path(root, "splits", "sources", f"{spec.name}-{SPLIT_REVISION}.json")
    raw = _download(path, url, source.split_sha256)
    return _published_folds(json.loads(raw.read_text(encoding="utf-8")), len(y))[spec.fold]


def _graphs(archive, name, features):
    """Read only the required TU members. Graph indicators preserve isolated vertices."""
    def read(key, dtype=np.int64, ndim=1):
        with archive.open(f"{name}/{name}_{key}.txt") as f:
            return np.loadtxt(f, dtype=dtype, delimiter=",", ndmin=ndim)

    _, labels = np.unique(read("graph_labels"), return_inverse=True)
    y = torch.from_numpy(labels.reshape(-1, 1)).long()
    groups = read("graph_indicator") - 1
    if (len(np.unique(labels)) != 2 or np.any(np.diff(groups) < 0)
            or not np.array_equal(np.unique(groups), np.arange(len(y)))):
        raise ValueError("invalid TU class labels or graph indicators")
    arcs = read("A", ndim=2) - 1
    if arcs.shape[1] != 2 or np.any(arcs < 0) or np.any(arcs >= len(groups)):
        raise ValueError("invalid TU edge endpoints")
    owner = groups[arcs[:, 0]]
    if np.any(owner != groups[arcs[:, 1]]):
        raise ValueError("edge crosses TU graph boundaries")
    if np.any(np.diff(owner) < 0):
        order = np.argsort(owner, kind="stable")
        arcs, owner = arcs[order], owner[order]

    x = None
    if features in ("native", "labels"):
        vocabulary, ids = np.unique(read("node_labels"), return_inverse=True)
        x = np.eye(len(vocabulary), dtype=np.float32)[ids]
        if features == "native" and name == "PROTEINS":
            x = np.column_stack((read("node_attributes", np.float32, 2), x))
        if len(x) != len(groups) or not np.isfinite(x).all():
            raise ValueError("invalid TU vertex features")

    offsets = np.searchsorted(groups, np.arange(len(y) + 1))
    ptr = np.searchsorted(owner, np.arange(len(y) + 1))
    jobs = []
    for i, (start, end) in enumerate(zip(offsets, offsets[1:])):
        local = arcs[ptr[i]:ptr[i + 1]] - start
        jobs.append((int(end - start), local, None if x is None else x[start:end], features))
    return jobs, y


def _item(job):
    n, arcs, x, features = job
    # Collapse reverse arcs and duplicates, drop self-loops, and orient by vertex ID.
    lo, hi = np.sort(arcs, axis=1).T
    keys = np.unique((lo * n + hi)[lo != hi])
    edges = np.column_stack((keys // n, keys % n))
    if features == "constant":
        x = np.ones((n, 1), dtype=np.float32)
    elif features == "degree":
        x = np.log1p(np.bincount(edges.ravel(), minlength=n)).astype(np.float32)[:, None]
    return _pack(graph_complex(n, edges), [torch.from_numpy(x), None])


def convert(spec, root, workers, verify) -> Data:
    source = SOURCES[spec.name]
    name = spec.name.upper()
    path = Path(root, "tu", f"{name}.zip")
    url = f"https://www.chrsmrrs.com/graphkerneldatasets/{name}.zip"
    with ZipFile(_download(path, url, source.archive_sha256)) as archive:
        jobs, y = _graphs(archive, name, spec.features)
    if len(y) != source.graphs:
        raise ValueError(f"unexpected graph count for {name}")
    store = ComplexStore.build(*_unpack_all(_map(_item, jobs, workers)), y)
    info = DatasetInfo(spec.name, 1, [store.x[0].shape[1], 0], 2, "multiclass", "ce", "accuracy", True,
                       options={"lifting": "graph", "features": spec.features, "archive_sha256": source.archive_sha256})
    return Data(store, {}, info)
