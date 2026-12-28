"""Native MANTRA simplicial complexes and optional paired test subdivision."""
import gzip
import json
import os
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch import Tensor

from ...Homology import betti_numbers, torsion_counts
from ...Lifting import barycentric_subdivision, simplicial_complex
from ...MuLefschetzComplex import MuLefschetzComplex
from .balanced import cohort
from ..cache import atomic_path
from ..splits import partition
from ..storage import ComplexStore, Data, DatasetInfo, _map, _pack, _unpack_all

MANTRA_URL = "https://github.com/aidos-lab/MANTRA/releases/{}/{}_manifolds.json.gz"


def mantra_raw(dim: int, root: str, version: str = "latest") -> list[dict]:
    """The MANTRA triangulations of dimension 2 or 3 (downloaded once from the GitHub release)."""
    path = os.path.join(root, "mantra", version, f"{dim}_manifolds.json.gz")
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        url = MANTRA_URL.format("latest/download" if version == "latest" else f"download/{version}", dim)
        print(f"downloading {url}")
        with atomic_path(Path(path)) as tmp:
            urllib.request.urlretrieve(url, str(tmp))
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
    return _pack(*mantra_complex(top, dim, features))


def mantra_complex(top, dim, features):
    """Lift zero-based facets, computing features on the actual input triangulation."""
    cx, _ = simplicial_complex(top, dim=dim)
    x: list[Optional[Tensor]] = [None] * (dim + 1)
    if features == "degree":
        for k in range(dim + 1):
            faces = torch.zeros(cx.num_cells[k])
            cofaces = torch.zeros(cx.num_cells[k])
            if k >= 1:
                faces.index_add_(0, cx.mu_index[k][0], cx.mu(k).float())
            if k < dim:
                cofaces.index_add_(0, cx.mu_index[k + 1][1], cx.mu(k + 1).float())
            x[k] = torch.stack([faces, cofaces], 1).log1p()
    return cx, x


def convert(spec, root, workers, verify) -> Data:
    dim = int(spec.name[-1])
    task, features, version = spec.task, spec.features, spec.version
    min_class, split_seed = spec.min_class, spec.split_seed
    if spec.balanced:
        raw, description = cohort(spec, root, dim)
    else:
        raw = mantra_raw(dim, root, version)

    if task == "homeomorphism":
        classes = description["classes"]
        label = {name: i for i, name in enumerate(classes)}
        y = torch.tensor([[label[e["name"]]] for e in raw], dtype=torch.long)
        info = DatasetInfo(spec.name, dim, [], len(classes), "multiclass", "ce", "balanced_accuracy", True, classes)
    elif task == "orientability":
        y = torch.tensor([[float(e["betti_numbers"][dim])] for e in raw])  # orientable iff beta_d = 1
        info = DatasetInfo(f"mantra-{dim}", dim, [], 1, "binary", "bce", "rocauc", True)
    elif task == "betti":
        y = torch.tensor([e["betti_numbers"] for e in raw], dtype=torch.float)
        info = DatasetInfo(f"mantra-{dim}", dim, [], dim + 1, "regression", "mse", "betti_accuracy", True)
    else:  # legacy name task
        counts = Counter(e["name"] for e in raw)
        classes = sorted(n for n, c in counts.items() if c >= min_class)
        if len(classes) < len(counts):
            classes.append("other")
        label = {n: classes.index(n) if n in classes else len(classes) - 1 for n in counts}
        y = torch.tensor([[label[e["name"]]] for e in raw], dtype=torch.long)
        info = DatasetInfo(f"mantra-{dim}", dim, [], len(classes), "multiclass", "ce", "accuracy", True, classes)
    info.in_channels = [0 if features == "none" else 2] * (dim + 1)
    info.options = {"task": task, "features": features, "split_seed": split_seed, "version": version}

    if spec.balanced:
        info.options.update(spec.split_options(), cohort=description)
    complexes, x = _unpack_all(_map(_mantra_item, [(e["triangulation"], dim, features, False) for e in raw], workers))
    if spec.max_vertices is not None and any(cx.num_cells[0] > spec.max_vertices for cx in complexes):
        raise ValueError("balanced MANTRA cohort exceeds max_vertices")
    if verify:
        _verify_mantra(raw, complexes, verify, split_seed)
    store = ComplexStore.build(complexes, x, y)
    splits = partition(spec, y, root)
    if spec.subdivide_test:
        test = splits["test"].tolist()
        sd = _unpack_all(_map(_mantra_item, [(raw[i]["triangulation"], dim, features, True) for i in test], workers))
        extra = ComplexStore.build(*sd, y[test])
        splits["test_sd"] = torch.arange(len(store), len(store) + len(extra))
        store = ComplexStore.concat([store, extra])
    return Data(store, splits, info)


def _verify_mantra(raw: list[dict], complexes: list[MuLefschetzComplex], count: int, seed: int) -> None:
    """Betti numbers over Q and Z_2-torsion of converted complexes against MANTRA's integral labels."""
    picked = range(len(raw)) if count < 0 else np.random.default_rng(seed).permutation(len(raw))[:count]
    for i in picked:
        e, cx = raw[i], complexes[i]
        torsion = [parse_torsion(t) for t in e["torsion_coefficients"]]
        if betti_numbers(cx) != e["betti_numbers"] or \
                torsion_counts(cx, 2) != [sum(t % 2 == 0 for t in tor) for tor in torsion]:
            raise AssertionError(f"homology of {e['id']} does not match its labels")
