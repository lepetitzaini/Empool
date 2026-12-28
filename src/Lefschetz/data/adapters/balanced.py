"""Balanced MANTRA cohorts. A single ordered collection serves both classification tasks."""
from __future__ import annotations

import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

import torch

from ..cache import atomic_path

REVISION = "34d90949f60b069de6b4bfda2dc003d9b0ece274"
VERSION = "v0.0.19"
RAW_SHA256 = {
    2: "a49b8063f06e4534826eb6bab594acd6d241a162310a49f0593063528b17f3d1",
    3: "6c9d709b1cd5a10658f8b9e1172f4fde7f2db64798a1d77496481caf72edc9e0",
}


def _generate(spec, root, dim):
    # Keep the optional upstream dependency off the training/CI import path.
    from .mantra import mantra_raw

    try:
        from mantra.manifold_types import Manifold2Type, Manifold3Type
        from mantra.utils import balancing
    except ImportError as exc:
        raise ImportError("For balanced preparation run: uv pip install --no-deps -r requirements-mantra.txt") from exc
    digest = hashlib.sha256(Path(balancing.__file__).read_bytes()).hexdigest()
    if digest != "942aca51dd3fd7ecd7a2336e801c8dd2e1f8ed563495536dcb43adf1b66c3c57":
        raise ValueError("unexpected MANTRA balancer, install the pinned requirements-mantra.txt")
    raw = mantra_raw(dim, root, spec.version)
    archive = Path(root, "mantra", spec.version, f"{dim}_manifolds.json.gz")
    if hashlib.sha256(archive.read_bytes()).hexdigest() != RAW_SHA256[dim]:
        raise ValueError(f"MANTRA source checksum mismatch: {archive}")
    if spec.max_vertices is not None:
        raw = [e for e in raw if e["n_vertices"] <= spec.max_vertices]
        if not raw:
            raise ValueError("max_vertices excludes every MANTRA source")
    for entry in raw:
        # The balancer carries extra fields through both gluing and Pachner moves.
        entry["source_id"] = entry["id"]
    classes = [kind.value for kind in (Manifold2Type if dim == 2 else Manifold3Type)]
    rows = balancing.balance_dataset(raw, target_count=spec.target_count, seed=spec.balance_seed,
                                     n_moves=spec.n_moves, use_surgery=dim == 2, max_vertices=spec.max_vertices)
    return classes, rows


def _describe(rows, classes, dim, target_count):
    if len(set(classes)) != len(classes) or Counter(e["name"] for e in rows) != dict.fromkeys(classes, target_count):
        raise ValueError("MANTRA balancing did not reach the requested count for every type")
    ids = [e["id"] for e in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate balanced MANTRA sample ID")
    orientation = {}
    seen = set()
    ordered = hashlib.sha256()
    for e in rows:
        name = e["name"]
        top = e["betti_numbers"][dim]
        if (top not in (0, 1) or e["betti_numbers"][0] != 1 or e.get("orientable", top) != top
                or orientation.setdefault(name, top) != top):
            raise ValueError(f"inconsistent orientability for {e['id']}")
        facets = sorted(sorted(f) for f in e["triangulation"])
        key = hashlib.sha256(json.dumps(facets, separators=(",", ":")).encode()).digest()
        if key in seen:
            raise ValueError(f"duplicate balanced triangulation: {e['id']}")
        seen.add(key)
        ordered.update(key)
    if set(orientation.values()) != {0, 1}:
        raise ValueError("balanced MANTRA requires both orientability labels")
    return {"classes": classes, "orientable_by_type": [orientation[c] for c in classes],
            "ids": ids, "source_ids": [e["source_id"] for e in rows],
            "triangulations_sha256": ordered.hexdigest()}


def cohort(spec, root, dim):
    """Cache the expensive upstream generation independently of features, task and split."""
    cap = "" if spec.max_vertices is None else f"-v{spec.max_vertices}"
    path = Path(root, "mantra", spec.version,
                f"balanced-{dim}-{REVISION[:12]}-{spec.target_count}-{spec.n_moves}-{spec.balance_seed}{cap}.json.gz")
    if path.exists():
        with gzip.open(path, "rt", encoding="utf-8") as f:
            classes, rows = json.load(f)
        return rows, _describe(rows, classes, dim, spec.target_count)
    classes, rows = _generate(spec, root, dim)
    description = _describe(rows, classes, dim, spec.target_count)
    with atomic_path(path) as tmp:
        with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=3) as f:
            json.dump([classes, rows], f, separators=(",", ":"))
    return rows, description


def task_view(data, task):
    """Orientability is a deterministic relabeling, including any paired test rows."""
    if task == "orientability":
        table = torch.tensor(data.info.options["cohort"]["orientable_by_type"], dtype=torch.float32)
        data.store.y = table[data.store.y]
        data.info.out_channels = 1
        data.info.classes = ["non-orientable", "orientable"]
        data.info.task, data.info.loss = "binary", "bce"
        data.info.options["task"] = task
    return data
