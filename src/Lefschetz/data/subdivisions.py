"""Deterministic out-of-distribution views of held-out balanced MANTRA parents."""
import hashlib
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock

from ..Lifting import barycentric_subdivision
from .adapters.mantra import mantra_complex
from .cache import _digest, atomic_path
from .storage import ComplexStore, Data


def default_variants(dim):
    return [f"v{10 * dim + i}" for i in range(1, 5)] + ["stellar75", "stellar100", "barycentric"]


def _steps(variant, vertices, facets):
    if variant in ("stellar75", "stellar100"):
        return max(1, round(0.75 * facets)) if variant == "stellar75" else facets
    if re.fullmatch(r"v[1-9][0-9]*", variant):
        n = int(variant[1:]) - vertices
        if n <= 0:
            raise ValueError(f"{variant} requires fewer than {variant[1:]} original vertices, found {vertices}. "
                             "Choose a larger target or train on a capped cohort (max_vertices).")
        return n
    raise ValueError(f"unknown subdivision {variant!r}")


def _stellar(top, steps, vertex, rng):
    # Exhaust a generation before visiting its children. A longer run with
    # the same parent seed extends the exact same sequence of splits.
    while steps:
        n = min(len(top), steps)
        order = rng.permutation(len(top))
        children = np.repeat(top[order[:n]], top.shape[1], axis=0)
        # Child j replaces vertex j by the new interior vertex.
        row = np.arange(len(children))
        children[row, row % top.shape[1]] = vertex + row // top.shape[1]
        top = np.concatenate((top[order[n:]], children))
        vertex += n
        steps -= n
    return top


def subdivide(parent, variant, *, parent_id, seed=0, features="none"):
    """Rebuild a single simplicial input from its processed vertex supports."""
    d = parent.dim
    if parent.num_graphs != 1 or d not in (2, 3) or seed < 0:
        raise ValueError("expected one MANTRA parent and a nonnegative seed")
    counts = parent.num_cells
    cell, v = parent.vertex_support(d)
    if not torch.all(torch.bincount(cell, minlength=counts[d]) == d + 1):
        raise ValueError("expected simplicial facets")
    top = v.cpu().numpy().reshape(-1, d + 1)
    if variant == "barycentric":
        top = barycentric_subdivision(top)
        # Column j counts strict chains ending at one j-simplex.
        transform = np.array([[1, 1, 1, 1], [0, 2, 6, 14], [0, 0, 6, 36], [0, 0, 0, 24]])
        expected = (transform[:d + 1, :d + 1] @ counts).tolist()
    else:
        steps = _steps(variant, counts[0], counts[d])
        key = hashlib.sha256(f"{seed}:{parent_id}".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(key[:16], "big"))
        top = _stellar(top, steps, counts[0], rng)
        expected = [counts[k] + steps * math.comb(d + 1, k) for k in range(d)]
        expected.append(counts[d] + d * steps)
    cx, x = mantra_complex(top, d, features)
    cx.validate()
    if list(cx.num_cells) != expected:
        raise ValueError(f"unexpected simplex counts for {parent_id} under {variant}")
    return cx, x


def select_parents(data: Data, variant: str, bary_per_type=100):
    """Return indices in test order, stratifying barycentric selection by type even for binary tasks."""
    if bary_per_type < 1:
        raise ValueError("bary_per_type must be positive")
    test = data.splits["test"].tolist()
    if variant != "barycentric":
        _steps(variant, int(data.store.num_cells[test, 0].max()), 1)
        return test
    opts = data.info.options
    names = opts["cohort"]["ids"]
    by_type = defaultdict(list)
    for i in test:
        by_type[opts["type_ids"][i]].append(i)
    selected = set()
    for group in by_type.values():
        group.sort(key=lambda i: (-int(data.store.num_cells[i, 0]), names[i]))
        selected.update(group[:bary_per_type])
    return [i for i in test if i in selected]


def subdivision_shards(data: Data, root, variant, *, seed=0, bary_per_type=100):
    """Yield (parent indices, local store) shards. Cache geometry independently of task and model."""
    if seed < 0:
        raise ValueError("subdivision seed must be nonnegative")
    parents = select_parents(data, variant, bary_per_type)
    opts = data.info.options
    seed = 0 if variant == "barycentric" else seed
    key = _digest(dict(version=1, split=opts["split_sha256"], features=opts["features"],
                       variant=variant, seed=seed, parents=parents))
    folder = Path(root, "processed", "subdivisions", key)
    folder.mkdir(parents=True, exist_ok=True)
    size = 8 if variant == "barycentric" else 128
    for start in range(0, len(parents), size):
        ids = parents[start:start + size]
        path = folder / f"{start}.pt"
        with FileLock(str(path) + ".lock"):
            if path.exists():
                saved = torch.load(path, map_location="cpu", weights_only=True)
                if saved["parents"] != ids or saved["key"] != key:
                    raise ValueError(f"subdivision cache disagrees with parents: {path}")
                store = ComplexStore.from_state(dict(saved["geometry"], y=data.store.y[ids]))
            else:
                items = [subdivide(data.store.batch([i]).complex, variant, parent_id=opts["cohort"]["ids"][i],
                                   seed=seed, features=opts["features"]) for i in ids]
                store = ComplexStore.build(*zip(*items), data.store.y[ids])
                geometry = store.state()
                del geometry["y"]
                with atomic_path(path) as tmp:
                    torch.save(dict(key=key, parents=ids, geometry=geometry), tmp)
        yield ids, store
