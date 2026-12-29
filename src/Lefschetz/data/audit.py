"""Checks and portable summaries of the actual model inputs, including warm caches."""
import hashlib
import json
from dataclasses import asdict

import torch

from .cache import CONVERTER_VERSION, cache_path, manifest_path
from .splits import validate_splits


def preprocessing_sha256(data):
    """Hash ordered contents, independent of torch.save container, path and split IDs."""
    info = data.info
    h = hashlib.sha256()

    def add(value):
        h.update(json.dumps(value, sort_keys=True, allow_nan=False).encode() + b"\n")

    def visit(path, value):
        if isinstance(value, dict):
            for key in sorted(value):
                visit(path + [key], value[key])
        elif isinstance(value, list):
            for i, item in enumerate(value):
                visit(path + [i], item)
        elif value is None:
            add([path, None])
        else:
            add([path, str(value.dtype), list(value.shape)])
            if value.numel():
                h.update(memoryview(value.detach().contiguous().numpy()).cast("B"))

    add([CONVERTER_VERSION, info.name, info.task, info.in_channels, info.out_channels, info.classes])
    visit([], data.store.state())
    return h.hexdigest()


def check_fingerprints(saved, data, digest):
    """Missing legacy fingerprints are reported, conflicting ones are errors."""
    missing = []
    for key, current in (("split_sha256", data.split_sha256), ("preprocessing_sha256", digest)):
        if saved.get(key) is None:
            missing.append(key)
        elif saved[key] != current:
            raise ValueError(f"{key} differs from the checkpoint")
    return missing


def cell_stats(counts):
    """Per dimension, in increasing order."""
    values = counts.double()
    return dict(min=counts.amin(0).tolist(), mean=values.mean(0).tolist(),
                median=values.quantile(.5, dim=0).tolist(), p95=values.quantile(.95, dim=0).tolist(),
                max=counts.amax(0).tolist())


def _targets(y, info):
    if info.task == "multiclass":
        return dict(class_counts=torch.bincount(y.flatten().long(), minlength=info.out_channels).tolist())
    if info.task in ("binary", "multilabel"):
        return dict(positive=(y == 1).sum(0).tolist(), negative=(y == 0).sum(0).tolist(),
                    missing=torch.isnan(y).sum(0).tolist())
    return dict(target_mean=y.double().mean(0).tolist(), target_std=y.double().std(0, correction=0).tolist())


def describe(data, spec, root, *, digest=None):
    store, info = data.store, data.info
    _check_targets(store.y, info)
    splits = {key: dict(size=len(ids), cells=cell_stats(store.num_cells[ids]),
                        **_targets(store.y[ids], info)) for key, ids in data.splits.items()}
    cache = cache_path(root, spec)
    return dict(spec=asdict(spec), task=info.task, metric=info.metric, classes=info.classes,
                in_channels=info.in_channels, out_channels=info.out_channels,
                feature_widths=[0 if x is None else x.shape[1] for x in store.x],
                originals=sum(len(data.splits[k]) for k in ("train", "val", "test")),
                stored=len(store), splits=splits, cache=str(cache), cache_bytes=cache.stat().st_size,
                manifest=str(manifest_path(root, spec)), split_sha256=data.split_sha256,
                preprocessing_sha256=digest or preprocessing_sha256(data),
                shared_source_counts=info.options.get("shared_source_counts"),
                repaired_meshes=len(info.options.get("edge_flips", {})))


def _require(valid, reason):
    if not valid:
        raise ValueError(reason)


def _check_layout(store, info):
    counts = store.num_cells
    _require(counts.dtype == torch.long and counts.shape == (len(store), info.dim + 1)
             and (counts >= 0).all() and (counts[:, 0] > 0).all(), "invalid cell counts")
    _require(len(info.in_channels) == len(store.x) == info.dim + 1, "wrong number of input blocks")
    for k, (x, channels) in enumerate(zip(store.x, info.in_channels)):
        if channels == 0:
            _require(x is None, f"unexpected features at dimension {k}")
            continue
        width = channels if isinstance(channels, int) else len(channels)
        _require(x is not None and x.shape == (int(counts[:, k].sum()), width), f"wrong feature shape at {k}")
        if isinstance(channels, int):
            _require(x.is_floating_point() and torch.isfinite(x).all(), f"invalid continuous features at {k}")
        else:
            _require(not x.is_floating_point() and (x >= 0).all() and (x < torch.tensor(channels)).all(),
                     f"invalid categorical features at {k}")
    if store.pos is not None or "mesh_ids" in info.options:
        _require(store.pos is not None and store.pos.shape == (int(counts[:, 0].sum()), 3)
                 and torch.isfinite(store.pos).all(), "invalid mesh positions")
    expected = set(range(1, info.dim + 1))
    _require(store.mu_plus.keys() == store.mu_minus.keys() == store.mu_index.keys() == expected,
             "wrong incidence dimensions")
    _require(store.vertex_index.keys() <= expected - {1}, "wrong vertex support dimensions")
    for k in range(1, info.dim + 1):
        idx = store.mu_index[k]
        _require(idx.ndim == 2 and store.mu_plus[k].shape == store.mu_minus[k].shape == (idx.shape[1],)
                 and not store.mu_plus[k].is_floating_point() and not store.mu_minus[k].is_floating_point(),
                 f"wrong incidence multiplicities at {k}")
    for indices, pointers in ((store.mu_index, store.inc_ptr), (store.vertex_index, store.vertex_ptr)):
        _require(indices.keys() == pointers.keys(), "missing offsets")
        for k, idx in indices.items():
            p = pointers[k]
            _require(idx.ndim == 2 and idx.shape[0] == 2 and not idx.is_floating_point()
                     and p.dtype == torch.long and p.shape == (len(store) + 1,)
                     and p[0] == 0 and p[-1] == idx.shape[1] and (p.diff() >= 0).all(),
                     f"invalid index or offsets at {k}")
            # Check local bounds before batching shifts indices into neighboring examples.
            lower = 0 if indices is store.vertex_index else k - 1
            for start in range(0, len(store), 256):
                offsets = p[start:start + 257]
                block = idx[:, offsets[0]:offsets[-1]]
                limits = counts[start:start + 256, [k, lower]].repeat_interleave(offsets.diff(), 0)
                _require((block >= 0).all() and (block.T < limits).all(), f"invalid local index at {k}")


def _check_targets(y, info):
    width = 1 if info.task == "multiclass" else info.out_channels
    _require(y.ndim == 2 and y.shape[1] == width, "wrong target shape")
    if info.task in ("binary", "multilabel"):
        _require(((y == 0) | (y == 1) | torch.isnan(y)).all(), "invalid binary target")
    elif info.task == "multiclass":
        _require(((y >= 0) & (y < info.out_channels) & (y == y.long())).all(), "invalid class ID")
    else:
        _require(torch.isfinite(y).all(), "nonfinite target")


def batch_bytes(batch):
    """Logical tensor payload, excluding allocator overhead and model intermediates."""
    cx = batch.complex
    tensors = [*batch.x, batch.pos, batch.ids, batch.y]
    for blocks in (cx.mu_index, cx.mu_plus, cx.mu_minus, cx.graph, cx.vertex_index):
        tensors.extend(blocks.values())
    return sum(t.numel() * t.element_size() for t in tensors if t is not None)


def verify_data(data, batch_size):
    """Check every cached example, including legacy test subdivisions, in bounded batches."""
    _require(batch_size > 0, "batch_size must be positive")
    store, info = data.store, data.info
    splits = dict(data.splits)
    sd = splits.pop("test_sd", None)
    n = len(store) - (0 if sd is None else len(sd))
    validate_splits(splits, n)
    _require(len(store.y) == len(store), "wrong target count")
    if sd is not None:
        _require(torch.equal(sd, torch.arange(n, len(store))) and
                 torch.equal(store.y[sd], store.y[splits["test"]]), "unpaired test_sd")
    _check_targets(store.y, info)
    _check_layout(store, info)
    peak = 0
    for name, ids in data.splits.items():
        for start in range(0, len(ids), batch_size):
            batch = store.batch(ids[start:start + batch_size])
            try:
                batch.complex.validate()
            except ValueError as exc:
                raise ValueError(f"{name} batch at offset {start}: {exc}") from exc
            peak = max(peak, batch_bytes(batch))
    return dict(verified=len(store), batch_size=batch_size, peak_input_batch_bytes=peak)
