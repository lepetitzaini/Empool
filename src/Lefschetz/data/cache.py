"""Atomic cache publication and portable, representation-independent split manifests."""
import hashlib
import json
import os
import tempfile
import urllib.request
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path

import torch
from filelock import FileLock

from .splits import partition, validate_splits
from .storage import ComplexStore, Data, DatasetInfo

CONVERTER_VERSION = 1


@contextmanager
def atomic_path(path: Path):
    """Write beside the destination so replace is atomic, including on shared storage."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False) as f:
        tmp = Path(f.name)
    try:
        yield tmp
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def download_checked(path: Path, url: str, expected: str) -> Path:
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


def _digest(options: dict) -> str:
    return hashlib.sha256(json.dumps(options, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:24]


def _store_path(root, spec) -> Path:
    """Keep v1 filenames for unchanged data. Split-dependent test variants need their own store."""
    if spec.name in ("shrec11", "cube-engraving"):
        tag = "mesh-" + spec.split_options()["archive_sha256"][:16] + "-" + spec.features
    elif spec.balanced:
        tag = "balanced-" + _digest(dict(spec.split_options(), features=spec.features,
                                         subdivide_test=spec.subdivide_test))
    elif spec.lifting == "ring":
        tag = f"max_ring={spec.max_ring}"
    elif spec.lifting == "simplicial" and spec.split_protocol == "stratified":
        fields = ("features", "min_class", "split_seed", "subdivide_test", "task", "version")
        tag = "-".join(f"{k}={getattr(spec, k)}" for k in fields)
    elif spec.lifting == "graph":
        tag = "lifting=graph"
        if spec.features != "none":
            tag += f"-features={spec.features}"
    else:
        # Keep the pre-balancing key for existing subdivided k-fold/predefined caches.
        tag = _digest({k: v for k, v in asdict(spec).items()
                       if k not in {"balanced", "target_count", "balance_seed", "n_moves", "max_vertices"}})
    return Path(root, "processed", f"{spec.name}-{tag}-v{CONVERTER_VERSION}.pt")


def _store_spec(root, spec):
    # Cache unstandardized mesh geometry once for every validation seed and feature view.
    if spec.name in ("shrec11", "cube-engraving"):
        return replace(spec, features="geometry")
    # Respect existing v1 files, including nonzero seeds. Only test subdivisions
    # change store contents, so new plain MANTRA runs share a seed-zero store.
    if (spec.name.startswith("mantra-") and not spec.subdivide_test
            and (spec.split_protocol != "stratified" or not _store_path(root, spec).is_file())):
        return replace(spec, split_protocol="stratified", split_seed=0, fold=0, num_folds=10)
    return spec


def cache_path(root, spec) -> Path:
    return _store_path(root, _store_spec(root, spec))


def manifest_path(root, spec) -> Path:
    return Path(root, "splits", f"{spec.name}-{_digest(spec.split_options())}-v1.json")


def _manifest(root, spec, data: Data):
    # test_sd is a derived view in the same order as test, never an independent partition.
    if data.info.name != spec.name or data.store.dim != data.info.dim or len(data.store.y) != len(data.store):
        raise ValueError("unexpected dataset in processed cache")
    expected = {"train", "val", "test"}
    if spec.subdivide_test:
        expected.add("test_sd")
    if set(data.splits) != expected:
        raise ValueError("unexpected splits in processed cache")
    splits = {key: data.splits[key] for key in ("train", "val", "test")}
    size = len(data.store) - (len(splits["test"]) if spec.subdivide_test else 0)
    validate_splits(splits, size)
    y = data.store.y
    if spec.split_protocol == "predefined" and spec.subdivide_test:
        supplied = partition(spec, y[:size], root)
        if any(not torch.equal(splits[k], supplied[k]) for k in splits):
            raise ValueError("predefined partition disagrees with cached subdivision")
    if spec.subdivide_test:
        sd = data.splits["test_sd"]
        if not torch.equal(sd, torch.arange(size, len(data.store))) or not torch.equal(y[sd], y[splits["test"]]):
            raise ValueError("test_sd must match test order and labels")
    # Bind the ordered targets to the indices. A changed source must never silently overwrite a split.
    record = {"schema": 1, "dataset": spec.split_options(), "size": size,
              "targets_sha256": hashlib.sha256(y[:size].contiguous().numpy().tobytes()).hexdigest(),
              "splits": {key: ids.tolist() for key, ids in splits.items()}}
    if "mesh_ids" in data.info.options:
        record.update(mesh_ids=data.info.options["mesh_ids"], classes=data.info.classes,
                      edge_flips=data.info.options["edge_flips"])
        data.info.options["split_sha256"] = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
    if spec.balanced:
        cohort = data.info.options["cohort"]
        parents = cohort["source_ids"]
        if len(parents) != size or len(cohort["ids"]) != size:
            raise ValueError("MANTRA provenance length mismatch")
        sources = {key: {parents[i] for i in ids.tolist()} for key, ids in splits.items()}
        overlap = {a + "_" + b: len(sources[a] & sources[b])
                   for a, b in (("train", "val"), ("train", "test"), ("val", "test"))}
        record.update(cohort=cohort, type_ids=y[:size, 0].tolist(), shared_source_counts=overlap)
        data.info.options["shared_source_counts"] = overlap
        digest = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
        data.info.options.update(type_ids=record["type_ids"], split_sha256=digest)
    path = manifest_path(root, spec)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(path) + ".lock"):
            if not path.exists():
                with atomic_path(path) as tmp:
                    tmp.write_text(json.dumps(record, sort_keys=True) + "\n", encoding="utf-8")
                return
    saved = json.loads(path.read_text(encoding="utf-8"))
    if saved != record:
        raise ValueError(f"split manifest disagrees with the dataset or partition: {path}")


def _read(path):
    saved = torch.load(path, map_location="cpu", weights_only=False)  # trusted local caches
    return Data(ComplexStore.from_state(saved["store"]), saved["splits"], DatasetInfo(**saved["info"]))


def load_cached(spec, adapter, root, workers, verify, force):
    base = _store_spec(root, spec)
    path = _store_path(root, base)
    if path.is_file() and not force:
        data = _read(path)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        # A source can be shared by multiple variants (e.g. ZINC full and subset).
        with FileLock(str(path.parent / f".{adapter.source}.lock")):
            if path.is_file() and not force:
                data = _read(path)
            else:
                data = adapter.convert(base, root, workers, verify)
                if adapter.partition is None:
                    _manifest(root, base, data)
                with atomic_path(path) as tmp:
                    torch.save({"store": data.store.state(), "splits": data.splits, "info": asdict(data.info)}, tmp)
                if base == spec and adapter.partition is None:
                    return data
    if adapter.partition is not None:
        options = spec.split_options()
        if (data.info.options.get("archive_sha256") != options.get("archive_sha256")
                or data.info.options.get("features") != base.features):
            raise ValueError(f"processed cache does not match requested source or features: {path}")
        data.splits = adapter.partition(spec, data, root)
        data.info.options.update(options, split_protocol=spec.split_protocol, features=spec.features)
    elif base != spec:
        data.splits = partition(spec, data.store.y, root)
        data.info.options["split_seed"] = spec.split_seed
    _manifest(root, spec, data)
    return data
