"""Resumable exact CPU preprocessing for REDDIT-BINARY."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing
from time import perf_counter

import numpy as np
import scipy
import torch

from Lefschetz.data.cache import atomic_path
from .spread import graph_assignments, _DENSE_LIMIT


def _write(path, record):
    with atomic_path(path) as tmp:
        tmp.write_text(json.dumps(record, allow_nan=False) + "\n", encoding="utf-8")


def _digest(record):
    return hashlib.sha256(json.dumps(record, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _compute(i, n, incidence, seed, stages, options):
    start = perf_counter()
    rows = graph_assignments(i, n, incidence, seed, stages, **options)
    return dict(index=i, nodes=n, seconds=perf_counter() - start,
                backend="incremental" if n > _DENSE_LIMIT else "dense",
                rows=[r.tolist() for r in rows])


def prepare_parts(folder, store, inputs, workers, ids=None):
    """Only the parent writes results. Completion order never sets graph IDs or seeds."""
    options = inputs["options"].copy()
    limit = options.pop("max_nodes")
    sizes = store.num_cells[:, 0].tolist()
    if (store.dim != 1 or min(sizes) < 1 or max(sizes) > limit
            or options["backend"] != "auto" or options["block_rows"] < 1
            or not 0 < options["ratio"] < 1 or not 1 <= workers <= 4):
        raise ValueError("invalid REDDIT SpreadEdgePool inputs or max_nodes")
    selected = list(range(len(store))) if ids is None else sorted(set(ids))
    if not selected or min(selected) < 0 or max(selected) >= len(store):
        raise ValueError("invalid graph selection")
    parts = folder / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    key = _digest(dict(inputs=inputs, scipy=scipy.__version__, numpy=np.__version__))
    ptr = store.inc_ptr[1].numpy()
    incidence = store.mu_index[1].numpy()
    stages = inputs["stages"]
    tables = [torch.full((len(store), max(sizes)), -1, dtype=torch.long) for _ in range(stages)]
    records = {}

    def accept(i, record):
        if (record["index"] != i or record["nodes"] != sizes[i]
                or len(record["rows"]) != stages):
            raise ValueError(f"invalid graph part {i}")
        count = sizes[i]
        for table, row in zip(tables, record["rows"]):
            if len(row) != count or min(row) < 0 or max(row) >= count:
                raise ValueError(f"invalid graph part {i} labels")
            table[i, :count] = torch.tensor(row, dtype=torch.long)
            count = max(row) + 1
        records[i] = {k: v for k, v in record.items() if k != "rows"}

    pending = []
    for i in selected:
        path = parts / f"{i}.json"
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved["sha256"] != _digest([key, saved["record"]]):
                raise ValueError(f"SpreadEdgePool graph part {i} cache mismatch")
            accept(i, saved["record"])
        else:
            pending.append(i)

    def progress():
        info = dict(completed=len(records), total=len(selected),
                    worker_seconds=sum(r["seconds"] for r in records.values()))
        _write(folder / "progress.json", info)
        print(f"SpreadEdgePool {len(records)}/{len(selected)} graphs", flush=True)

    progress()
    if pending:
        # Spawn clean CPU processes even when the caller already initialized CUDA.
        with ProcessPoolExecutor(max_workers=min(workers, len(pending)),
                                 mp_context=multiprocessing.get_context("spawn")) as pool:
            jobs = {pool.submit(_compute, i, sizes[i], incidence[:, ptr[i]:ptr[i + 1]],
                                inputs["seed"], stages, options): i
                    for i in sorted(pending, key=lambda i: -sizes[i])}
            try:
                for job in as_completed(jobs):
                    i, record = jobs[job], job.result()
                    accept(i, record)
                    _write(parts / f"{i}.json", dict(record=record, sha256=_digest([key, record])))
                    if len(records) % 10 == 0 or len(selected) < 10:
                        progress()
            finally:
                for job in jobs:
                    job.cancel()
        progress()
    _write(folder / "spread-profile.json", [records[i] for i in selected])
    return tables
