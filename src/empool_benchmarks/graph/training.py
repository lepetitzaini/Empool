"""Paired graph regression runs. Each process owns a single method and seed."""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch_geometric
from filelock import FileLock

from Lefschetz.data.audit import preprocessing_sha256
from Lefschetz.data.cache import atomic_path
from .backbone import GCNBackbone
from .dense import make_dense_pools
from .sparse import make_sparse_pools
from .spread import SpreadEdgePool, prepare_spread


def deterministic_device(name):
    device = torch.device(name)
    if device.type == "cuda":
        if torch.cuda.is_initialized() and os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
            raise RuntimeError("set CUBLAS_WORKSPACE_CONFIG=:4096:8 before CUDA initialization")
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
    elif device.type != "cpu":
        raise ValueError("expected cpu or cuda")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return device


def _seed(value):
    random.seed(value)
    np.random.seed(value % (2 ** 32))
    torch.manual_seed(value)  # CPU and all visible CUDA devices


def build_model(info, spec, method, seed, *, assignments=None):
    # Pool constructors draw different numbers of random values. Reset the
    # common stream AFTER constructing them so every shared tensor is paired.
    opts = spec["backbone"]
    _seed(1_000_000_000 + seed)
    if method == "spread":
        if assignments is None or len(assignments) != spec["stages"]:
            raise ValueError("SpreadEdgePool needs one assignment table per stage")
        pools = [SpreadEdgePool(table) for table in assignments]
    elif method in spec.get("dense_methods", {}):
        cfg = spec["dense_methods"][method]
        pools = make_dense_pools(method, opts["channels"], spec["stages"],
                                 max_nodes=cfg["max_nodes"], ratio=cfg["ratio"])
    else:
        pools = make_sparse_pools(method, opts["channels"], spec["stages"],
                                  **spec["sparse_methods"][method])
    _seed(seed)
    model = GCNBackbone(info.in_channels[0], info.out_channels, pools, **opts)
    weights = spec.get("dense_methods", {}).get(method, {}).get("weights", {})
    if any(not math.isfinite(w) or w < 0 for w in weights.values()):
        raise ValueError("invalid auxiliary loss weight")
    model.aux_weights = {f"pool{i}.{name}": w for i in range(len(pools)) for name, w in weights.items()}
    return model


def state_digest(model, *, shared=False):
    h = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        if shared and name.startswith("pools."):
            continue
        h.update(name.encode() + b"\0")
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def epoch_order(ids, seed, epoch):
    # Independent CPU generator. Data order cannot depend on the pool or
    # on how many minibatches were run before a checkpoint was restored.
    generator = torch.Generator().manual_seed(seed * 1_000_003 + epoch)
    return ids[torch.randperm(len(ids), generator=generator)]


def _epoch(model, store, ids, batch_size, device, optimizer=None):
    model.train(optimizer is not None)
    total = torch.zeros((), dtype=torch.float64, device=device)
    weights = getattr(model, "aux_weights", {})
    auxiliary = {key: torch.zeros_like(total) for key in weights}
    counts = [[0, 0] for _ in range(1 + len(model.pools))]
    with torch.set_grad_enabled(optimizer is not None):
        for indices in ids.split(batch_size):
            batch = store.batch(indices).to(device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            out = model(batch)
            if out.aux_losses.keys() != weights.keys() or any(s is not None for s in out.samples):
                raise ValueError("unexpected auxiliary or stochastic objective")
            if out.prediction.shape != batch.y.shape:
                raise ValueError("prediction/target shape mismatch")
            errors = (out.prediction - batch.y).abs()
            objective = errors.mean()
            for key, loss in out.aux_losses.items():
                auxiliary[key] += loss.detach().double() * len(indices)
                objective = objective + weights[key] * loss
            if optimizer is not None:
                objective.backward()
                optimizer.step()
            total += errors.detach().double().sum()
            for acc, (nodes, edges) in zip(counts, out.sizes):
                acc[0] += nodes
                acc[1] += edges
    mae = total.item() / len(ids)  # single scalar target, includes the last short batch
    if not math.isfinite(mae):
        raise FloatingPointError("non-finite MAE")
    result = {"mae": mae, "graphs": len(ids)}
    if weights:
        means = {key: value.item() / len(ids) for key, value in auxiliary.items()}
        result["aux_losses"] = means
        if optimizer is not None:
            result["objective"] = mae + sum(weights[k] * v for k, v in means.items())
        if not all(math.isfinite(v) for v in means.values()):
            raise FloatingPointError("non-finite auxiliary loss")
    for j, key in enumerate(("nodes", "arcs")):
        values = [row[j] for row in counts]
        result[key] = values
        for label, bases in (("input", [values[0]] * (len(values) - 1)), ("previous", values[:-1])):
            result[f"{key}_vs_{label}"] = [n / d if d else None for n, d in zip(values[1:], bases)]
    return result


def _optimizer(model, train):
    return torch.optim.Adam(model.parameters(), lr=train["lr"], weight_decay=train["weight_decay"],
                            foreach=False, fused=False)


def smoke(data, spec, method, seed, device, *, assignments=None):
    """Repeat two training steps and a validation batch from fresh initializations."""
    train = spec["training"]
    n = train["batch_size"]
    order = epoch_order(data.splits["train"], seed, 1)[:2 * n]
    validation = data.splits["val"][:n]

    def trial():
        tables = assignments
        if method == "spread" and tables is None:
            tables = prepare_spread(data.store, seed, spec["stages"], **spec["spread"],
                                    ids=torch.cat((order, validation)))
        model = build_model(data.info, spec, method, seed, assignments=tables).to(device)
        before = state_digest(model, shared=True)
        _seed(2_000_000_000 + seed * 1_000_003 + 1)
        metrics = _epoch(model, data.store, order, n, device, _optimizer(model, train))
        val = _epoch(model, data.store, validation, n, device)
        result = dict(initial_shared=before, updated=state_digest(model), train=metrics, val=val)
        if method == "spread":
            checked = torch.cat((order, validation))
            result["spread_subset_sha256"] = _digest_tensors(t[checked] for t in tables)
        return result

    first = trial()
    if first != trial():
        raise RuntimeError(f"{method} seed {seed}: repeated training or validation differs")
    return first


def _json(path, value):
    with atomic_path(path) as tmp:
        tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _save(path, obj):
    with atomic_path(path) as tmp:
        torch.save(obj, tmp)


def _digest_tensors(tensors):
    digest = hashlib.sha256()
    for t in tensors:
        digest.update(str((t.dtype, tuple(t.shape))).encode())
        digest.update(t.numpy().tobytes())
    return digest.hexdigest()


def _spread_cache(folder, store, spec, seed, revision):
    """Called under the per-run lock. Never reuse a hierarchy on changed topology."""
    path = folder / "spread.pt"
    inputs = dict(seed=seed, revision=revision, stages=spec["stages"], options=spec["spread"],
                  topology_sha256=_digest_tensors((store.num_cells, store.inc_ptr[1], store.mu_index[1])))
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        tables = saved["tables"]
        if saved["inputs"] != inputs or saved["sha256"] != _digest_tensors(tables):
            raise ValueError("SpreadEdgePool cache mismatch")
    else:
        print(f"Precomputing SpreadEdgePool for {len(store)} graphs, seed {seed}", flush=True)
        start = time.perf_counter()
        tables = prepare_spread(store, seed, spec["stages"], **spec["spread"])
        saved = dict(inputs=inputs, tables=tables, seconds=time.perf_counter() - start,
                     sha256=_digest_tensors(tables))
        _save(path, saved)
    _json(folder / "spread.json", {k: v for k, v in saved.items() if k != "tables"})
    return tables, saved["sha256"]


def _bind(path, expected):
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != expected:
            raise ValueError(f"{path} differs from current experiment. Choose a new root.")
    else:
        _json(path, expected)


def fit(data, spec, method, seed, device, root: Path, revision, *, verify=True, pause_after=None):
    """Resume at epoch boundaries. A pause is for testing or short allocations."""
    folder = root / f"{method}-s{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    with FileLock(str(folder / ".run.lock"), timeout=0):
        try:
            return _fit(data, spec, method, seed, device, root, folder, revision, verify, pause_after)
        except Exception as exc:
            _json(folder / "failure.json", {"error": repr(exc), "job": os.getenv("SLURM_JOB_ID")})
            raise


def _fit(data, spec, method, seed, device, root, folder, revision, verify, pause_after):
    train = spec["training"]
    if (data.info.dim, data.info.out_channels, data.info.loss, data.info.metric) != (1, 1, "l1", "mae"):
        raise ValueError("expected a graph regression dataset with one target")
    if (train["optimizer"], train["scheduler"], train["loss"], train["eval_every"],
            spec["selection"]) != ("adam", "plateau", "l1", 1, "min_val_mae"):
        raise ValueError("unsupported training protocol")
    if not torch.are_deterministic_algorithms_enabled() or torch.is_deterministic_algorithms_warn_only_enabled():
        raise RuntimeError("strict deterministic algorithms must be enabled")
    runtime = dict(python=platform.python_version(), torch=str(torch.__version__),
                   pyg=str(torch_geometric.__version__), numpy=np.__version__,
                   cuda=torch.version.cuda, device=device.type,
                   hardware=torch.cuda.get_device_name(device) if device.type == "cuda" else platform.machine(),
                   deterministic=True, tf32=False, threads=torch.get_num_threads(),
                   cublas_workspace=os.getenv("CUBLAS_WORKSPACE_CONFIG") if device.type == "cuda" else None)
    common = dict(spec=spec, revision=revision, runtime=runtime, split_sha256=data.split_sha256,
                  preprocessing_sha256=preprocessing_sha256(data))
    with FileLock(str(root / ".environment.lock")):
        _bind(root / "environment.json", common)
    assignments = None
    if method == "spread":
        assignments, digest = _spread_cache(folder, data.store, spec, seed, revision)
        common = dict(common, spread_sha256=digest)
    model = build_model(data.info, spec, method, seed, assignments=assignments).to(device)
    config = dict(**common, method=method, seed=seed, initial_shared=state_digest(model, shared=True),
                  parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    with FileLock(str(root / ".environment.lock")):
        _bind(root / f"seed-{seed}.json", {"initial_shared": config["initial_shared"]})
    _bind(folder / "config.json", config)
    summary = folder / "summary.json"
    (folder / "failure.json").unlink(missing_ok=True)
    if summary.exists():
        return json.loads(summary.read_text(encoding="utf-8"))
    if verify:
        check = smoke(data, spec, method, seed, device, assignments=assignments)
        _json(folder / "smoke.json", check)
        print(f"{folder.name} deterministic smoke passed", flush=True)
    model.validate = not verify  # avoid validation syncs only after a successful smoke
    opt = _optimizer(model, train)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=train["factor"], patience=train["patience"])
    last = folder / "last.pt"
    history, best = [], None
    if last.exists():
        saved = torch.load(last, map_location="cpu", weights_only=True)
        if saved["config"] != config:
            raise ValueError("checkpoint configuration mismatch")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        history, best = saved["history"], saved["best"]
        del saved
    n = train["batch_size"]
    # One atomic checkpoint owns the history and best weights. Recreate any
    # lagging log after a preemption between checkpoint and log publication.
    metrics = folder / "metrics.jsonl"
    with atomic_path(metrics) as tmp:
        tmp.write_text("".join(json.dumps(row) + "\n" for row in history), encoding="utf-8")
    for epoch in range(len(history) + 1, train["epochs"] + 1):
        lr = opt.param_groups[0]["lr"]
        if lr < train["min_lr"]:
            break
        _seed(2_000_000_000 + seed * 1_000_003 + epoch)
        order = epoch_order(data.splits["train"], seed, epoch)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        tr = _epoch(model, data.store, order, n, device, opt)
        train_seconds = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        val = _epoch(model, data.store, data.splits["val"], n, device)
        if best is None or val["mae"] < best["val_mae"]:
            best = dict(epoch=epoch, val_mae=val["mae"],
                        model={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        scheduler.step(val["mae"])
        row = dict(epoch=epoch, lr=lr, train=tr, val=val, train_seconds=train_seconds,
                   slurm_job_id=os.getenv("SLURM_JOB_ID"),
                   train_peak_allocated_bytes=peak, order_sha256=hashlib.sha256(order.numpy().tobytes()).hexdigest())
        history.append(row)
        _save(last, dict(config=config, history=history, model=model.state_dict(), best=best,
                         optimizer=opt.state_dict(), scheduler=scheduler.state_dict()))
        with metrics.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, allow_nan=False) + "\n")
        print(f"{folder.name} epoch={epoch} lr={lr:g} train={tr['mae']:.6f} val={val['mae']:.6f} "
              f"seconds={train_seconds:.2f}", flush=True)
        if pause_after is not None and epoch >= pause_after and epoch < train["epochs"]:
            return None
    if best is None:
        raise ValueError("training stopped without a validation checkpoint")
    model.load_state_dict(best["model"])
    _save(folder / "best.pt", dict(config=config, **best))
    test = _epoch(model, data.store, data.splits["test"], n, device)
    result = dict(method=method, seed=seed, epochs=len(history), best_epoch=best["epoch"],
                  best_val_mae=best["val_mae"], test_mae=test["mae"], test=test,
                  parameters=config["parameters"], best_sha256=state_digest(model))
    _json(summary, result)
    return result
