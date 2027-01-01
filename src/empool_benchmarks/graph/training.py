"""Paired graph regression and classification runs, one case per process."""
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

from Lefschetz import one_sample_loss
from Lefschetz.data.audit import preprocessing_sha256
from Lefschetz.data.cache import atomic_path
from ..graph_metrics import binary_rocauc, peptides_ap
from ..graph_protocol import BINARY, CLASSIFICATION, MAE, MULTILABEL, objective_for, run_name
from .backbone import GCNBackbone
from .dense import make_dense_pools
from .empool import GraphEmpool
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
    if method == "empool":
        settings = spec["empool"]
        if (settings["estimator"], settings["feature_pooling"], settings["loop_weight"],
                settings["eval_copies"]) != ("rb", "sum", 2, 1):
            raise ValueError("unsupported graph Empool configuration")
        biases = settings.get("root_bias", [0.0] * spec["stages"])
        if len(biases) != spec["stages"]:
            raise ValueError("provide one root bias per pooling stage")
        pools = [GraphEmpool(opts["channels"], root_bias=b, **settings["scorer"]) for b in biases]
    elif method == "spread":
        if assignments is None or len(assignments) != spec["stages"]:
            raise ValueError("SpreadEdgePool needs one assignment table per stage")
        pools = [SpreadEdgePool(table) for table in assignments]
    elif method in spec.get("dense_methods", {}):
        cfg = spec["dense_methods"][method]
        pools = make_dense_pools(method, opts["channels"], spec["stages"],
                                 max_nodes=cfg["max_nodes"], ratio=cfg["ratio"],
                                 packed=cfg.get("packed", False))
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


def _task(data, spec):
    info, train = data.info, spec["training"]
    task = objective_for(spec)
    if (train["optimizer"], train["scheduler"], train["eval_every"]) != ("adam", "plateau", 1):
        raise ValueError("unsupported training protocol")
    if (info.name != spec["data"]["dataset"] or info.dim != 1 or info.loss != task.loss
            or info.metric != task.metric or info.higher_is_better != task.maximize):
        raise ValueError("graph dataset and training protocol disagree")
    if task == CLASSIFICATION:
        if info.task != "multiclass" or info.out_channels < 2:
            raise ValueError("expected multiclass logits")
        y = data.store.y
        if (y.shape != (len(data.store), 1) or y.dtype != torch.long
                or y.min().item() < 0 or y.max().item() >= info.out_channels):
            raise ValueError("expected one valid integer class per graph")
    elif task == BINARY:
        y = data.store.y
        if (info.task != "binary" or info.out_channels != 1 or y.shape != (len(data.store), 1)
                or not y.is_floating_point() or not ((y == 0) | (y == 1)).all()):
            raise ValueError("expected one finite binary target per graph")
    elif task == MULTILABEL:
        y = data.store.y
        if (info.task != "multilabel" or info.out_channels != 10 or y.shape != (len(data.store), 10)
                or not y.is_floating_point() or not ((y == 0) | (y == 1)).all()):
            raise ValueError("expected ten finite binary targets per graph")
    elif info.task != "regression" or info.out_channels != 1:
        raise ValueError("expected a graph regression dataset with one target")
    return task


def _epoch(model, store, ids, batch_size, device, optimizer=None, *, task=MAE, smoke_subset=False):
    if not len(ids):
        raise ValueError("empty graph split")
    model.train(optimizer is not None)
    total = torch.zeros((), dtype=torch.float64, device=device)
    correct = torch.zeros((), dtype=torch.long, device=device) if task == CLASSIFICATION else None
    scores, targets = [], []
    weights = getattr(model, "aux_weights", {})
    auxiliary = {key: torch.zeros_like(total) for key in weights}
    empool = bool(len(model.pools)) and all(isinstance(p, GraphEmpool) for p in model.pools)
    counts = [[0, 0] for _ in range(1 + len(model.pools))]
    with torch.set_grad_enabled(optimizer is not None):
        for indices in ids.split(batch_size):
            batch = store.batch(indices).to(device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            out = model(batch)
            if (out.aux_losses.keys() != weights.keys()
                    or any((sample is not None) != empool for sample in out.samples)
                    or (empool and len(out.samples) != len(model.pools))):
                raise ValueError("unexpected auxiliary or stochastic objective")
            prediction = out.prediction
            if task == CLASSIFICATION:
                if (prediction.ndim != 2 or prediction.size(0) != len(indices)
                        or prediction.size(1) < 2 or batch.y.shape != (len(indices), 1)):
                    raise ValueError("expected [B,C] logits and [B,1] class indices")
                # Per-graph cross-entropy. Keep the batch dimension even for a singleton.
                errors = -prediction.log_softmax(dim=1).gather(1, batch.y).squeeze(1)
                correct += (prediction.detach().argmax(dim=1) == batch.y[:, 0]).sum()
            elif task in (BINARY, MULTILABEL):
                width = 10 if task == MULTILABEL else 1
                if prediction.shape != (len(indices), width) or batch.y.shape != prediction.shape:
                    raise ValueError(f"expected [B,{width}] logits and binary targets")
                losses = torch.nn.functional.binary_cross_entropy_with_logits(
                    prediction, batch.y, reduction="none")
                # Average over labels first so the epoch denominator remains graph count.
                errors = losses.mean(dim=1) if task == MULTILABEL else losses.squeeze(1)
                # Preserve raw scores and their corresponding labels in the same order.
                scores.append(prediction.detach())
                targets.append(batch.y)
            else:
                if prediction.shape != batch.y.shape:
                    raise ValueError("prediction/target shape mismatch")
                errors = (prediction - batch.y).abs()
            # One scalar per graph for all tasks, including [B,1] ZINC.
            # one_sample_loss adds both stages' score corrections before reduction.
            if empool and optimizer is not None:
                objective = one_sample_loss(errors.reshape(len(indices)), out.samples)
            else:
                objective = errors.mean()
            for key, loss in out.aux_losses.items():
                auxiliary[key] += loss.detach().double() * len(indices)
                objective = objective + weights[key] * loss
            if optimizer is not None:
                objective.backward()
                optimizer.step()
                if empool:
                    for pool in model.pools:
                        pool.scorer.project_readouts_()
            total += errors.detach().double().sum()
            for acc, (nodes, edges) in zip(counts, out.sizes):
                acc[0] += nodes
                acc[1] += edges
    mean_loss = total.item() / len(ids)  # weight graphs equally, including a short final batch
    if not math.isfinite(mean_loss):
        raise FloatingPointError(f"non-finite {task.monitor}")
    result = {task.monitor: mean_loss, "graphs": len(ids)}
    if correct is not None:
        result["accuracy"] = correct.item() / len(ids)
    if task in (BINARY, MULTILABEL):
        y, logits = torch.cat(targets).cpu().numpy(), torch.cat(scores).cpu().numpy()
        if task == MULTILABEL:
            result.update(peptides_ap(y, logits, smoke_subset=smoke_subset))
        else:
            result[task.metric] = binary_rocauc(y, logits, smoke_subset=smoke_subset)
    if weights:
        means = {key: value.item() / len(ids) for key, value in auxiliary.items()}
        result["aux_losses"] = means
        if optimizer is not None:
            result["objective"] = mean_loss + sum(weights[k] * v for k, v in means.items())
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
    task = _task(data, spec)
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
        metrics = _epoch(model, data.store, order, n, device, _optimizer(model, train),
                         task=task, smoke_subset=True)
        val = _epoch(model, data.store, validation, n, device, task=task, smoke_subset=True)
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


def _spread_cache(folder, store, spec, seed, revision, *, ids=None):
    """Called under the per-run lock. Never reuse a hierarchy on changed topology."""
    path = folder / "spread.pt"
    inputs = dict(seed=seed, revision=revision, stages=spec["stages"], options=spec["spread"],
                  topology_sha256=_digest_tensors((store.num_cells, store.inc_ptr[1], store.mu_index[1])))
    selected = None
    if ids is not None:
        ids = ids.cpu().long().unique(sorted=True)
        inputs["subset_sha256"] = _digest_tensors((ids,))
        selected = ids.tolist()
    if "budget" in spec:
        import scipy
        inputs.update(scipy=scipy.__version__, numpy=np.__version__)
        if "graphs_per_part" in spec["budget"]:
            inputs["graphs_per_part"] = spec["budget"]["graphs_per_part"]
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        tables = saved["tables"]
        if saved["inputs"] != inputs or saved["sha256"] != _digest_tensors(tables):
            raise ValueError("SpreadEdgePool cache mismatch")
    else:
        count = len(store) if selected is None else len(selected)
        print(f"Precomputing SpreadEdgePool for {count} graphs, seed {seed}", flush=True)
        start = time.perf_counter()
        if "budget" in spec:
            from .spread_jobs import prepare_parts
            tables = prepare_parts(folder, store, inputs, spec["budget"]["workers"], ids=selected)
        else:
            tables = prepare_spread(store, seed, spec["stages"], **spec["spread"], ids=ids)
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


def fit(data, spec, method, seed, device, root: Path, revision, *, fold=None, verify=True, pause_after=None):
    """Resume at epoch boundaries. A pause is for testing or short allocations."""
    if spec["data"]["split_protocol"] == "published":
        options = data.info.options
        if (type(fold) is not int or not 0 <= fold < spec["data"]["num_folds"]
                or options.get("fold") != fold or options.get("split_protocol") != "published"
                or spec["seeds"][fold] != seed or not data.split_sha256):
            raise ValueError("published fold, training seed or split mismatch")
    elif fold is not None:
        raise ValueError("unexpected fold for single-split protocol")
    dataset = spec["data"]["dataset"]
    if dataset in ("molhiv", "peptides-func") and (seed not in spec["seeds"] or not data.split_sha256):
        raise ValueError(f"unexpected {dataset} seed or missing official split digest")
    folder = root / run_name(method, seed, fold)
    folder.mkdir(parents=True, exist_ok=True)
    with FileLock(str(folder / ".run.lock"), timeout=0):
        try:
            return _fit(data, spec, method, seed, device, root, folder, revision, verify, pause_after, fold)
        except Exception as exc:
            _json(folder / "failure.json", {"error": repr(exc), "job": os.getenv("SLURM_JOB_ID")})
            raise


def _fit(data, spec, method, seed, device, root, folder, revision, verify, pause_after, fold):
    train = spec["training"]
    task = _task(data, spec)
    metric = task.metric
    val_key = f"val_{metric}"
    if not torch.are_deterministic_algorithms_enabled() or torch.is_deterministic_algorithms_warn_only_enabled():
        raise RuntimeError("strict deterministic algorithms must be enabled")
    runtime = dict(python=platform.python_version(), torch=str(torch.__version__),
                   pyg=str(torch_geometric.__version__), numpy=np.__version__,
                   cuda=torch.version.cuda, device=device.type,
                   hardware=torch.cuda.get_device_name(device) if device.type == "cuda" else platform.machine(),
                   deterministic=True, tf32=False, threads=torch.get_num_threads(),
                   cublas_workspace=os.getenv("CUBLAS_WORKSPACE_CONFIG") if device.type == "cuda" else None)
    if task in (BINARY, MULTILABEL):
        import sklearn
        runtime["sklearn"] = sklearn.__version__
    common = dict(spec=spec, revision=revision, runtime=runtime,
                  preprocessing_sha256=preprocessing_sha256(data))
    # Single-split runs keep the original environment schema. For CV, only the
    # partition varies across folds, and every method must use the same split.
    if fold is None:
        common["split_sha256"] = data.split_sha256
    with FileLock(str(root / ".environment.lock")):
        _bind(root / "environment.json", common)
        if fold is not None:
            partition = dict(fold=fold, split_sha256=data.split_sha256)
            _bind(root / f"fold-{fold}.json", partition)
            common.update(partition)
    events = {}

    def phase(name):
        if "budget" in spec:
            events[name] = time.monotonic()
            _json(folder / "phase.json", events)

    assignments = None
    if method == "spread":
        phase("preprocessing")
        ids = None
        if "test" not in data.splits:
            ids = torch.cat((data.splits["train"], data.splits["val"]))
        assignments, digest = _spread_cache(folder, data.store, spec, seed, revision, ids=ids)
        common = dict(common, spread_sha256=digest)
        phase("setup")
    model = build_model(data.info, spec, method, seed, assignments=assignments).to(device)
    config = dict(**common, method=method, seed=seed, initial_shared=state_digest(model, shared=True),
                  parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    with FileLock(str(root / ".environment.lock")):
        prefix = "" if fold is None else f"fold-{fold}-"
        _bind(root / f"{prefix}seed-{seed}.json", {"initial_shared": config["initial_shared"]})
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
    phase("training")
    for epoch in range(len(history) + 1, train["epochs"] + 1):
        lr = opt.param_groups[0]["lr"]
        if lr < train["min_lr"]:
            break
        _seed(2_000_000_000 + seed * 1_000_003 + epoch)
        order = epoch_order(data.splits["train"], seed, epoch)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        tr = _epoch(model, data.store, order, n, device, opt, task=task)
        train_seconds = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        if method == "empool":
            # One stochastic pass. Separate its stream from training draw counts.
            _seed(3_000_000_000 + seed * 1_000_003 + epoch)
        val = _epoch(model, data.store, data.splits["val"], n, device, task=task)
        if task.improved(val, best):  # strict comparison keeps the earliest tie
            best = {"epoch": epoch, val_key: val[metric],
                    "model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
        scheduler.step(val[task.monitor])
        row = dict(epoch=epoch, lr=lr, train=tr, val=val, train_seconds=train_seconds,
                   slurm_job_id=os.getenv("SLURM_JOB_ID"),
                   train_peak_allocated_bytes=peak, order_sha256=hashlib.sha256(order.numpy().tobytes()).hexdigest())
        history.append(row)
        _save(last, dict(config=config, history=history, model=model.state_dict(), best=best,
                         optimizer=opt.state_dict(), scheduler=scheduler.state_dict()))
        with metrics.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, allow_nan=False) + "\n")
        print(f"{folder.name} epoch={epoch} lr={lr:g} train={tr[metric]:.6f} val={val[metric]:.6f} "
              f"seconds={train_seconds:.2f}", flush=True)
        if pause_after is not None and epoch >= pause_after and epoch < train["epochs"]:
            return None
    if best is None:
        raise ValueError("training stopped without a validation checkpoint")
    model.load_state_dict(best["model"])
    _save(folder / "best.pt", dict(config=config, **best))
    if method == "empool" and spec["empool"].get("validation_only"):
        result = dict(method=method, seed=seed, epochs=len(history), best_epoch=best["epoch"],
                      best_val_mae=best[val_key], val=history[best["epoch"] - 1]["val"],
                      parameters=config["parameters"], best_sha256=state_digest(model))
        _json(summary, result)
        return result
    phase("evaluation")
    if method == "empool":
        # A resume may skip the last epoch entirely after an LR stop.
        _seed(4_000_000_000 + seed)
    test = _epoch(model, data.store, data.splits["test"], n, device, task=task)
    result = dict(method=method, seed=seed, epochs=len(history), best_epoch=best["epoch"],
                  test=test, parameters=config["parameters"], best_sha256=state_digest(model))
    result[f"best_{val_key}"] = best[val_key]
    result[f"test_{metric}"] = test[metric]
    if fold is not None:
        result.update(fold=fold, split_sha256=data.split_sha256)
    elif task in (BINARY, MULTILABEL):
        result["split_sha256"] = data.split_sha256
    phase("finalizing")
    _json(summary, result)
    return result
