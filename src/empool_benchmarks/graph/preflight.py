"""REDDIT-BINARY sparse checks. Production runs always start from a fresh plan."""
from dataclasses import replace
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

import torch

from . import training as tr


def largest_training_batch(data, batch_size):
    ids = data.splits["train"]
    sizes = data.store.num_cells[ids, 0]
    order = sizes.argsort(descending=True, stable=True)
    return ids[order[:batch_size]]


def reddit_preflight(data, plan, fold, device, *, pilot_epochs=0, root=Path("runs/reddit-preflight")):
    """Run the usual replay and a high-node-count replay, then an optional short pilot."""
    spec = plan["spec"]
    train = spec["training"]
    if (spec["protocol"] != "reddit-graph-v1" or data.info.name != "reddit-binary"
            or data.info.options.get("fold") != fold or data.info.in_channels != [1, 0]
            or data.info.options.get("features") != "constant" or data.info.out_channels != 2):
        raise ValueError("unexpected REDDIT-BINARY dataset, features or fold")
    if not 0 <= pilot_epochs <= 10 or pilot_epochs >= train["epochs"]:
        raise ValueError("pilot must stop before final evaluation")
    cases = [case for case in plan["cases"] if case["fold"] == fold]
    if not cases or any(case["seed"] != spec["seeds"][fold] for case in cases):
        raise ValueError("missing or unpaired cases for fold")
    # Expose only training and validation IDs, including to any optional pilot.
    subset = replace(data, splits={k: data.splits[k] for k in ("train", "val")})
    large = largest_training_batch(subset, train["batch_size"])
    stress = replace(subset, splits={**subset.splits, "train": large})
    sizes = data.store.num_cells[large, 0].tolist()
    root.mkdir(parents=True, exist_ok=True)
    folder = Path(mkdtemp(prefix=f"fold-{fold}-", dir=root))
    print(f"Preflight directory {folder}, largest training batch {sizes}", flush=True)
    report = dict(revision=plan["revision"], spec=spec, fold=fold, seed=spec["seeds"][fold],
                  split_sha256=data.split_sha256, device=str(device), torch=str(torch.__version__),
                  hardware=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                  largest_train_ids=large.tolist(), largest_train_vertices=sizes, methods={})
    shared = set()
    for case in cases:
        method = case["method"]
        checks = report["methods"][method] = {}
        for label, inputs in (("regular", subset), ("largest", stress)):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            start = perf_counter()
            check = tr.smoke(inputs, spec, method, case["seed"], device)
            shared.add(check["initial_shared"])
            peak = None
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                peak = torch.cuda.max_memory_allocated(device)
            checks[label] = dict(**check, replay_seconds=perf_counter() - start,
                                 peak_allocated_bytes=peak)
            memory = "" if peak is None else f" peak={peak / 2**20:.1f} MiB"
            print(f"{method} {label} PASS train_ce={check['train']['ce']:.5g}{memory}", flush=True)
    if len(shared) != 1:
        raise RuntimeError("shared initial weights differ across methods or batches")
    tr._json(folder / "smoke.json", report)
    print(f"Paired smoke passed: {folder / 'smoke.json'}", flush=True)
    if pilot_epochs:
        # A fresh directory prevents a pilot from resuming or publishing benchmark results.
        for case in cases:
            tr.fit(subset, spec, **case, device=device, root=folder / "pilot",
                   revision=plan["revision"], pause_after=pilot_epochs)
        print(f"Validation-only pilot logs: {folder / 'pilot'}", flush=True)
    return folder
