"""Paired graph checks. Production runs always start from a fresh plan."""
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


def validate_tu_inputs(data, spec, fold):
    """Check the feature mode and the capacity bounds before starting any baseline."""
    name = spec["data"]["dataset"]
    info = data.info
    if (info.name != name or info.dim != 1 or info.out_channels != 2
            or info.options.get("fold") != fold or info.options.get("split_protocol") != "published"
            or info.options.get("features") != spec["data"]["features"] or not data.split_sha256):
        raise ValueError("unexpected TU dataset, features or fold")
    if name == "reddit-binary":
        if spec["protocol"] != "reddit-graph-v1" or info.in_channels != [1, 0]:
            raise ValueError("expected constant-feature REDDIT-BINARY")
        return
    x, edges = data.store.x
    if (name not in ("proteins", "nci1") or info.options["features"] != "native"
            or x is None or x.ndim != 2 or x.size(1) < 2 or not x.is_floating_point()
            or info.in_channels != [x.size(1), 0] or edges is not None):
        raise ValueError("expected native TU vertex features only")
    _check_capacity(data, spec)


def validate_molhiv_inputs(data, spec):
    info = data.info
    if (spec["protocol"] != "molhiv-graph-v1" or info.name != "molhiv" or info.dim != 1
            or info.options.get("lifting") != "graph" or not data.split_sha256
            or info.task != "binary" or info.out_channels != 1 or info.metric != "rocauc"):
        raise ValueError("expected graph-only MolHIV with an official split")
    _validate_atom_inputs(data, spec)


def validate_peptides_inputs(data, spec):
    info = data.info
    if (spec["protocol"] != "peptides-func-graph-v1" or info.name != "peptides-func" or info.dim != 1
            or info.options.get("lifting") != "graph" or not data.split_sha256
            or info.task != "multilabel" or info.out_channels != 10 or info.metric != "ap"):
        raise ValueError("expected graph-only Peptides-func with an official split")
    _validate_atom_inputs(data, spec)


def _validate_atom_inputs(data, spec):
    x, edges = data.store.x
    atom, bond = data.info.in_channels
    if (not isinstance(atom, list) or len(atom) != 9 or x is None or x.ndim != 2
            or x.size(1) != len(atom) or x.is_floating_point() or edges is not None or bond != 0):
        raise ValueError("expected nine categorical atom fields and no bond features")
    _check_capacity(data, spec)


def _check_capacity(data, spec):
    name = data.info.name
    limits = [cfg["max_nodes"] for cfg in spec["dense_methods"].values()]
    limits.extend((spec["sparse_methods"]["asap"]["max_nodes"], spec["spread"]["max_nodes"]))
    sizes = data.store.num_cells[:, 0]
    if int(sizes.min()) < 1 or int(sizes.max()) > min(limits):
        raise ValueError(f"{name} graph outside configured range 1..{min(limits)}")


def reddit_preflight(data, plan, fold, device, *, pilot_epochs=0, root=Path("runs/reddit-preflight")):
    return tu_preflight(data, plan, fold, device, pilot_epochs=pilot_epochs, root=root)


def tu_preflight(data, plan, fold, device, *, root, pilot_epochs=0, methods=None):
    """Run the usual replay and a high-node-count replay, then an optional short pilot."""
    validate_tu_inputs(data, plan["spec"], fold)
    cases = [case for case in plan["cases"] if case["fold"] == fold]
    return _paired_preflight(data, plan, cases, plan["spec"]["seeds"][fold], device, root,
                             pilot_epochs, methods, fold=fold)


def molhiv_preflight(data, plan, seed, device, *, root=Path("runs/molhiv-preflight"),
                     pilot_epochs=0, methods=None):
    validate_molhiv_inputs(data, plan["spec"])
    return _seed_preflight(data, plan, seed, device, root, pilot_epochs, methods)


def peptides_preflight(data, plan, seed, device, *, root=Path("runs/peptides-func-preflight"),
                       pilot_epochs=0, methods=None):
    validate_peptides_inputs(data, plan["spec"])
    return _seed_preflight(data, plan, seed, device, root, pilot_epochs, methods)


def _seed_preflight(data, plan, seed, device, root, pilot_epochs, methods):
    cases = [case for case in plan["cases"] if case["seed"] == seed]
    return _paired_preflight(data, plan, cases, seed, device, root, pilot_epochs, methods)


def _paired_preflight(data, plan, cases, seed, device, root, pilot_epochs, methods, *, fold=None):
    spec = plan["spec"]
    train = spec["training"]
    if not 0 <= pilot_epochs <= 10 or pilot_epochs >= train["epochs"]:
        raise ValueError("pilot must stop before final evaluation")
    if methods is not None:
        cases = [c for c in cases if c["method"] in methods]
        if len(cases) != len(methods):
            raise ValueError("unknown or duplicate preflight method")
    if not cases or any(c["seed"] != seed or c.get("fold") != fold for c in cases):
        raise ValueError("missing or unpaired cases")
    # Expose only training and validation IDs, including to any optional pilot.
    subset = replace(data, splits={k: data.splits[k] for k in ("train", "val")})
    large = largest_training_batch(subset, train["batch_size"])
    stress = replace(subset, splits={**subset.splits, "train": large})
    sizes = data.store.num_cells[large, 0].tolist()
    root.mkdir(parents=True, exist_ok=True)
    prefix = f"fold-{fold}-" if fold is not None else f"seed-{seed}-"
    folder = Path(mkdtemp(prefix=prefix, dir=root))
    print(f"Preflight directory {folder}, largest training batch {sizes}", flush=True)
    report = dict(revision=plan["revision"], spec=spec, fold=fold, seed=seed,
                  split_sha256=data.split_sha256, device=str(device), torch=str(torch.__version__),
                  hardware=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                  largest_train_ids=large.tolist(), largest_train_vertices=sizes, methods={})
    shared = set()
    if not any(c["method"] == "identity" for c in cases):
        control = tr.build_model(data.info, spec, "identity", cases[0]["seed"])
        report["identity_initial_shared"] = tr.state_digest(control, shared=True)
        shared.add(report["identity_initial_shared"])
    for case in cases:
        method = case["method"]
        checks = report["methods"][method] = {}
        assignments = None
        if method == "spread":
            # Build exactly the union of the two replays, or the training and
            # validation graphs a pilot will use. Keep it under this preflight.
            n = train["batch_size"]
            ids = torch.cat((subset.splits["train"], subset.splits["val"]))
            if not pilot_epochs:
                regular = tr.epoch_order(subset.splits["train"], case["seed"], 1)[:2 * n]
                ids = torch.cat((regular, large, subset.splits["val"][:n]))
            cache = folder / "pilot" / tr.run_name(**case) if pilot_epochs else folder / "spread"
            assignments, _ = tr._spread_cache(cache, data.store, spec, case["seed"],
                                              plan["revision"], ids=ids)
        for label, inputs in (("regular", subset), ("largest", stress)):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            start = perf_counter()
            check = tr.smoke(inputs, spec, method, case["seed"], device, assignments=assignments)
            shared.add(check["initial_shared"])
            peak = None
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                peak = torch.cuda.max_memory_allocated(device)
            checks[label] = dict(**check, replay_seconds=perf_counter() - start,
                                 peak_allocated_bytes=peak)
            memory = "" if peak is None else f" peak={peak / 2**20:.1f} MiB"
            loss = tr.objective_for(spec).monitor
            print(f"{method} {label} PASS train_{loss}={check['train'][loss]:.5g}{memory}", flush=True)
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


def spread_preflight(data, plan, case, device, *, profile=False, root=Path("runs/reddit-spread-preflight")):
    """Cheap paired replay or an independent topology-only profile on training quantiles."""
    from .spread_jobs import prepare_parts

    spec, seed = plan["spec"], case["seed"]
    if case["method"] != "spread" or case not in plan["cases"]:
        raise ValueError("expected a paired SpreadEdgePool case")
    if "fold" in case:
        validate_tu_inputs(data, spec, case["fold"])
        prefix = f"fold-{case['fold']}-"
    else:
        if spec["data"]["dataset"] == "peptides-func":
            validate_peptides_inputs(data, spec)
        else:
            validate_molhiv_inputs(data, spec)
        prefix = f"seed-{seed}-"
    root.mkdir(parents=True, exist_ok=True)
    folder = Path(mkdtemp(prefix=prefix, dir=root))
    print(f"Preflight directory {folder}", flush=True)
    sizes = data.store.num_cells[:, 0]

    def ordered(split):
        ids = data.splits[split]
        return ids[sizes[ids].argsort(stable=True)]

    train = ordered("train")
    if profile:
        ids = [int(train[round((len(train) - 1) * q)]) for q in (.25, .5, .75, .9, .95, 1.)]
    else:
        n = spec["training"]["batch_size"]
        from .spread import _DENSE_LIMIT

        small = train[:2 * n].clone()
        larger = train[sizes[train] > _DENSE_LIMIT]
        if len(larger) and int(sizes[small[-1]]) <= _DENSE_LIMIT:
            small[-1] = larger[0]
        splits = dict(train=small, val=ordered("val")[:n])
        data = replace(data, splits=splits)
        ids = torch.cat(list(splits.values())).tolist()
    report = dict(case=case, revision=plan["revision"], spec=spec, split_sha256=data.split_sha256,
                  ids=ids, nodes=sizes[ids].tolist(), device=str(device))
    print(f"Graph IDs {ids}, sizes {report['nodes']}", flush=True)
    tr._json(folder / "selection.json", report)
    inputs = dict(stages=spec["stages"], options=spec["spread"], seed=seed, revision=plan["revision"])
    start = perf_counter()
    tables = prepare_parts(folder, data.store, inputs, spec["budget"]["workers"], ids=ids)
    report["preprocessing_seconds"] = perf_counter() - start
    if profile:
        tr._json(folder / "profile.json", report)
        print(f"Training-only CPU profile: {folder / 'spread-profile.json'}", flush=True)
        return folder
    identity = tr.build_model(data.info, spec, "identity", seed)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    check = tr.smoke(data, spec, "spread", seed, device, assignments=tables)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
    report["replay_seconds"] = perf_counter() - start
    if check["initial_shared"] != tr.state_digest(identity, shared=True):
        raise RuntimeError("shared initial weights differ from identity")
    tr._json(folder / "smoke.json", dict(**report, check=check))
    print(f"SpreadEdgePool paired smoke PASS: {folder / 'smoke.json'}", flush=True)
    return folder
