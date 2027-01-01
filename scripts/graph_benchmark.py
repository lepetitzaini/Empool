#!/usr/bin/env python3
"""Plan, smoke-test, run or summarize paired graph benchmarks."""
import argparse
import csv
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from empool_benchmarks.graph_protocol import BINARY, MAE, MULTILABEL, objective_for, published_cases, run_name

SPEC = ROOT / "configs/benchmarks/zinc-graph-v1.json"
EMPOOL_SPEC = SPEC.with_name("graph-empool-v1.json")
MOLHIV_SPEC = SPEC.with_name("molhiv-graph-v1.json")
PEPTIDES_SPEC = SPEC.with_name("peptides-func-graph-v1.json")
MOLECULAR_SPECS = {"molhiv": MOLHIV_SPEC, "peptides-func": PEPTIDES_SPEC}
REDDIT_SPEC = SPEC.with_name("reddit-graph-v1.json")
REDDIT_DENSE_SPEC = SPEC.with_name("reddit-graph-dense-v1.json")
REDDIT_ASAP_SPEC = SPEC.with_name("reddit-graph-asap-v1.json")
REDDIT_SPREAD_SPEC = SPEC.with_name("reddit-graph-spread-v1.json")
DENSE_SPEC = SPEC.with_name("zinc-graph-dense-v1.json")
ASAP_SPEC = SPEC.with_name("zinc-graph-asap-v1.json")
SPREAD_SPEC = SPEC.with_name("zinc-graph-spread-v1.json")
DENSE_METHODS = ("diffpool", "mincut")
METHODS = ("identity", "topk", "sag", "edge")
# The order is part of the Slurm array contract. Each TU fold or molecular seed occupies eight consecutive indices.
TU_METHODS = METHODS + DENSE_METHODS + ("asap", "spread")
TU_SPECS = {name: SPEC.with_name(f"{name}-graph-v1.json") for name in ("proteins", "nci1")}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def plan_for(spec, revision, dense=None, *, asap=None, spread=None):
    dataset = spec["data"]["dataset"]
    if dataset in MOLECULAR_SPECS or spec["protocol"] in {p.stem for p in MOLECULAR_SPECS.values()}:
        expected = MULTILABEL if dataset == "peptides-func" else BINARY
        if (dataset not in MOLECULAR_SPECS or spec != read(MOLECULAR_SPECS[dataset])
                or any(x is not None for x in (dense, asap, spread))
                or spec["data"] != dict(dataset=dataset, lifting="graph", split_protocol="official")
                or objective_for(spec) != expected or spec["seeds"] != list(range(10))):
            raise ValueError("expected a frozen molecular classification protocol without extensions")
        cases = [dict(method=m, seed=s) for s in spec["seeds"] for m in TU_METHODS]
        return dict(revision=revision, spec=spec, cases=cases)
    if dataset in TU_SPECS or spec["protocol"] in {p.stem for p in TU_SPECS.values()}:
        if (dataset not in TU_SPECS or spec != read(TU_SPECS[dataset])
                or any(x is not None for x in (dense, asap, spread))):
            raise ValueError("expected the frozen PROTEINS or NCI1 protocol without extensions")
        return dict(revision=revision, spec=spec, cases=published_cases(spec, TU_METHODS))
    if spec["protocol"] == "reddit-graph-v1" and spec != read(REDDIT_SPEC):
        raise ValueError("changed REDDIT-BINARY v1 protocol requires a new protocol name")
    if spec["protocol"] == "reddit-graph-v1" and asap is not None:
        if (dense is not None or spread is not None or asap != read(REDDIT_ASAP_SPEC)
                or asap["budget"] != dict(seconds=86400)):
            raise ValueError("expected frozen REDDIT-BINARY ASAP extension")
        methods = {**spec["sparse_methods"], "asap": asap["asap"]}
        extended = {**spec, "sparse_methods": methods, "budget": asap["budget"]}
        return dict(revision=revision, spec=extended, cases=published_cases(extended, ("asap",)))
    if spec["protocol"] == "reddit-graph-v1" and spread is not None:
        if (dense is not None or asap is not None or spread != read(REDDIT_SPREAD_SPEC)
                or spread["budget"] != dict(seconds=86400, workers=4)):
            raise ValueError("expected frozen REDDIT-BINARY exact SpreadEdgePool extension")
        return dict(revision=revision, spec={**spec, **spread}, cases=published_cases(spec, ("spread",)))
    if spec["protocol"] == "reddit-graph-v1" and dense is not None:
        if (dense != read(REDDIT_DENSE_SPEC) or set(dense) != {"dense_methods", "budget"}
                or set(dense["dense_methods"]) != set(DENSE_METHODS)
                or dense["budget"] != dict(seconds=86400)):
            raise ValueError("expected frozen REDDIT-BINARY dense extension")
        extended = {**spec, **dense}
        return dict(revision=revision, spec=extended, cases=published_cases(extended, DENSE_METHODS))
    if spec["protocol"] != "zinc-graph-v1":
        if any(x is not None for x in (dense, asap, spread)) or set(spec["sparse_methods"]) != set(METHODS):
            raise ValueError("expected the four sparse methods without ZINC extensions")
        return dict(revision=revision, spec=spec, cases=published_cases(spec, METHODS))
    if (objective_for(spec) != MAE or spec["seeds"] != [0, 1, 2, 3]
            or set(spec["sparse_methods"]) != set(METHODS)
            or spec["data"] != dict(dataset="zinc", lifting="graph", split_protocol="official")):
        raise ValueError("expected frozen ZINC graph v1 protocol")
    methods = METHODS
    if spread is not None:
        if dense is not None or asap is not None or set(spread) != {"spread"}:
            raise ValueError("expected a separate SpreadEdgePool suite")
        spec = {**spec, **spread}
        methods = ("spread",)
    elif asap is not None:
        if dense is not None or set(asap) != {"asap"}:
            raise ValueError("expected a separate ASAP suite")
        spec = {**spec, "sparse_methods": {**spec["sparse_methods"], **asap}}
        methods = ("asap",)
    elif dense is not None:
        if set(dense) != set(DENSE_METHODS):
            raise ValueError("expected DiffPool and MinCutPool")
        spec = {**spec, "dense_methods": dense}
        methods = DENSE_METHODS
    return dict(revision=revision, spec=spec,
                cases=[dict(method=m, seed=s) for s in spec["seeds"] for m in methods])


def empool_plan(path, revision, *, local=False):
    """Use the identity arm's exact fold/seed pairs without renumbering old arrays."""
    if path not in (SPEC, REDDIT_SPEC, *TU_SPECS.values(), *MOLECULAR_SPECS.values()):
        raise ValueError("select a frozen graph dataset for --empool")
    plan = plan_for(read(path), revision)
    spec = plan["spec"]
    spec["empool"] = read(EMPOOL_SPEC)
    if path == REDDIT_SPEC:
        # Same cumulative allocation as the other REDDIT extension suites.
        spec["budget"] = read(REDDIT_ASAP_SPEC)["budget"]
    if local:
        # CPU runs are separately labelled and cannot share a GPU plan.
        spec["local_cpu"] = True
        spec.pop("budget", None)
    plan["cases"] = [dict(c, method="empool") for c in plan["cases"] if c["method"] == "identity"]
    if len(plan["cases"]) != len(spec["seeds"]):
        raise ValueError("missing paired identity case")
    return plan


def collect(root, plan):
    from filelock import FileLock

    from empool_benchmarks.graph_budget import total_seconds

    metric = objective_for(plan["spec"]).metric
    test_key, best_key = f"test_{metric}", f"best_val_{metric}"
    mean_key = f"mean_{test_key}"
    rows, groups = [], []
    with FileLock(str(root / ".status.lock")):
        for i, case in enumerate(plan["cases"]):
            folder = root / run_name(**case)
            summary = folder / "summary.json"
            failure = folder / "failure.json"
            metrics = folder / "metrics.jsonl"
            row = dict(index=i, **case, status="pending", epochs=0, best_epoch=None,
                       **{best_key: None, test_key: None}, parameters=None, error="")
            if "fold" in case or metric in ("rocauc", "ap"):
                row["split_sha256"] = ""
            peaks = []
            if metrics.exists():
                for line in metrics.read_text(encoding="utf-8").splitlines(keepends=True):
                    if line.endswith("\n"):
                        epoch = json.loads(line)
                        row["epochs"] = epoch["epoch"]
                        if epoch.get("train_peak_allocated_bytes") is not None:
                            peaks.append(epoch["train_peak_allocated_bytes"])
                row["status"] = "partial"
            if "budget" in plan["spec"]:
                path = folder / "budget.json"
                record = read(path) if path.exists() else {"status": "pending"}
                progress = folder / "progress.json"
                row.update(seconds=total_seconds(record), attempts=len(record.get("attempts", [])),
                           peak_train_bytes=max(peaks, default=None),
                           **{f"{k}_seconds": record.get("phase_seconds", {}).get(k, 0.)
                              for k in ("preprocessing", "training", "evaluation")})
                detail = ""
                if "spread" in plan["spec"]:
                    # Keep the CSV schema uniform across a mixed array.
                    row["graphs"] = None
                    if case["method"] == "spread":
                        row["graphs"] = read(progress)["completed"] if progress.exists() else 0
                        detail = f"graphs={row['graphs']} "
                if record["status"] != "done":
                    row.update(status=record["status"], error=record.get("reason", ""))
                    rows.append(row)
                    print(f"{i:2} {folder.name} {row['status']} {detail}"
                          f"epoch={row['epochs']} seconds={row['seconds']:.1f} {row['error']}")
                    continue
                if not summary.exists():
                    raise ValueError(f"missing completed summary: {folder}")
            if failure.exists():
                row.update(status="failed", error=read(failure)["error"])
            elif summary.exists():
                result = read(summary)
                if "fold" in case:
                    manifest = read(root / f"fold-{case['fold']}.json")
                    if (manifest["fold"] != case["fold"] or any(result.get(k) != v for k, v in case.items())
                            or result.get("split_sha256") != manifest["split_sha256"]):
                        raise ValueError(f"summary disagrees with planned case: {folder}")
                    row["split_sha256"] = result["split_sha256"]
                elif metric in ("rocauc", "ap"):
                    environment = read(root / "environment.json")
                    if (any(result.get(k) != v for k, v in case.items()) or not result.get("split_sha256")
                            or result["split_sha256"] != environment["split_sha256"]
                            or environment["spec"] != plan["spec"] or environment["revision"] != plan["revision"]
                            or not all(0 <= result[k] <= 1 for k in (test_key, best_key))):
                        name = "MolHIV" if metric == "rocauc" else "Peptides-func"
                        raise ValueError(f"summary disagrees with {name} plan: {folder}")
                    row["split_sha256"] = result["split_sha256"]
                row.update(status="done", **{k: result[k] for k in
                           ("epochs", "best_epoch", best_key, test_key, "parameters")})
            rows.append(row)
            print(f"{i:2} {folder.name:12} {row['status']:8} epoch {row['epochs']:4} "
                  f"test {metric.upper()} {row[test_key]} {row['error']}")
        for method in dict.fromkeys(c["method"] for c in plan["cases"]):
            scores = [r[test_key] for r in rows if r["method"] == method and r["status"] == "done"]
            complete = len(scores) == sum(c["method"] == method for c in plan["cases"])
            group = {"method": method, "completed": len(scores),
                     mean_key: statistics.mean(scores) if complete else None,
                     "sample_std": statistics.stdev(scores) if complete else None}
            groups.append(group)
            if complete:
                print(f"{method}: {group[mean_key]:.6f} +/- {group['sample_std']:.6f}")
        for name, content in (("results", rows), ("aggregate", groups)):
            tmp = root / (name + ".csv.tmp")
            with tmp.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(content[0]))
                writer.writeheader()
                writer.writerows(content)
            tmp.replace(root / (name + ".csv"))
    return rows


def load_case(spec, case, root):
    from Lefschetz.data import load

    options = spec["data"].copy()
    name = options.pop("dataset")
    if "fold" in case:
        options["fold"] = case["fold"]
    data = load(name, root=root, **options)
    counts = [len(data.splits[k]) for k in ("train", "val", "test")]
    if name == "zinc":
        if counts != [10000, 1000, 1000] or data.info.in_channels != [[28], 0] or not data.split_sha256:
            raise ValueError("unexpected ZINC graph cache or splits")
    elif name == "molhiv":
        from empool_benchmarks.graph.preflight import validate_molhiv_inputs

        if min(counts) < 1 or sum(counts) != 41127 or len(data.store) != 41127:
            raise ValueError("unexpected ogbg-molhiv cache or split sizes")
        validate_molhiv_inputs(data, spec)
    elif name == "peptides-func":
        from empool_benchmarks.graph.preflight import validate_peptides_inputs

        if min(counts) < 1 or sum(counts) != 15535 or len(data.store) != 15535:
            raise ValueError("unexpected Peptides-func cache or split sizes")
        validate_peptides_inputs(data, spec)
    else:
        from Lefschetz.data.adapters.tu import SOURCES

        if (not data.split_sha256 or min(counts) < 1 or sum(counts) != SOURCES[name].graphs
                or data.info.options.get("fold") != case["fold"] or data.info.out_channels != 2):
            raise ValueError("unexpected TU graph cache or splits")
        if name in TU_SPECS:
            from empool_benchmarks.graph.preflight import validate_tu_inputs

            validate_tu_inputs(data, spec, case["fold"])
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for name in ("plan", "status", "run", "smoke", "profile", "reconcile"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--empool", action="store_true",
                         help="separate Empool cases on the selected graph dataset (default ZINC)")
        cmd.add_argument("--local", action="store_true",
                         help="CPU-only Empool experiment in a separate root, without GPU allocation limits")
        suite = cmd.add_mutually_exclusive_group()
        for option in ("dense", "asap", "spread"):
            suite.add_argument("--" + option, dest="suite", action="store_const", const=option,
                               help=f"use the separate {option} suite")
        suite.add_argument("--reddit-dense", dest="suite", action="store_const", const="reddit-dense",
                           help="DiffPool and MinCutPool on ten published REDDIT-BINARY folds")
        suite.add_argument("--reddit-asap", dest="suite", action="store_const", const="reddit-asap",
                           help="weighted ASAP on ten published REDDIT-BINARY folds")
        suite.add_argument("--reddit-spread", dest="suite", action="store_const", const="reddit-spread",
                           help="exact REDDIT-BINARY SpreadEdgePool on ten published folds")
        suite.add_argument("--molhiv", dest="spec", action="store_const", const=MOLHIV_SPEC,
                           help="all eight baselines with paired seeds on the official scaffold split")
        suite.add_argument("--peptides-func", dest="spec", action="store_const", const=PEPTIDES_SPEC,
                           help="eight baselines with paired seeds on the official Peptides-func split")
        for dataset, path in TU_SPECS.items():
            suite.add_argument("--" + dataset, dest="spec", action="store_const", const=path,
                               help=f"all eight baselines on ten published {dataset.upper()} folds")
        suite.add_argument("--spec", type=Path, help="graph protocol JSON (defaults to ZINC)")
        suite.add_argument("--reddit", dest="spec", action="store_const", const=REDDIT_SPEC,
                           help="use the REDDIT-BINARY v1 sparse benchmark")
        if name == "smoke":
            cmd.add_argument("--pilot-epochs", type=int, default=0, metavar="N",
                              help="after paired smoke, train N epochs per method (1..10)")
            cmd.add_argument("--methods", nargs="+", choices=TU_METHODS,
                             help="restrict PROTEINS, NCI1, MolHIV or Peptides-func smoke and pilot only")
        if name in ("smoke", "profile"):
            group = cmd.add_mutually_exclusive_group()
            group.add_argument("--fold", type=int, help="published fold (default 0)")
            group.add_argument("--seed", type=int, help="MolHIV or Peptides-func training seed (default 0)")
        if name not in ("smoke", "profile"):
            cmd.add_argument("--root", type=Path)
        if name in ("smoke", "run", "profile"):
            cmd.add_argument("--data-root", default="data")
        if name in ("smoke", "run"):
            cmd.add_argument("--device", choices=("cpu", "cuda"))
        if name in ("run", "reconcile"):
            cmd.add_argument("--index", type=int, required=True)
    args = parser.parse_args()
    if args.local and (not args.empool or getattr(args, "device", None) == "cuda"):
        parser.error("--local requires --empool and uses CPU")
    if args.empool and (args.suite or args.action == "profile" or getattr(args, "methods", None)):
        parser.error("--empool is a separate suite. Select a dataset only.")
    if args.action in ("run", "smoke"):
        args.device = "cpu" if args.local else (args.device or "cuda")
    reddit_spread = args.suite == "reddit-spread"
    if args.action == "profile":
        args.device = "cpu"
    if reddit_spread and getattr(args, "pilot_epochs", 0):
        parser.error("use profile --reddit-spread for the isolated CPU profile")
    configs = {None: SPEC, "dense": DENSE_SPEC, "asap": ASAP_SPEC,
               "reddit-dense": REDDIT_DENSE_SPEC, "reddit-asap": REDDIT_ASAP_SPEC,
               "spread": SPREAD_SPEC, "reddit-spread": REDDIT_SPREAD_SPEC}
    config = args.spec or configs[args.suite]
    if args.action not in ("smoke", "profile") and args.root is None:
        stem = config.stem
        if args.empool:
            stem = stem.removesuffix("-v1") + "-empool-v1" + ("-cpu" if args.local else "")
        args.root = Path("runs") / stem
    if args.action == "status":
        saved = read(args.root / "plan.json")
        if args.empool:
            if saved != empool_plan(config, saved["revision"], local=args.local):
                parser.error("status root belongs to a different Empool plan")
        elif ((args.spec in TU_SPECS.values() or args.spec in MOLECULAR_SPECS.values())
              and saved["spec"] != read(args.spec)):
            parser.error("status root belongs to a different protocol")
        collect(args.root, saved)
        return
    revision = os.environ.get("EMPOOL_GRAPH_SNAPSHOT") or subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if not os.environ.get("EMPOOL_GRAPH_SNAPSHOT") and args.action in ("run", "plan"):
        dirty = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "src", "scripts/graph_benchmark.py",
                                "configs/benchmarks"], cwd=ROOT)
        if dirty.returncode:
            parser.error("commit benchmark changes before creating or running a plan")
    if args.empool:
        plan = empool_plan(config, revision, local=args.local)
    elif args.suite and args.suite.startswith("reddit-"):
        extension = {args.suite.removeprefix("reddit-"): read(config)}
        plan = plan_for(read(REDDIT_SPEC), revision, **extension)
    else:
        extension = {args.suite: read(config)} if args.suite else {}
        plan = plan_for(read(args.spec or SPEC), revision, **extension)
    spec = plan["spec"]
    molecular = spec["data"]["dataset"] in MOLECULAR_SPECS
    paired = molecular or spec["data"]["dataset"] in TU_SPECS
    if args.action in ("smoke", "profile") and args.seed is not None:
        if not (molecular or (args.empool and config == SPEC)) or args.seed not in spec["seeds"]:
            parser.error("--seed requires a planned MolHIV, Peptides-func or graph Empool ZINC seed")
    if args.action == "reconcile" and "budget" not in spec:
        parser.error("reconcile requires a budgeted graph suite")
    if args.action == "profile" and not (reddit_spread or paired):
        parser.error("profile requires --reddit-spread, --proteins, --nci1, --molhiv or --peptides-func")
    if args.action in ("smoke", "profile") and args.fold is not None:
        if not any(c.get("fold") == args.fold for c in plan["cases"]):
            parser.error("fold outside plan")
    if args.action == "smoke":
        if args.methods and (not paired or len(set(args.methods)) != len(args.methods)):
            parser.error("--methods requires unique methods and --proteins, --nci1, --molhiv or --peptides-func")
        if args.pilot_epochs and (not (paired or args.empool or spec["protocol"] == "reddit-graph-v1")
                                  or not 1 <= args.pilot_epochs <= 10):
            parser.error("--pilot-epochs requires Empool, TU, MolHIV or Peptides-func and a value in 1..10")
    if args.action == "plan":
        from filelock import FileLock

        args.root.mkdir(parents=True, exist_ok=True)
        path = args.root / "plan.json"
        with FileLock(str(args.root / ".plan.lock")):
            if path.exists() and read(path) != plan:
                parser.error("plan or commit changed. Use a new --root.")
            if not path.exists():
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
                tmp.replace(path)
        for i, case in enumerate(plan["cases"]):
            if "fold" in case:
                print(i, case["method"], case["seed"], case["fold"])
            else:
                print(i, case["method"], case["seed"])
        return
    if args.action in ("run", "reconcile"):
        if not 0 <= args.index < len(plan["cases"]):
            parser.error("index outside plan")
        if read(args.root / "plan.json") != plan:
            parser.error("checkout or config differs from plan")
        if "budget" in spec:
            from empool_benchmarks.graph_budget import reconcile, supervise

            folder = args.root / run_name(**plan["cases"][args.index])
            if args.action == "reconcile":
                reconcile(folder)
                return
            if args.device != "cuda":
                parser.error("budgeted graph production requires CUDA")
            if os.environ.get("EMPOOL_BUDGET_PARENT") != str(os.getppid()):
                command = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]]
                status = supervise(folder, spec["budget"]["seconds"], command)
                if status not in ("done", "paused"):
                    raise SystemExit(1)
                return
            try:
                execute(args, plan, reddit_spread)
            except Exception as error:
                import torch
                from empool_benchmarks.graph_budget import _save

                status = "failed"
                if isinstance(error, torch.cuda.OutOfMemoryError):
                    status = "OOM (GPU)"
                elif isinstance(error, MemoryError):
                    status = "OOM (CPU)"
                _save(folder / "outcome.json", dict(status=status, error=repr(error)))
                raise
            return
    execute(args, plan, reddit_spread)


def execute(args, plan, reddit_spread):
    spec, revision = plan["spec"], plan["revision"]
    # These must be set before importing torch or initializing any CUDA context.
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    from empool_benchmarks.graph.training import deterministic_device, fit, smoke

    device = deterministic_device(args.device)
    if "budget" in spec and args.action == "run":
        import torch

        gpu = torch.cuda.get_device_properties(device)
        if "A100" not in gpu.name or not 78 * 2**30 <= gpu.total_memory <= 81 * 2**30:
            raise RuntimeError(f"production requires an 80 GB A100, got {gpu.name} ({gpu.total_memory} bytes)")
    if args.action == "run":
        case = plan["cases"][args.index]
    else:
        case = next(c for c in plan["cases"]
                    if (args.fold is None or c.get("fold") == args.fold)
                    and (args.seed is None or c["seed"] == args.seed)
                    and (args.action != "profile" or c["method"] == "spread"))
    data = load_case(spec, case, args.data_root)
    if args.action in ("smoke", "profile"):
        dataset = spec["data"]["dataset"]
        if args.empool and dataset == "zinc":
            from empool_benchmarks.graph.preflight import _seed_preflight

            _seed_preflight(data, plan, case["seed"], device, Path("runs/zinc-empool-preflight"),
                            args.pilot_epochs, None)
            return
        if reddit_spread or args.action == "profile":
            from empool_benchmarks.graph.preflight import spread_preflight

            prefix = "reddit" if reddit_spread else dataset
            spread_preflight(data, plan, case, device, profile=args.action == "profile",
                             root=Path("runs") / f"{prefix}-spread-preflight")
            return
        if dataset in MOLECULAR_SPECS:
            from empool_benchmarks.graph.preflight import molhiv_preflight, peptides_preflight

            preflight = peptides_preflight if dataset == "peptides-func" else molhiv_preflight
            preflight(data, plan, case["seed"], device, pilot_epochs=args.pilot_epochs,
                      methods=args.methods)
            return
        if spec["protocol"] == "reddit-graph-v1" or dataset in TU_SPECS:
            from empool_benchmarks.graph.preflight import tu_preflight

            prefix = dataset if dataset in TU_SPECS else (args.suite or "reddit")
            tu_preflight(data, plan, case["fold"], device, pilot_epochs=args.pilot_epochs,
                         methods=args.methods, root=Path("runs") / f"{prefix}-preflight")
            return
        seed = case["seed"]
        shared = set()
        if args.suite in ("asap", "spread"):
            # The single-method suite still needs an independent pairing check.
            from empool_benchmarks.graph.training import build_model, state_digest

            shared.add(state_digest(build_model(data.info, spec, "identity", seed), shared=True))
        for method in dict.fromkeys(c["method"] for c in plan["cases"]):
            check = smoke(data, spec, method, seed, device)
            shared.add(check["initial_shared"])
            print(method, "PASS", check["updated"], flush=True)
        if len(shared) != 1:
            raise RuntimeError("shared initial weights differ across methods")
        return
    result = fit(data, spec, **case, device=device, root=args.root, revision=revision)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
