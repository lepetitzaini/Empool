#!/usr/bin/env python3
"""Plan, smoke-test, run or summarize the frozen ZINC graph comparison."""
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
SPEC = ROOT / "configs/benchmarks/zinc-graph-v1.json"
DENSE_SPEC = SPEC.with_name("zinc-graph-dense-v1.json")
ASAP_SPEC = SPEC.with_name("zinc-graph-asap-v1.json")
SPREAD_SPEC = SPEC.with_name("zinc-graph-spread-v1.json")
DENSE_METHODS = ("diffpool", "mincut")
METHODS = ("identity", "topk", "sag", "edge")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def plan_for(spec, revision, dense=None, *, asap=None, spread=None):
    if (spec["protocol"] != "zinc-graph-v1" or spec["seeds"] != [0, 1, 2, 3]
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


def collect(root, plan):
    from filelock import FileLock

    rows, groups = [], []
    with FileLock(str(root / ".status.lock")):
        for i, case in enumerate(plan["cases"]):
            folder = root / f"{case['method']}-s{case['seed']}"
            summary = folder / "summary.json"
            failure = folder / "failure.json"
            metrics = folder / "metrics.jsonl"
            row = dict(index=i, **case, status="pending", epochs=0, best_epoch=None,
                       best_val_mae=None, test_mae=None, parameters=None, error="")
            if metrics.exists():
                for line in metrics.read_text(encoding="utf-8").splitlines(keepends=True):
                    if line.endswith("\n"):
                        row["epochs"] = json.loads(line)["epoch"]
                row["status"] = "partial"
            if failure.exists():
                row.update(status="failed", error=read(failure)["error"])
            elif summary.exists():
                result = read(summary)
                row.update(status="done", **{k: result[k] for k in
                           ("epochs", "best_epoch", "best_val_mae", "test_mae", "parameters")})
            rows.append(row)
            print(f"{i:2} {folder.name:12} {row['status']:8} epoch {row['epochs']:4} "
                  f"test MAE {row['test_mae']} {row['error']}")
        for method in dict.fromkeys(c["method"] for c in plan["cases"]):
            scores = [r["test_mae"] for r in rows if r["method"] == method and r["status"] == "done"]
            complete = len(scores) == len(plan["spec"]["seeds"])
            group = dict(method=method, completed=len(scores),
                         mean_test_mae=statistics.mean(scores) if complete else None,
                         sample_std=statistics.stdev(scores) if complete else None)
            groups.append(group)
            if complete:
                print(f"{method}: {group['mean_test_mae']:.6f} +/- {group['sample_std']:.6f}")
        for name, content in (("results", rows), ("aggregate", groups)):
            tmp = root / (name + ".csv.tmp")
            with tmp.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(content[0]))
                writer.writeheader()
                writer.writerows(content)
            tmp.replace(root / (name + ".csv"))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for name in ("plan", "status", "run", "smoke"):
        cmd = sub.add_parser(name)
        suite = cmd.add_mutually_exclusive_group()
        for option in ("dense", "asap", "spread"):
            suite.add_argument("--" + option, dest="suite", action="store_const", const=option,
                               help=f"use the separate {option} suite")
        if name != "smoke":
            cmd.add_argument("--root", type=Path)
        if name in ("smoke", "run"):
            cmd.add_argument("--data-root", default="data")
            cmd.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
        if name == "run":
            cmd.add_argument("--index", type=int, required=True)
    args = parser.parse_args()
    config = {"dense": DENSE_SPEC, "asap": ASAP_SPEC, "spread": SPREAD_SPEC, None: SPEC}[args.suite]
    if args.action != "smoke" and args.root is None:
        args.root = Path("runs") / config.stem
    if args.action == "status":
        collect(args.root, read(args.root / "plan.json"))
        return
    revision = os.environ.get("EMPOOL_GRAPH_SNAPSHOT") or subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if not os.environ.get("EMPOOL_GRAPH_SNAPSHOT") and args.action in ("run", "plan"):
        dirty = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "src", "scripts/graph_benchmark.py",
                                "configs/benchmarks"], cwd=ROOT)
        if dirty.returncode:
            parser.error("commit benchmark changes before creating or running a plan")
    extension = {args.suite: read(config)} if args.suite else {}
    plan = plan_for(read(SPEC), revision, **extension)
    spec = plan["spec"]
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
            print(i, case["method"], case["seed"])
        return
    if args.action == "run":
        if not 0 <= args.index < len(plan["cases"]):
            parser.error("index outside plan")
        if read(args.root / "plan.json") != plan:
            parser.error("checkout or config differs from plan")
    # These must be set before importing torch or initializing any CUDA context.
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    from Lefschetz.data import load
    from empool_benchmarks.graph.training import deterministic_device, fit, smoke

    device = deterministic_device(args.device)
    data = load("zinc", root=args.data_root, lifting="graph", split_protocol="official")
    if ([len(data.splits[k]) for k in ("train", "val", "test")] != [10000, 1000, 1000]
            or data.info.in_channels != [[28], 0] or not data.split_sha256):
        raise ValueError("unexpected ZINC graph cache or splits")
    if args.action == "smoke":
        shared = set()
        if args.suite in ("asap", "spread"):
            # The single-method suite still needs an independent pairing check.
            from empool_benchmarks.graph.training import build_model, state_digest

            shared.add(state_digest(build_model(data.info, spec, "identity", 0), shared=True))
        for method in dict.fromkeys(c["method"] for c in plan["cases"]):
            check = smoke(data, spec, method, 0, device)
            shared.add(check["initial_shared"])
            print(method, "PASS", check["updated"], flush=True)
        if len(shared) != 1:
            raise RuntimeError("shared initial weights differ across methods")
        return
    case = plan["cases"][args.index]
    result = fit(data, spec, **case, device=device, root=args.root, revision=revision)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
