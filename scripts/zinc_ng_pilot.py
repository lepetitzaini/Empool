"""Reproducible ZINC RB/NG pilot matrix, for use inside an allocated GPU job.

Plan or run independent configurations, with separate log/checkpoint dirs.
No Slurm-specific partition or resource assumptions; --jobs controls local
concurrency on the visible GPU(s). Start at one, increase after profiling peak
VRAM. A run can resume using the same plan/root and existing last.pt.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

from filelock import FileLock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from Lefschetz.Training import Config


ARMS = {
    "adam": {"scorer_optimizer": "adam"},
    "ng-full": {"scorer_optimizer": "natural", "ng_fisher_mode": "full", "ng_cg_iterations": 8},
    "ng-small": {"scorer_optimizer": "natural", "ng_fisher_mode": "full", "ng_cg_iterations": 8,
                 "ng_step_size": 0.05},
    "ng-diag": {"scorer_optimizer": "natural", "ng_fisher_mode": "diagonal", "ng_cg_iterations": 8},
    "ng-cg4": {"scorer_optimizer": "natural", "ng_fisher_mode": "full", "ng_cg_iterations": 4},
}
DEFAULT_ARMS = ["adam", "ng-full", "ng-small", "ng-diag"]


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def make_plan(root, config, overrides, arms, seeds, epochs):
    root = root.resolve()
    if epochs < 1 or not arms or not seeds or len(set(arms)) != len(arms) or len(set(seeds)) != len(seeds):
        raise ValueError("positive epochs, unique nonempty arms and seeds required")
    # Identical data/model/law/gradient estimator across all arms. Only the
    # scorer optimiser and its selected NG ablations differ.
    cfg = Config.from_file(str(config), [*overrides, "estimator=rb", "copies=1", "scorer_optimizer=adam"])
    if cfg.dataset != "zinc" or not cfg.pooling or cfg.pools < 1 or not cfg.learn_scores:
        raise ValueError("pilot requires the ZINC learned-pooling configuration")
    cases = []
    for seed in seeds:
        for arm in arms:
            name = f"{arm}-s{seed}"
            run = cfg.replace(**ARMS[arm], seed=seed, epochs=epochs, name=name, resume=True,
                              out=str(root / "runs"))
            cases.append({"name": name, "arm": arm, "seed": seed, "config": asdict(run)})
    plan = {"schema": 1, "cases": cases}
    path = root / "plan.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != plan:
        raise ValueError(f"{root} already has a different plan; choose a new root")
    write_json(path, plan)
    for case in cases:
        write_json(root / "configs" / (case["name"] + ".json"), case["config"])
    return plan


def _read_json(path):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _read_metrics(path):
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    rows = []
    for i, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            # While a worker is writing, only its final line may be incomplete.
            if i != len(lines) - 1:
                raise
    return rows


def collect(root, plan):
    results = []
    for case in plan["cases"]:
        name = case["name"]
        folder = root / "runs" / name
        rows = _read_metrics(folder / "metrics.jsonl")
        last = rows[-1] if rows else {}
        summary = _read_json(folder / "summary.json") or {}
        execution = _read_json(root / "exits" / (name + ".json")) or {}
        val_rows = [r for r in rows if r.get("val_metric") is not None and math.isfinite(r["val_metric"])]
        best = min(val_rows, key=lambda r: r["val_metric"]) if val_rows else {}
        status = ("done" if summary.get("done") else "failed" if execution.get("returncode", 0)
                  else "partial" if rows else "pending")
        result = {"arm": case["arm"], "seed": case["seed"], "name": name, "status": status,
                  "epoch": last.get("epoch", 0), "target_epochs": case["config"]["epochs"],
                  "last_exit_code": execution.get("returncode"),
                  "diagnostic_available": (folder / "ng_diagnostic.json").is_file(),
                  "best_val_mae": best.get("val_metric"), "best_epoch": best.get("epoch"),
                  "last_val_mae": val_rows[-1]["val_metric"] if val_rows else None,
                  "mean_epoch_seconds": statistics.mean(r["train_time"] for r in rows) if rows else None,
                  "last_train_loss": last.get("train_loss")}
        # Report retention and the most recent NG diagnostic rates; preserve
        # the maximum actual score movement over the entire observed history.
        for key, value in last.items():
            if key.startswith(("train_kept", "val_kept", "train_ng_")):
                result[key] = (max(r.get(key, 0) for r in rows)
                               if key.endswith("_actual_score_change_max") else value)
        diagnostic = _read_json(folder / "ng_diagnostic.json")
        if diagnostic:
            for key in ("map_loss", "mean_single_draw_loss", "mean_prediction_loss"):
                result["diagnostic_" + key] = diagnostic.get(key)
            for stage, values in diagnostic["conditional_levels"].items():
                margins = values["conditioned_link_margin"]
                inclusion = values["link_inclusion"]
                for key in ("p10", "p50", "p90", "fraction_lt_minus5"):
                    result[f"diagnostic_{stage}_margin_{key}"] = margins.get(key)
                for key in ("fraction_le_0p01", "fraction_ge_0p99"):
                    result[f"diagnostic_{stage}_link_{key}"] = inclusion.get(key)
                result[f"diagnostic_{stage}_rounds_p50"] = values["cycle_popping_rounds"].get("p50")
        results.append(result)
    keys = list(dict.fromkeys(key for result in results for key in result))
    temp = root / f"results.{os.getpid()}.tmp"
    with temp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(results)
    temp.replace(root / "results.csv")
    for row in results:
        print(f"{row['name']:18s} {row['status']:8s} epoch {row['epoch']:3d}/{row['target_epochs']:<3d} "
              f"best val MAE {row['best_val_mae'] if row['best_val_mae'] is not None else '-'}", flush=True)
    return results


def _worker(root, case, diagnose, diagnostic_device):
    name = case["name"]
    folder = root / "runs" / name
    summary = _read_json(folder / "summary.json") or {}
    exit_path = root / "exits" / (name + ".json")
    exit_path.unlink(missing_ok=True)
    log = root / "logs" / (name + ".log")
    log.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    with log.open("a", encoding="utf-8", buffering=1) as fh:
        if not summary.get("done"):
            command = [sys.executable, "-u", str(REPO / "scripts" / "train.py"),
                       str(root / "configs" / (name + ".json"))]
            print(f"starting {name}", flush=True)
            completed = subprocess.run(command, cwd=REPO, env=env, stdout=fh, stderr=subprocess.STDOUT)
            code = completed.returncode
        else:
            code = 0
        # A run stopped by a configured time_limit is resumable, not complete.
        if not code and diagnose and (_read_json(folder / "summary.json") or {}).get("done"):
            checkpoint = folder / "best.pt"
            output = folder / "ng_diagnostic.json"
            if checkpoint.is_file() and not output.exists():
                command = [sys.executable, "-u", str(REPO / "scripts" / "diagnose_ng.py"),
                           str(checkpoint), "--device", diagnostic_device, "--output", str(output)]
                code = subprocess.run(command, cwd=REPO, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    write_json(exit_path, {"returncode": code})
    print(f"finished {name}: exit {code}", flush=True)
    return code


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    for action in ("plan", "run"):
        q = sub.add_parser(action)
        q.add_argument("--root", type=Path, default=Path("runs/zinc-ng-pilot"))
        q.add_argument("--config", type=Path)
        q.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
        q.add_argument("--arms", nargs="+", choices=ARMS)
        q.add_argument("--seeds", nargs="+", type=int)
        q.add_argument("--epochs", type=int)
        if action == "run":
            q.add_argument("--jobs", type=int, default=1)
            q.add_argument("--diagnose", action="store_true", help="diagnose best.pt after completed training")
            q.add_argument("--diagnostic-device", default="cpu")
    q = sub.add_parser("status")
    q.add_argument("--root", type=Path, default=Path("runs/zinc-ng-pilot"))
    args = p.parse_args()
    root = args.root.resolve()
    if args.action == "status":
        plan = _read_json(root / "plan.json")
        if plan is None:
            p.error(f"no plan at {root}")
        collect(root, plan)
        return
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / ".pilot.lock"), timeout=0):
        existing = _read_json(root / "plan.json")
        explicit = args.config is not None or args.arms is not None or args.seeds is not None or args.epochs is not None or args.set
        if existing is not None and not explicit:
            plan = existing
            # Regenerate the exact recorded configs, never silently change the
            # experiment when a resumed allocation uses only --root/--jobs.
            for case in plan["cases"]:
                write_json(root / "configs" / (case["name"] + ".json"), case["config"])
        else:
            plan = make_plan(root, args.config or REPO / "configs" / "zinc.yaml", args.set,
                             args.arms or DEFAULT_ARMS, args.seeds or [0],
                             30 if args.epochs is None else args.epochs)
        if args.action == "plan":
            collect(root, plan)
            return
        if args.jobs < 1:
            p.error("--jobs must be positive")
        with ThreadPoolExecutor(max_workers=args.jobs) as executor:
            futures = [executor.submit(_worker, root, case, args.diagnose, args.diagnostic_device)
                       for case in plan["cases"]]
            codes = [future.result() for future in futures]
        collect(root, plan)
        if any(codes):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
