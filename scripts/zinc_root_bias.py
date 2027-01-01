"""ZINC Q1.1 validation-only root bias ablation. Run from the project root."""
import argparse
import csv
import os
from pathlib import Path
import statistics
import subprocess

from graph_benchmark import ROOT, SPEC, empool_plan, load_case, read

GRID = [(0., 0.), (.5, .5), (1., 1.), (0., .5), (0., 1.)]


def folder(root, pair):
    return root / f"b1-{pair[0]:g}_b2-{pair[1]:g}"


def screen(data, spec, seed, device, source, repeats):
    import torch
    from empool_benchmarks.graph import training as tr

    saved = torch.load(source / f"empool-s{seed}" / "best.pt", map_location="cpu", weights_only=True)
    cfg = saved["config"]
    baseline = empool_plan(SPEC, cfg["revision"], local=cfg["runtime"]["device"] == "cpu")["spec"]
    if (cfg["seed"] != seed or cfg["method"] != "empool" or cfg["spec"] != baseline
            or cfg["split_sha256"] != data.split_sha256
            or cfg["preprocessing_sha256"] != tr.preprocessing_sha256(data)):
        raise ValueError("Expected an original Q1.1 Empool checkpoint with identical ZINC data")
    model = tr.build_model(data.info, spec, "empool", seed).to(device)
    model.load_state_dict(saved["model"])
    vals = []
    for draw in range(repeats):
        tr._seed(5_000_000_000 + seed * 1_000_003 + draw)
        vals.append(tr._epoch(model, data.store, data.splits["val"], spec["training"]["batch_size"], device))
    return dict(best_epoch=saved["epoch"], source_revision=cfg["revision"],
                source_digest=tr.state_digest(model), draws=vals)


def report(root, mode, grid, seeds):
    rows = []
    controls = {}
    for pair in grid:
        for seed in seeds:
            path = folder(root, pair) / f"empool-s{seed}" / "summary.json"
            if not path.exists():
                continue
            result = read(path)
            vals = result["draws"] if mode == "screen" else [result["val"]]
            mae = statistics.mean(v["mae"] for v in vals)
            if pair == GRID[0]:
                controls[seed] = mae
            rows.append(dict(beta1=pair[0], beta2=pair[1], seed=seed, epoch=result["best_epoch"],
                             val_mae=mae, delta=mae-controls[seed] if seed in controls else "",
                             b1=statistics.mean(v["nodes_vs_input"][0] for v in vals),
                             b2=statistics.mean(v["nodes_vs_input"][1] for v in vals),
                             b2_over_b1=statistics.mean(v["nodes_vs_previous"][1] for v in vals)))
    print(f"{len(rows)}/{len(grid)*len(seeds)} complete in {root}")
    if not rows:
        return
    with (root / "results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("beta1 beta2  n   val MAE      SD    paired delta   B1/input   B2/input   B2/B1")
    for pair in grid:
        group = [r for r in rows if (r["beta1"], r["beta2"]) == pair]
        if not group:
            continue
        def avg(key):
            return statistics.mean(r[key] for r in group)
        sd = statistics.stdev(r["val_mae"] for r in group) if len(group) > 1 else float("nan")
        delta = avg("delta") if all(r["delta"] != "" for r in group) else float("nan")
        print(f"{pair[0]:5g} {pair[1]:5g} {len(group):2d}  {avg('val_mae'):.5f}  {sd:.5f} "
              f"  {delta:+.5f}      {avg('b1'):7.2%}   {avg('b2'):7.2%}  {avg('b2_over_b1'):7.2%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["screen", "train"])
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--source", type=Path, default=Path("runs/zinc-graph-empool-v1-cpu"))
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--repeats", type=int, default=8, help="validation draws per checkpoint for screen")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--seed", type=int, choices=range(4))
    parser.add_argument("--bias", nargs=2, type=float, metavar=("B1", "B2"), help="one pair from the grid")
    args = parser.parse_args()
    if args.repeats < 1 or (args.bias and tuple(args.bias) not in GRID):
        parser.error(f"expected positive repeats and a pair from {GRID}")
    mode = args.mode
    label = f"screen-{args.repeats}" if mode == "screen" else "train"
    root = Path("runs") / f"zinc-root-bias-v1-{args.device}" / label
    if args.status:
        return report(root, mode, GRID, range(4))
    paths = ["src", "scripts/graph_benchmark.py", "scripts/zinc_root_bias.py", "configs/benchmarks"]
    if subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *paths], cwd=ROOT).returncode:
        parser.error("commit the patch before running")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    os.environ.update(CUBLAS_WORKSPACE_CONFIG=":4096:8", NVIDIA_TF32_OVERRIDE="0")
    from empool_benchmarks.graph import training as tr
    device = tr.deterministic_device(args.device)
    plan = empool_plan(SPEC, revision, local=args.device == "cpu")
    spec = plan["spec"]
    data = load_case(spec, plan["cases"][0], args.data_root)
    root.mkdir(parents=True, exist_ok=True)
    manifest = dict(plan=plan, grid=[list(p) for p in GRID], device=args.device, mode=mode,
                    split=data.split_sha256, preprocessing=tr.preprocessing_sha256(data))
    if mode == "screen":
        manifest.update(source=str(args.source.resolve()), repeats=args.repeats)
    tr._bind(root / "plan.json", manifest)
    for seed in spec["seeds"]:
        if args.seed is not None and seed != args.seed:
            continue
        for pair in GRID:
            if args.bias and tuple(args.bias) != pair:
                continue
            print(f"{mode} seed={seed} bias={pair}", flush=True)
            cfg = {**spec, "empool": dict(spec["empool"], root_bias=list(pair), validation_only=True)}
            dest = folder(root, pair)
            if mode == "train":
                tr.fit(data, cfg, "empool", seed, device, dest, revision)
            else:
                summary = dest / f"empool-s{seed}" / "summary.json"
                summary.parent.mkdir(parents=True, exist_ok=True)
                tr._json(summary, screen(data, cfg, seed, device, args.source, args.repeats))
        report(root, mode, GRID, spec["seeds"])


if __name__ == "__main__":
    main()
