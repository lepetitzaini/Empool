"""Shared config parsing and JSON output for the dataset tools."""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from Lefschetz.Training import Config  # noqa: E402
from Lefschetz.data import load_spec, manifest_path  # noqa: E402
from Lefschetz.data.audit import describe  # noqa: E402
from Lefschetz.data.cache import atomic_path, cache_path  # noqa: E402


def write_report(report, output):
    raw = json.dumps(report, indent=2, allow_nan=False)
    if output is None:
        print(raw)
    else:
        if output.suffix != ".json" or output.name in {"config.json", "summary.json"}:
            raise ValueError("choose a separate .json report path")
        with atomic_path(output) as tmp:
            tmp.write_text(raw + "\n", encoding="utf-8")
        print(output)


def run(description, action=None, *, prepare=False, subdivisions=False, argv=None):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("inputs", nargs="+", help="one or more YAML configs followed by key=value overrides")
    parser.add_argument("--output", type=Path, help="write an atomic JSON report")
    if subdivisions:
        parser.add_argument("--variants", nargs="+")
        parser.add_argument("--subdivision-seed", type=int, default=0)
        parser.add_argument("--bary-per-type", type=int, default=100)
    args = parser.parse_args(argv)
    paths = [p for p in args.inputs if "=" not in p]
    if not paths:
        parser.error("supply at least one YAML config")
    overrides = dict(item.split("=", 1) for item in args.inputs if "=" in item)
    workers = int(overrides.pop("workers", 0))
    verify = int(overrides.pop("verify", 1000))
    if workers < 0 or verify < -1:
        parser.error("require workers >= 0 and verify >= -1")
    reports = []
    for path in paths:
        cfg = Config.from_file(path, [f"{k}={v}" for k, v in overrides.items()])
        spec = cfg.dataset_spec()
        cache = cache_path(cfg.root, spec)
        warm = cache.is_file()
        if not prepare and not (warm and manifest_path(cfg.root, spec).is_file()):
            raise FileNotFoundError(f"prepare {path} with scripts/prepare_data.py and the same overrides first")
        start = time.perf_counter()
        data = load_spec(spec, cfg.root, workers=workers, verify=verify)
        elapsed = time.perf_counter() - start
        if prepare:
            opts = data.info.options
            if "mesh_ids" in opts:
                repairs = opts["edge_flips"]
                print(f"{len(data.info.classes)} classes, {sum(map(len, repairs.values()))} edge flips "
                      f"on {len(repairs)} meshes (see manifest)")
            if spec.balanced:
                print(f"{len(opts['cohort']['classes'])} types x {spec.target_count} examples, "
                      f"shared original source counts {opts['shared_source_counts']}")
            print(f"{spec.lifting} / {spec.split_protocol} -> {manifest_path(cfg.root, spec)}")
            print(f"{path}: {data!r} ({elapsed:.2f}s, {'cache hit' if warm else 'prepared'})")
            if args.output is None:
                del data
                continue
        extra = action(data, cfg, args) if action else {}
        reports.append(dict(config=path, cache_hit=warm, load_seconds=elapsed,
                            preprocessing_seconds=None if warm else elapsed,
                            **describe(data, spec, cfg.root), **extra))
        del data
    if reports:
        write_report(dict(schema=1, datasets=reports), args.output)
