"""Evaluate one balanced MANTRA best.pt against its original test parents and their refinements."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from Lefschetz.Generalization import evaluate_subdivisions  # noqa: E402
from Lefschetz.data.cache import atomic_path  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, help="JSON path (default subdivisions.json beside best.pt)")
    parser.add_argument("--root", help="override the data directory recorded during training")
    parser.add_argument("--device")
    parser.add_argument("--variants", nargs="+", help="e.g. v21 v22 stellar75 stellar100 barycentric")
    parser.add_argument("--subdivision-seed", type=int, default=0)
    parser.add_argument("--bary-per-type", type=int, default=100)
    parser.add_argument("--batch-size", type=int, help="barycentric always uses one parent per batch")
    parser.add_argument("--eval-mode", choices=("map", "sample"))
    parser.add_argument("--eval-copies", type=int)
    parser.add_argument("--controls", action="store_true", help="fit train-only count and Euler random forests")
    args = vars(parser.parse_args())
    output = args.pop("output") or args["checkpoint"].with_name("subdivisions.json")
    if output.suffix != ".json" or output.name in {"config.json", "summary.json"}:
        parser.error("choose a separate .json report path")
    report = evaluate_subdivisions(**args)
    with atomic_path(output) as tmp:
        tmp.write_text(json.dumps(report, allow_nan=False) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
