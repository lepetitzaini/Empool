"""Download and convert the datasets of the given configs once (on a machine with internet).

    python scripts/prepare_data.py configs/*.yaml
    python scripts/prepare_data.py configs/molhiv.yaml workers=8

The cache goes to <root>/processed/; copy <root> to the cluster afterwards.
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from Lefschetz.data import load_spec, manifest_path  # noqa: E402
from Lefschetz.Training import Config  # noqa: E402


def main(argv: list[str]) -> None:
    paths = [a for a in argv if "=" not in a]
    extra = dict(a.split("=", 1) for a in argv if "=" in a)
    workers = int(extra.pop("workers", 0))
    verify = int(extra.pop("verify", 1000))
    for path in paths:
        cfg = Config.from_file(path, [f"{k}={v}" for k, v in extra.items()])
        start = time.time()
        spec = cfg.dataset_spec()
        data = load_spec(spec, cfg.root, workers=workers, verify=verify)
        if "mesh_ids" in data.info.options:
            repairs = data.info.options["edge_flips"]
            print(f"{len(data.info.classes)} classes, {sum(map(len, repairs.values()))} edge flips "
                  f"on {len(repairs)} meshes (see manifest)")
        if spec.balanced:
            opts = data.info.options
            print(f"{len(opts['cohort']['classes'])} types x {spec.target_count} examples, "
                  f"shared original source counts {opts['shared_source_counts']}")
        print(f"{spec.lifting} / {spec.split_protocol} -> {manifest_path(cfg.root, spec)}")
        print(f"{path}: {data!r} ({time.time() - start:.0f}s)")


if __name__ == "__main__":
    main(sys.argv[1:])
