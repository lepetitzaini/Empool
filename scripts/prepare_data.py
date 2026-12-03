"""Download and convert the datasets of the given configs once (on a machine with internet).

    python scripts/prepare_data.py configs/*.yaml
    python scripts/prepare_data.py configs/molhiv.yaml workers=8

The cache goes to <root>/processed/; copy <root> to the cluster afterwards.
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from Lefschetz.Datasets import load  # noqa: E402
from Lefschetz.Training import Config  # noqa: E402


def main(argv: list[str]) -> None:
    paths = [a for a in argv if "=" not in a]
    extra = dict(a.split("=", 1) for a in argv if "=" in a)
    workers = int(extra.pop("workers", 0))
    for path in paths:
        cfg = Config.from_file(path, [f"{k}={v}" for k, v in extra.items()])
        start = time.time()
        data = load(cfg.dataset, cfg.root, max_ring=cfg.max_ring, task=cfg.task, features=cfg.features,
                    split_seed=cfg.split_seed, subdivide_test=cfg.subdivide_test, workers=workers)
        print(f"{path}: {data!r} ({time.time() - start:.0f}s)")


if __name__ == "__main__":
    main(sys.argv[1:])
