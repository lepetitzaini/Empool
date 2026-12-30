#!/usr/bin/env python3
"""Replay all ZINC SpreadEdgePool assignments on CPU without writing to any run."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch

from Lefschetz.data import load
from Lefschetz.data.audit import preprocessing_sha256
from empool_benchmarks.graph.spread import prepare_spread
from empool_benchmarks.graph.training import _digest_tensors


def check_seed(folder, store, seed, topology, preprocessing, split, backend):
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    spec = config["spec"]
    if (config["method"] != "spread" or config["seed"] != seed
            or spec["data"] != dict(dataset="zinc", lifting="graph", split_protocol="official")
            or spec["stages"] != 2 or spec["spread"] != dict(ratio=0.5, max_nodes=64)
            or config["preprocessing_sha256"] != preprocessing or config["split_sha256"] != split):
        raise ValueError(f"{folder}: incompatible historical run or dataset")
    saved = torch.load(folder / "spread.pt", map_location="cpu", weights_only=True)
    expected = dict(seed=seed, revision=config["revision"], stages=spec["stages"],
                    options=spec["spread"], topology_sha256=topology)
    if (saved["inputs"] != expected or len(saved["tables"]) != spec["stages"]
            or not _digest_tensors(saved["tables"]) == saved["sha256"] == config["spread_sha256"]):
        raise ValueError(f"{folder}: historical cache or topology mismatch")

    fresh = prepare_spread(store, seed, spec["stages"], **spec["spread"], backend=backend)
    for stage, (prior, current) in enumerate(zip(saved["tables"], fresh), 1):
        if prior.shape != current.shape or prior.dtype != current.dtype:
            raise ValueError(f"{folder}: stage {stage} table shape or dtype changed")
        mismatch = (prior != current).any(dim=1).nonzero().flatten()
        print(f"seed={seed} stage={stage} changed_graphs={len(mismatch)}/{len(store)} "
              f"first_ids={mismatch[:8].tolist()}", flush=True)
    return _digest_tensors(fresh) == config["spread_sha256"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/zinc-graph-spread-v1"))
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--backend", choices=("auto", "incremental"), default="auto",
                        help="auto replays the frozen protocol; incremental is a separate diagnostic")
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = load("zinc", root=args.data_root, lifting="graph", split_protocol="official")
    store = data.store
    if len(store) != 12000 or not data.split_sha256:
        raise ValueError("expected ZINC-12k with official splits")
    topology = _digest_tensors((store.num_cells, store.inc_ptr[1], store.mu_index[1]))
    preprocessing = preprocessing_sha256(data)
    matches = [check_seed(args.root / f"spread-s{seed}", store, seed, topology,
                          preprocessing, data.split_sha256, args.backend) for seed in range(4)]
    print(f"{args.backend}: {sum(matches)}/4 matching two-stage digests")
    if not all(matches):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
