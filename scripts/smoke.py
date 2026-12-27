"""Run two pooling blocks on small synthetic complexes of dimensions 1 to 3.

From the project root, use
    uv run --locked --extra cpu python scripts/smoke.py
    uv run --locked --extra cuda python scripts/smoke.py --device cuda

Each toy batch pairs a d-simplex with the boundary of a (d+1)-simplex.
They differ in size. Loss is an optimization diagnostic only.
No benchmark data, checkpoints or network access are needed after setup.
"""
import argparse
import itertools
from statistics import mean
from typing import get_args

import torch

from Lefschetz.Datasets import Batch, DatasetInfo
from Lefschetz.FeaturePooling import PoolingMode
from Lefschetz.Homology import homology_z, unbatch
from Lefschetz.Lifting import simplicial_complex
from Lefschetz.MuLefschetzComplex import MuLefschetzComplex
from Lefschetz.Reduction import reduce
from Lefschetz.Training import Config, Stats, build_model, train_step


def run(d, device, steps, estimator, message_passing="cellular", feature_pooling="legacy", relevance_dim=16):
    torch.manual_seed(127)
    examples = [
        simplicial_complex([tuple(range(d + 1))])[0],
        simplicial_complex(list(itertools.combinations(range(d + 2), d + 1)))[0],
    ]
    truth = [homology_z(c) for c in examples]
    info = DatasetInfo("smoke", d, [0] * (d + 1), 1, "binary", "bce", "rocauc", True)
    cx = MuLefschetzComplex.disjoint_union(examples)
    batch = Batch(cx, [None] * (d + 1), torch.tensor([[0.], [1.]]), torch.arange(2)).to(device)
    cfg = Config(channels=16, pools=2, copies=4, device=str(device), jk="last",
                 estimator=estimator, rule="mu", message_passing=message_passing,
                 feature_pooling=feature_pooling, relevance_dim=relevance_dim)
    model = build_model(cfg, info).to(device).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    history = []
    hits = [0] * cfg.pools
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        stats = Stats()
        surrogate = train_step(model, batch, cfg, info, stats)
        surrogate.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        if not grads or not torch.isfinite(surrogate) or not torch.isfinite(
                torch.cat([g.flatten() for g in grads])).all():
            raise RuntimeError(f"{d}D step {step}: no gradients or nonfinite surrogate/gradients")
        for k, pool in enumerate(model.pools):
            hits[k] += int(any(p.grad is not None and p.grad.abs().sum() > 0
                               for p in pool.scorer.parameters()))
        optimizer.step()
        history.append(stats.mean()["loss"])
    if not all(hits):
        raise RuntimeError(f"{d}D scorer gradient checks failed: {hits}")

    model.eval()
    with torch.no_grad():
        copies = 8
        out = model(batch.complex, batch.x, mode="sample", copies=copies)
        if len(out.samples) != cfg.pools or not torch.isfinite(out.prediction).all():
            raise RuntimeError(f"{d}D missing samples or nonfinite prediction")
        sizes = [sum(cx.num_cells) * copies]
        for k, sample in enumerate(out.samples, 1):
            sample.matching.validate()
            reduced = reduce(sample.matching).complex
            reduced.validate()
            if [homology_z(c) for c in unbatch(reduced)] != truth * copies:
                raise RuntimeError(f"{d}D integral homology mismatch at block {k}")
            sizes.append(sum(reduced.num_cells))
    window = min(5, steps // 2)
    start, end = mean(history[:window]), mean(history[-window:])
    print(f"{d}D  mean BCE (first/last {window}) {start:.4f} -> {end:.4f}  "
          f"steps with nonzero scorer gradients {hits}/{steps}  cells {sizes}  H_Z OK", flush=True)
    if end >= start:
        print("  Check training: loss did not fall on this draw. Loss is a noisy diagnostic.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", help="cpu, cuda, or cuda:0, etc.")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--estimator", choices=("rb", "mc", "rloo"), default="rloo")
    parser.add_argument("--message-passing", choices=("cellular", "flow", "flow_unit"), default="cellular")
    parser.add_argument("--feature-pooling", choices=get_args(PoolingMode), default="legacy")
    parser.add_argument("--relevance-dim", type=int, default=16)
    args = parser.parse_args()
    device = torch.device(args.device)
    if args.steps < 2:
        parser.error("--steps must be at least 2. Use 40 for the reference run.")
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable in this Python environment.")
    torch.set_num_threads(1)
    print("PyTorch", torch.__version__, "device", device, "estimator", args.estimator,
          args.message_passing, args.feature_pooling, flush=True)
    if device.type == "cuda":
        print(torch.cuda.get_device_name(device))
        torch.cuda.reset_peak_memory_stats(device)
    for dim in (1, 2, 3):
        run(dim, device, args.steps, args.estimator, args.message_passing,
            args.feature_pooling, args.relevance_dim)
    if device.type == "cuda":
        print(f"Peak PyTorch allocation {torch.cuda.max_memory_allocated(device) / 2**20:.1f} MiB")
    print("PASS  Two sampled reductions, finite gradients and preserved integral homology on toy inputs.")
