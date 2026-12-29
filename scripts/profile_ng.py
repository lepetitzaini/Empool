"""Profile one real training configuration on a prepared dataset (no checkpoint writes).

Example:
  python scripts/profile_ng.py configs/zinc.yaml estimator=rb scorer_optimizer=natural --output runs/ng-profile.json

The uninstrumented throughput measurement and instrumented stage breakdown are
separate. All times exclude data transfer/loading; peak memory includes the
resident model, gradients, optimizer state, and batches. No LR scheduler or
startup trainability guard is run in this short constant-LR profile.
"""
import argparse
from dataclasses import asdict
import itertools
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from Lefschetz.data import load_spec, loader
from Lefschetz.NGProfiling import StageProfiler, distribution
from Lefschetz.Training import Config, Stats, _seed, build_model, build_optimizer, optimization_step, resolve_device


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _memory(device):
    if device.type != "cuda":
        return None
    return {"peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)}


def profile(cfg, *, warmup=3, steps=8, breakdown_steps=3):
    if warmup < 0 or steps < 1 or breakdown_steps < 0:
        raise ValueError("require warmup >= 0, steps >= 1, breakdown_steps >= 0")
    device = resolve_device(cfg.device)
    cuda = device.type == "cuda"
    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = cfg.tf32
        torch.backends.cudnn.allow_tf32 = cfg.tf32
    _seed(cfg.seed)
    data = load_spec(cfg.dataset_spec(), cfg.root)
    # The same seed/split and loader order for Adam and NG; preload a small
    # fixed sequence on CPU, without materialising the whole dataset on GPU.
    n = warmup + steps + breakdown_steps
    batches = list(itertools.islice(loader(data, "train", cfg.batch_size, shuffle=True, seed=cfg.seed), n))
    if not batches:
        raise ValueError("empty training split")
    stream = itertools.cycle(batches)
    _seed(cfg.seed)  # independent of dataset loading and DataLoader iterator construction
    model = build_model(cfg, data.info).to(device).train()
    optimizer = build_optimizer(cfg, model)
    for _ in range(warmup):
        batch = next(stream).to(device)
        optimization_step(model, batch, cfg, data.info, Stats(), optimizer)
    _sync(device)
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    stats, times, graphs = Stats(), [], 0
    for _ in range(steps):
        batch = next(stream).to(device)
        _sync(device)
        start = time.perf_counter()
        optimization_step(model, batch, cfg, data.info, stats, optimizer)
        _sync(device)
        times.append((time.perf_counter() - start) * 1e3)
        graphs += batch.complex.num_graphs
    throughput = {"step_ms": distribution(times), "graphs_per_second": 1000 * graphs / sum(times),
                  "memory": _memory(device), "stats": stats.mean()}

    breakdown = None
    if breakdown_steps:
        recorder = StageProfiler(device)
        stats = Stats()
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
        for _ in range(breakdown_steps):
            batch = next(stream).to(device)
            _sync(device)
            optimization_step(model, batch, cfg, data.info, stats, optimizer, profiler=recorder)
            _sync(device)
        breakdown = {**recorder.report(), "memory": _memory(device), "stats": stats.mean()}
    return {"schema": 1, "config": asdict(cfg),
            "device": str(device), "device_name": torch.cuda.get_device_name(device) if cuda else "CPU",
            "torch_version": str(torch.__version__), "split_sha256": data.split_sha256,
            "warmup_steps": warmup, "throughput_steps": steps, "breakdown_steps": breakdown_steps,
            "throughput": throughput, "breakdown": breakdown}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", nargs="?", default="configs/zinc.yaml")
    parser.add_argument("overrides", nargs="*", help="Training Config key=value overrides")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--breakdown-steps", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cfg = Config.from_file(args.config, args.overrides)
    result = profile(cfg, warmup=args.warmup, steps=args.steps, breakdown_steps=args.breakdown_steps)
    encoded = json.dumps(result, indent=2, allow_nan=False)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)


if __name__ == "__main__":
    main()
