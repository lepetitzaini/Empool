"""Bring-up check on a GPU: correctness guards, sampler precision, step time and peak memory.

    python scripts/gpu_check.py configs/zinc.yaml estimator=rb
    python scripts/gpu_check.py configs/peptides-func.yaml device=cuda:1 steps=30

Prints:
  1. the device;
  2. check_deterministic and TrainabilityCheck over the first steps (the re-initialisation guards);
  3. sampler precision: log P and entropy of the same MAP matchings with a float64 and a float32
     sampler (consumer GPUs run float64 at 1/32-1/64 of the float32 rate);
  4. median step time and peak memory for copies S = 4 and 8, with each sampler precision, at the
     config's batch size: whether S = 8 fits, and what float32 would save.
For rb and mc, skip exact diagnostics and measure one training trajectory.
The datasets must be prepared already (scripts/prepare_data.py).
"""
import os
import statistics
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from Lefschetz.Datasets import load, loader  # noqa: E402
from Lefschetz.Model import TrainabilityCheck, check_deterministic, count_parameters  # noqa: E402
from Lefschetz.Training import Config, Stats, build_model, resolve_device, train_step  # noqa: E402


def main(argv: list[str]) -> None:
    path = argv[0] if argv and "=" not in argv[0] else None
    extra = [a for a in argv if "=" in a]
    steps = next((int(a.split("=")[1]) for a in extra if a.startswith("steps=")), 20)
    cfg = Config.from_file(path, [a for a in extra if not a.startswith("steps=")])
    device = resolve_device(cfg.device)
    cuda = device.type == "cuda"
    if cuda:
        p = torch.cuda.get_device_properties(device)
        print(f"device: {p.name}, {p.total_memory / 2**30:.1f} GiB, capability {p.major}.{p.minor}, torch {torch.__version__}")
    else:
        print(f"device: cpu (no CUDA), torch {torch.__version__}")

    data = load(cfg.dataset, cfg.root, max_ring=cfg.max_ring, task=cfg.task, features=cfg.features,
                split_seed=cfg.split_seed, subdivide_test=cfg.subdivide_test)
    info = data.info
    batches = []
    for b in loader(data, "train", cfg.batch_size, shuffle=True, seed=0):
        batches.append(b)
        if len(batches) == steps:
            break
    torch.manual_seed(cfg.seed)
    model = build_model(cfg, info).to(device)
    print(f"{info.name}: {count_parameters(model):,} parameters; batch {cfg.batch_size}")

    # 2. guards
    val = next(iter(loader(data, "val", cfg.eval_batch_size))).to(device)
    check_deterministic(model, val.complex, val.x)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    check = TrainabilityCheck(model, opt, steps=min(steps, len(batches)))
    model.train()
    for b in batches[:check.steps]:
        b = b.to(device, non_blocking=True)
        s = train_step(model, b, cfg, info, Stats())
        opt.zero_grad(set_to_none=True)
        s.backward()
        check.before_step()
        opt.step()
        check.after_step()
    print(f"guards: deterministic eval and {check.steps} checked training steps: ok")

    # 3. precision of the first pooling layer's probabilities, same MAP matchings
    if model.one_sample is not None:
        print(f"{model.one_sample}: skipping exact log P and entropy diagnostics")
    elif model.pools:
        model.eval()
        pool = model.pools[0]
        with torch.no_grad():
            h = model.encoder(val.complex, model.embed(val.complex, val.x))
            results = {}
            for dtype in (torch.float64, torch.float32):
                pool.sampler.dtype = dtype
                sample = pool.sampler(val.complex, pool.scorer.bind(h), "map", True)
                results[dtype] = (sample.log_prob.double(), sample.entropy.double())
        pool.sampler.dtype = getattr(torch, cfg.sampler_dtype)
        (lp64, h64), (lp32, h32) = results[torch.float64], results[torch.float32]
        rel = lambda a, b: ((a - b).abs() / b.abs().clamp(min=1)).max().item()  # noqa: E731
        print(f"sampler precision (float32 vs float64, {val.complex.num_graphs} graphs): "
              f"log P max rel. error {rel(lp32, lp64):.2e}, entropy {rel(h32, h64):.2e}")

    # 4. time and memory
    print(f"{'sampler':>8s} {'S':>3s} {'ms / step':>10s} {'peak GiB':>9s}")
    for dtype in ("float64", "float32"):
        for copies in sorted({model.training_copies(s) for s in (4, 8)}):
            run = cfg.replace(copies=copies, sampler_dtype=dtype)
            for p in model.pools:
                p.sampler.dtype = getattr(torch, dtype)
            if cuda:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            times = []
            model.train()
            try:
                for b in batches:
                    b = b.to(device, non_blocking=True)
                    if cuda:
                        torch.cuda.synchronize(device)
                    t = time.perf_counter()
                    s = train_step(model, b, run, info, Stats())
                    opt.zero_grad(set_to_none=True)
                    s.backward()
                    opt.step()
                    if cuda:
                        torch.cuda.synchronize(device)
                    times.append(time.perf_counter() - t)
            except torch.cuda.OutOfMemoryError:
                print(f"{dtype:>8s} {copies:>3d} {'out of memory':>20s}")
                continue
            peak = torch.cuda.max_memory_allocated(device) / 2**30 if cuda else float("nan")
            ms = statistics.median(times[2:] if len(times) > 4 else times) * 1e3
            print(f"{dtype:>8s} {copies:>3d} {ms:>10.1f} {peak:>9.2f}")


if __name__ == "__main__":
    main(sys.argv[1:])
