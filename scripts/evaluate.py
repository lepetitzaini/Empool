"""Re-evaluate a validation-selected best.pt. Defaults to validation, never trains."""
import argparse
import hashlib
import io
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch

from _dataset_cli import write_report
from Lefschetz.Training import Config, build_model, evaluate, resolve_device
from Lefschetz.data import load_spec, loader
from Lefschetz.data.audit import check_fingerprints, preprocessing_sha256


def evaluate_checkpoint(checkpoint, *, split="val", **overrides):
    raw = Path(checkpoint).read_bytes()
    saved = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if not {"epoch", "config", "model"} <= saved.keys():
        raise ValueError("expected a validation-selected best.pt")
    allowed = {"root", "device", "eval_mode", "eval_copies", "eval_seed", "eval_batch_size"}
    if overrides.keys() - allowed:
        raise ValueError("only evaluation settings may be overridden")
    cfg = Config(**saved["config"]).replace(**{k: v for k, v in overrides.items() if v is not None})
    if cfg.eval_mode not in ("map", "sample") or cfg.eval_copies < 1 or cfg.eval_batch_size < 1:
        raise ValueError("invalid evaluation mode, copies or batch size")
    spec = cfg.dataset_spec()
    data = load_spec(spec, cfg.root)
    if split not in data.splits:
        raise ValueError(f"split {split!r} unavailable for this checkpoint")
    digest = preprocessing_sha256(data)
    missing = check_fingerprints(saved, data, digest)
    device = resolve_device(cfg.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = cfg.tf32
        torch.backends.cudnn.allow_tf32 = cfg.tf32
    model = build_model(cfg, data.info)
    model.load_state_dict(saved["model"], strict=True)
    model.to(device).eval()
    start = time.perf_counter()
    result = evaluate(model, loader(data, split, cfg.eval_batch_size), cfg, data.info, device)
    # ROC AUC and AP can be undefined on a single-class partition.
    if data.info.metric in ("rocauc", "ap") and math.isnan(result["metric"]):
        result["metric"] = None
    if any(not math.isfinite(v) for v in result.values() if v is not None):
        raise ValueError("nonfinite evaluation metrics")
    return dict(schema=1, checkpoint_sha256=hashlib.sha256(raw).hexdigest(), epoch=saved["epoch"],
                spec=asdict(spec), split=split, size=len(data.splits[split]), split_sha256=data.split_sha256,
                preprocessing_sha256=digest, unverified_fingerprints=missing, metric=data.info.metric,
                results=result, training_seed=cfg.seed, eval_seed=cfg.seed if cfg.eval_seed is None else cfg.eval_seed,
                eval_mode=cfg.eval_mode, eval_batch_size=cfg.eval_batch_size, device=str(device),
                torch_version=str(torch.__version__), seconds=time.perf_counter() - start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--split", choices=("train", "val", "test", "test_sd"), default="val")
    parser.add_argument("--root")
    parser.add_argument("--device")
    parser.add_argument("--batch-size", dest="eval_batch_size", type=int)
    parser.add_argument("--eval-mode", choices=("map", "sample"))
    parser.add_argument("--eval-copies", type=int)
    parser.add_argument("--eval-seed", type=int)
    args = vars(parser.parse_args())
    output = args.pop("output")
    report = evaluate_checkpoint(**args)
    if report["unverified_fingerprints"]:
        print("Legacy checkpoint. Verify original inputs before reporting:", report["unverified_fingerprints"],
              file=sys.stderr)
    write_report(report, output)


if __name__ == "__main__":
    main()
