"""Fresh fixed-subset ZINC diagnostics from a trusted local best.pt or last.pt.

No training or auxiliary forests. MAP and several main draws are evaluated on
the same validation (or train) subset. Inclusion probabilities are analytical
under each actual main-history conditional law, not empirical draw frequencies.
"""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from Lefschetz.data import load_spec
from Lefschetz.data.audit import check_fingerprints, preprocessing_sha256
from Lefschetz.NGProfiling import distribution
from Lefschetz.Training import Config, build_model, per_graph_loss, resolve_device


def _summarize(parts, *, probabilities=False, margins=False):
    x = torch.cat(parts) if parts else torch.empty(0)
    if not x.numel():
        return {"count": 0}
    x = x.double()
    count = x.numel()
    x = x[torch.isfinite(x)]
    result = {"count": count, "nonfinite_count": count - x.numel()}
    if not x.numel():
        return result
    p = torch.quantile(x, x.new_tensor([0.1, 0.5, 0.9])).tolist()
    result.update(mean=float(x.mean()), p10=p[0], p50=p[1], p90=p[2])
    if probabilities:
        result.update(fraction_le_0p01=float((x <= 0.01).double().mean()),
                      fraction_ge_0p99=float((x >= 0.99).double().mean()))
    if margins:
        result["fraction_lt_minus5"] = float((x < -5).double().mean())
    return result


def _retention(totals):
    return [{"relative_to_input": [float(v / n) if n else None for v, n in zip(stage, totals[0])],
             "relative_to_previous": [float(v / n) if n else None for v, n in zip(stage, totals[i])]}
            for i, stage in enumerate(totals[1:])]


@torch.no_grad()
def diagnose(checkpoint, *, device="cpu", split="val", subset=128, draws=4, seed=711, batch_size=32, data_root=None):
    if subset < 1 or draws < 1 or batch_size < 1:
        raise ValueError("subset, draws and batch_size must be positive")
    # last.pt contains RNG/optimizer state and therefore needs the non-weights-only
    # loader. Only use trusted local checkpoints created by this training code.
    saved = torch.load(checkpoint, map_location="cpu", weights_only=Path(checkpoint).name != "last.pt")
    cfg = Config(**saved["config"])
    if data_root is not None:
        cfg = cfg.replace(root=str(data_root))
    if cfg.dataset != "zinc" or not cfg.learn_scores or not cfg.pooling:
        raise ValueError("diagnostic requires a learned ZINC pooling checkpoint")
    dev = resolve_device(device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = cfg.tf32
        torch.backends.cudnn.allow_tf32 = cfg.tf32
    data = load_spec(cfg.dataset_spec(), cfg.root)
    missing = check_fingerprints(saved.get("state", saved), data, preprocessing_sha256(data))
    model = build_model(cfg, data.info)
    model.load_state_dict(saved["model"])
    model.to(dev).eval()
    subset_gen = torch.Generator().manual_seed(seed)
    ids = data.splits[split]
    ids = ids[torch.randperm(len(ids), generator=subset_gen)[:subset]]
    if not ids.numel():
        raise ValueError("empty diagnostic subset")
    draw_gen = torch.Generator(device=dev).manual_seed(seed)
    accum = defaultdict(lambda: {"root": [], "link": [], "margin": [], "rounds": [],
                                 "fallbacks": 0, "selected_links": 0, "eligible_links": 0})
    map_total = torch.zeros((len(model.blocks) + 1, model.dim + 1), dtype=torch.float64)
    mc_total = torch.zeros_like(map_total)
    map_loss = single_loss = mean_loss = 0.0

    for chunk in ids.split(batch_size):
        batch = data.store.batch(chunk).to(dev)
        cx = batch.complex
        out = model(cx, batch.x, mode="map")
        map_total += torch.tensor([list(cx.num_cells), *out.sizes], dtype=torch.float64)
        map_loss += float(per_graph_loss(out.prediction, batch.y, data.info.loss).sum())
        preds = []
        for _ in range(draws):
            out = model(cx, batch.x, mode="sample", generator=draw_gen, capture_replay=True)
            preds.append(out.prediction)
            mc_total += torch.tensor([list(cx.num_cells), *out.sizes], dtype=torch.float64)
            single_loss += float(per_graph_loss(out.prediction, batch.y, data.info.loss).sum())
            for stage, sample in enumerate(out.samples, start=1):
                for k, level in sample.levels.items():
                    record = accum[f"b{stage}_k{k}"]
                    record["rounds"].append(float(level.rounds))
                    state = level.conditional_scores
                    if state is None:
                        continue
                    # Diagonal mode computes exact indicator marginals, without
                    # storing the quadratic score-space covariance.
                    metric = state.fisher(mode="diagonal", dtype=torch.float64)
                    n = state.root_score.numel()
                    prob = metric.marginals.cpu()
                    record["root"].append(prob[:n])
                    record["link"].append(prob[n:])
                    smaller = torch.minimum(state.root_score[state.e0], state.root_score[state.e1s])
                    record["margin"].append((state.link_score - smaller).cpu())
                    record["fallbacks"] += metric.fallback_count
                    record["selected_links"] += int((level.parent >= 0).sum())
                    record["eligible_links"] += state.link_score.numel()
        mean_loss += float(per_graph_loss(torch.stack(preds).mean(0), batch.y, data.info.loss).sum())
    reports = {}
    for name, record in accum.items():
        reports[name] = {
            "root_inclusion": _summarize(record.pop("root"), probabilities=True),
            "link_inclusion": _summarize(record.pop("link"), probabilities=True),
            "conditioned_link_margin": _summarize(record.pop("margin"), margins=True),
            "cycle_popping_rounds": distribution(record.pop("rounds")),
            **record,
        }
    return {"schema": 1, "checkpoint": str(checkpoint), "epoch": saved.get("epoch", saved.get("state", {}).get("epoch")),
            "split": split, "ids": ids.tolist(), "draws": draws, "seed": seed, "device": str(dev),
            "unverified_fingerprints": missing,
            "loss": data.info.loss, "map_loss": map_loss / len(ids),
            "mean_single_draw_loss": single_loss / (len(ids) * draws),
            "mean_prediction_loss": mean_loss / len(ids),
            "map_retention": _retention(map_total), "sample_retention": _retention(mc_total),
            "conditional_levels": reports,
            "note": "P near 0/1 includes structurally forced options. Compare link margins and retention as well."}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--split", choices=("train", "val"), default="val")
    p.add_argument("--device", default="cpu")
    p.add_argument("--subset", type=int, default=128)
    p.add_argument("--draws", type=int, default=4)
    p.add_argument("--seed", type=int, default=711)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--data-root", type=Path)
    p.add_argument("--output", type=Path)
    args = vars(p.parse_args())
    output = args.pop("output")
    report = diagnose(**args)
    encoded = json.dumps(report, indent=2, allow_nan=False)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        temp = output.with_name(output.name + f".{os.getpid()}.tmp")
        temp.write_text(encoded + "\n", encoding="utf-8")
        temp.replace(output)
    print(encoded)


if __name__ == "__main__":
    main()
