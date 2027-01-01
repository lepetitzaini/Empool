"""Empool scorer lab on benchmarking (c2319e4 or compatible). Python 3.12.

From the repository root, with the file here or under scripts/:
    uv sync --locked --extra cpu --extra data
    uv run --no-sync python scripts/diagnose_scorer.py --smoke
    uv run --no-sync python scripts/diagnose_scorer.py --epochs 10
Use --extra cuda instead of --extra cpu on a supported NVIDIA host.
The offline smoke fixture needs no dataset. The real run uses the project's
ZINC-12k cache/loader. Diagnostic checkpoints are separate from training runs.
Repeat a command to resume after the most recent complete epoch per arm.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import io
import json
import math
import os
import platform
import subprocess
import sys
import time
import traceback
import zipfile
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve()
BASE = next(
    (d for d in (Path.cwd(), HERE.parent, HERE.parent.parent) if (d / "src/Lefschetz/Scorer.py").is_file()), None
)
if BASE is None:
    raise SystemExit("Run from the Empool repository root, or place this file in its scripts folder.")
sys.path.insert(0, str(BASE / "src"))
try:
    import numpy as np
    import torch
    from filelock import FileLock, Timeout

    from Lefschetz import Training as T
    from Lefschetz.data import ComplexStore, Data, DatasetInfo, load_spec, loader
    from Lefschetz.data.adapters.molecular import molecule
    from Lefschetz.data.audit import preprocessing_sha256
    from Lefschetz.OneSample import one_sample_loss
    from Lefschetz.Scorer import LINK_RADIUS, MIX, PENALTY, ROOT_RADIUS
except ImportError as exc:
    raise SystemExit(
        f"{exc}\nUse benchmarking with the absolute scorer (c2319e4) and sync uv with CPU or CUDA plus data."
    ) from exc

MODES = {"E": "coupled", "I": "absolute_linear", "J": "absolute_sigmoid"}
NAMES = {"E": "Two-sided", "I": "Linear", "J": "Sigmoid"}
COLORS = {"E": "#8751a8", "I": "#00796a", "J": "#b14a0a"}
CONFIG = BASE / "configs/zinc-absolute.yaml"
EPS = 0.01
LEVELS = ("B1 primal", "B1 dual", "B2 primal", "B2 dual")


def args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--smoke", action="store_true", help="offline synthetic molecules, two short epochs by default")
    p.add_argument("--arms", nargs="+", choices=MODES, default=["I", "E", "J"])
    p.add_argument("--root", default="data", help="Empool data root")
    p.add_argument("--out", type=Path, help="dedicated output directory (automatic resume)")
    p.add_argument("--epochs", type=int, help="10 by default, can increase when resuming")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto", help="auto chooses CUDA when available, otherwise CPU")
    p.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1))
    p.add_argument("--batch-size", type=int, help="training batch, default 64 (8 in smoke mode)")
    p.add_argument("--eval-batch-size", type=int, help="default same as training")
    p.add_argument("--eval-copies", type=int, help="predictions averaged on validation, default 8 (2 in smoke)")
    p.add_argument("--probe-size", type=int, default=32, help="fixed graphs per split, clamped to split size")
    p.add_argument("--draws", type=int, default=4, help="independent RB trajectories on each fixed batch")
    p.add_argument("--probe-every", type=int, default=5, help="also probe epochs 0, 1 and the final epoch")
    p.add_argument("--train-limit", type=int, help="seeded subset for a quick run")
    p.add_argument("--val-limit", type=int, help="seeded subset for a quick run")
    p.add_argument(
        "--report-only", action="store_true", help="rebuild HTML, CSV and zip from existing records in --out"
    )
    a = p.parse_args()
    if a.report_only and not a.out:
        p.error("--report-only requires --out")
    for k, v in vars(a).items():
        if type(v) is int and k != "seed" and v < 1:
            p.error(f"{k} must be positive")
    if len(set(a.arms)) != len(a.arms) or a.draws < 2 or not 0 <= a.seed < 2**31:
        p.error("Use unique arms, at least two draws and a seed from 0 to 2147483647.")
    for key, real, small in (("epochs", 10, 2), ("batch_size", 64, 8), ("eval_copies", 8, 2)):
        if getattr(a, key) is None:
            setattr(a, key, small if a.smoke else real)
    a.eval_batch_size = a.eval_batch_size or a.batch_size
    a.out = a.out or Path("runs") / f"scorer-{'smoke' if a.smoke else 'zinc'}-s{a.seed}"
    return a


def atomic(path, write):
    tmp = path.with_suffix(path.suffix + ".tmp")
    write(tmp)
    tmp.replace(path)


def put(path, text):
    atomic(path, lambda f: f.write_text(text, encoding="utf-8"))


def save_json(path, obj):
    put(path, json.dumps(obj, allow_nan=False, indent=2, ensure_ascii=False))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fixture():
    """Exercise single rings, fused rings, trees, empty levels and ground links."""
    g = torch.Generator().manual_seed(8833)
    samples, targets = [], []
    for i in range(40):
        n = 4 + i % 5
        edges = [(j, j + 1) for j in range(n - 1)] + [(0, n)]
        if i % 4:
            edges.append((0, n - 1))
        if i % 4 >= 2:
            edges.append((1, n))
        atoms = torch.randint(0, 9, (n + 1,), generator=g)
        bonds = torch.randint(1, 4, (len(edges),), generator=g)
        edge_index = torch.tensor(edges + [(v, u) for u, v in edges]).T
        samples.append(molecule(n + 1, edge_index, atoms, bonds.repeat(2), 18))
        targets.append([float(atoms.float().mean()) / 4 + 0.2 * (len(edges) - n)])
    store = ComplexStore.build(*zip(*samples), torch.tensor(targets))
    info = DatasetInfo("synthetic", 2, [[28], [4], [16]], 1, "regression", "l1", "mae", False)
    return Data(store, {"train": torch.arange(32), "val": torch.arange(32, 40)}, info)


def get_data(a, cfg):
    data = fixture() if a.smoke else load_spec(cfg.dataset_spec(), a.root)
    if not a.smoke and (len(data.splits["train"]), len(data.splits["val"])) != (10000, 1000):
        raise ValueError("Expected the official ZINC-12k training and validation splits. Check --root.")
    probes = {}
    for j, split in enumerate(("train", "val")):
        ids = data.splits[split]
        gen = torch.Generator().manual_seed(a.seed + 8341 + j)
        limit = getattr(a, split + "_limit")
        if limit and limit < len(ids):
            ids = ids[torch.randperm(len(ids), generator=gen)[:limit]]
            data.splits[split] = ids
        probes[split] = ids[torch.randperm(len(ids), generator=gen)[: a.probe_size]]
    if set(data.splits["train"].tolist()) & set(data.splits["val"].tolist()):
        raise ValueError("Training and validation IDs overlap.")
    return data, probes


def revision():
    try:
        return subprocess.check_output(
            ["git", "-C", str(BASE), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL, timeout=5
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def levels(model):
    for bi, pool in enumerate(model.pools):
        for k in range(1, pool.scorer.dim + 1):
            yield LEVELS[2 * bi + k - 1], bi, k, pool


def array(t):
    return t.detach().double().cpu().numpy().reshape(-1)


def distribution(x, bins=None):
    x = np.asarray(x, dtype=float)
    if not x.size:
        return {"n": 0}
    if not np.isfinite(x).all():
        raise FloatingPointError("Nonfinite values in diagnostic distribution")
    lo, q05, q25, med, q75, q95, hi = np.quantile(x, [0, 0.05, 0.25, 0.5, 0.75, 0.95, 1])
    d = {
        "n": x.size,
        "mean": float(x.mean()),
        "sd": float(x.std()),
        "minimum": lo,
        "p05": q05,
        "p25": q25,
        "median": med,
        "p75": q75,
        "p95": q95,
        "maximum": hi,
    }
    if bins:
        hist, edges = np.histogram(x, bins=16, range=None if bins is True else bins)
        d.update(hist=hist.tolist(), edges=edges.tolist())
    return d


def corr(x, y):
    if x.size < 2 or np.ptp(x) < 1e-12 or np.ptp(y) < 1e-12:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def rate(x):
    return float(np.mean(x)) if len(x) else None


def grad_summary(vectors):
    """Across independent full RB draws for exactly the same batch and parameters."""
    present = [v for v in vectors if v is not None]
    result = {"draws": len(vectors), "missing": len(vectors) - len(present)}
    if present:
        v = np.stack(present)
        norms = np.linalg.norm(v, axis=1)
        result.update(
            zero=int((norms == 0).sum()), norm=distribution(norms), mean_vector_l2=float(np.linalg.norm(v.mean(0)))
        )
        if len(v) > 1:
            noise = float(np.sqrt(v.var(axis=0, ddof=1).sum()))
            result.update(rms_noise=noise, signal_noise=result["mean_vector_l2"] / noise if noise else None)
    return result


@contextmanager
def capture(model):
    """Read actual intermediates in one forward only. No replacement outputs."""
    cache = defaultdict(dict)
    handles = []

    def scorer_hook(b):
        def hook(module, inputs, outputs):
            k, graph, features = inputs
            a, bscore = outputs
            rec = cache[b, k]
            rec.update(a=a, b=bscore, h=features[graph.node_dim], graph=graph)
            for v in (a, bscore):
                if v.requires_grad:
                    v.retain_grad()

        return hook

    def head_hook(key):
        def hook(module, inputs, output):
            cache[key]["raw"] = output
            if output.requires_grad:
                output.retain_grad()

        return hook

    def hidden_hook(key):
        def hook(module, inputs, output):
            cache[key]["hidden"] = output

        return hook

    try:
        for _, b, k, pool in levels(model):
            if k == 1:
                handles.append(pool.scorer.register_forward_hook(scorer_hook(b)))
            link = pool.scorer.link[k - 1]
            handles.append(link[-1].register_forward_hook(head_hook((b, k))))
            handles.append(link[1].register_forward_hook(hidden_hook((b, k))))
        yield cache
    finally:
        for handle in handles:
            handle.remove()


def grad_vec(*params):
    if all(p.grad is None for p in params):
        return None
    return np.concatenate([array(p.grad) if p.grad is not None else np.zeros(p.numel()) for p in params])


def membership(lv):
    """Unique links, irrespective of which endpoint picked them."""
    chosen = lv.parent[lv.node_cell]
    used = chosen.new_zeros(lv.graph.num_links, dtype=torch.bool)
    used[chosen[chosen >= 0]] = True
    return chosen < 0, used


def criticality(a, mode):
    if mode == "absolute_linear":
        return 0.5 + a / (2 * ROOT_RADIUS)
    return 0.5 + 0.5 * torch.tanh(a / 2) / math.tanh(ROOT_RADIUS / 2)


class Observations:
    """Aggregate one split, one stage and one rank over repeated histories."""

    def __init__(self):
        self.values = defaultdict(list)
        self.gradients = defaultdict(list)
        self.count = defaultdict(float)

    @torch.no_grad()
    def add(self, pool, cx, lv, rec, generator, train):
        graph = lv.graph
        s, k = pool.scorer, graph.level - 1
        ids = lv.node_cell
        a, b, raw = rec["a"], rec["b"], rec["raw"]

        def put(key, value):
            self.values[key].append(array(value))

        self.count["graph_draws"] += cx.num_graphs
        self.count["rounds_max"] = max(self.count["rounds_max"], lv.rounds)
        if train:
            for label, params in (
                ("root", [s.root[k].weight]),
                ("link", [s.link[k][-1].weight]),
                ("hidden", list(s.link[k][0].parameters())),
                ("projection", [s.proj[k].weight]),
            ):
                self.gradients[label].append(grad_vec(*params))
            for label, tensor in (("a", a), ("b", b), ("raw", raw)):
                size = ids.numel() if label == "a" else b.numel()
                if not size:
                    self.count[label + "_empty"] += 1
                elif tensor.grad is None:
                    self.count[label + "_missing"] += 1
                else:
                    grad = tensor.grad[ids] if label == "a" else tensor.grad
                    put(label + "_grad_norm", grad.norm())
                    put(label + "_grad_rms", grad.norm() / math.sqrt(size))
                    put(label + "_grad_abs", grad.abs())
        if not ids.numel():
            return

        # Keep the draw's actual graph, including availability determined upstream.
        # The additional draw uses an independent RNG and the same conditional law.
        exact = pool.sampler.level(cx, graph, a.detach().double(), b.detach().double(), "sample", True, generator)
        if not torch.equal(ids, exact.node_cell):
            raise RuntimeError("Conditional level ordering changed")
        pr, pe = exact.root_prob, exact.link_prob
        root, edge = membership(lv)
        root2, edge2 = membership(exact)
        x, y = graph.ends.T
        ground = y < 0
        y = torch.where(ground, x, y)
        ax, ay = a[x].double(), a[y].double()
        node_graph = cx.graph[graph.node_dim][ids]
        counts = lv.num_nodes.double()
        mass = torch.zeros_like(counts).index_add_(0, node_graph, pr)
        mass.index_add_(0, cx.graph[graph.link_dim][graph.links], pe)
        err = float((mass - counts).abs().max())
        self.count["mass_error_max"] = max(self.count["mass_error_max"], err)
        p = torch.cat([pr, pe])
        if (
            err > 1e-6
            or not torch.isfinite(p).all()
            or (p < -1e-7).any()
            or (p > 1 + 1e-7).any()
            or (exact.entropy < -1e-6).any()
        ):
            raise ArithmeticError(f"Invalid exact marginals, mass error {err:g}")
        # For a forest, two independent indicator vectors have expected
        # symmetric difference sum_i 2*p_i*(1-p_i). Both sets have size N.
        self.count["entropy"] += float(exact.entropy.sum())
        self.count["changed"] += int((root ^ root2).sum() + (edge ^ edge2).sum())
        self.count["expected_changes"] += float((2 * p * (1 - p)).sum())
        self.count["graphs_with_nodes"] += int((counts > 0).sum())
        forced = torch.ones_like(a, dtype=torch.bool)
        forced[x] = False
        forced[y] = False
        put("forced", forced[ids])
        put("a", a[ids])
        put("b", b)
        put("raw", raw)
        put("root_p", pr)
        put("link_p", pe)
        put("root_sample", root)
        put("link_sample", edge)
        put("ground", ground)
        put("link_sensitivity", pe * (1 - pe))
        hnorm = rec["h"][ids].double().norm(dim=1)
        hidden = rec["hidden"].double().norm(dim=1)
        put("feature_norm", hnorm)
        put("hidden_norm", hidden)
        # Detect a binding sampler floor or cap after undoing the common shift.
        local = torch.full_like(a, -1, dtype=torch.long)
        local[ids] = torch.arange(len(ids), device=a.device)
        ca, cb = pool.sampler._condition(a[ids], b, node_graph, local[x], local[y], cx.num_graphs)
        peak = counts.new_full(counts.shape, -torch.inf).scatter_reduce_(0, node_graph, a[ids].double(), "amax")
        put("root_adjusted", (ca + peak[node_graph] - a[ids]).abs() > 1e-6)
        put("link_adjusted", (cb + peak[node_graph[local[x]]] - b).abs() > 1e-6)
        offset = torch.where(ground, -ax, torch.logaddexp(-ax, -ay))
        put("isolated_log_odds", b.double() + offset)
        z = raw.flatten().double()
        if s.absolute:
            c = criticality(a.double(), s.score_mode)
            u, v = c[x], c[y]
            inter = -PENALTY * u * v + MIX * (u * (1 - v) + v * (1 - u))
            base = torch.where(ground, 1 - 2 * u, inter)
            put("interaction", base)
            put("c", c[ids])
            put("c_low", torch.minimum(u, v))
            put("c_high", torch.maximum(u, v))
            put("compatibility", z)
            put("output_slope", torch.ones_like(z))
            for name, norm in (("feature", hnorm), ("hidden", hidden)):
                put(name + "_radial", (1 + norm.square()).pow(-1.5))
                put(name + "_tangential", (1 + norm.square()).rsqrt())
            expected = base + z - offset
            if float(a[ids].abs().max()) > ROOT_RADIUS + 1e-5 or (z.abs() > LINK_RADIUS + 1e-5).any():
                raise ArithmeticError("Readout scores exceeded their bounds")
        else:
            lo, hi = s.min_margin, s.gap
            put("output_slope", torch.sigmoid(z - lo) - torch.sigmoid(z - hi))
            expected = (
                torch.minimum(ax, ay)
                + lo
                + torch.logaddexp(z - lo, torch.zeros_like(z))
                - torch.logaddexp(z - hi, torch.zeros_like(z))
            )
        if b.numel():
            residual = float((b.double() - expected).abs().max())
            self.count["formula_error_max"] = max(self.count["formula_error_max"], residual)
            if not torch.allclose(b.double(), expected, atol=2e-5, rtol=2e-6):
                raise ArithmeticError(f"Score reconstruction failed ({residual:g})")

    def finish(self):
        v = {k: np.concatenate(v) for k, v in self.values.items()}
        t = self.count
        result = {"checks": dict(t), "gradients": {k: grad_summary(g) for k, g in self.gradients.items()}}
        hist = {
            "a": True,
            "b": True,
            "raw": True,
            "c": (0, 1),
            "compatibility": (-1, 1),
            "root_p": (0, 1),
            "link_p": (0, 1),
            "feature_norm": True,
            "hidden_norm": True,
            "isolated_log_odds": True,
        }
        result["stats"] = {k: distribution(x, hist.get(k)) for k, x in v.items()}
        n = len(v.get("a", []))
        m = len(v.get("b", []))
        result.update(nodes=n, links=m, nodes_per_graph=n / t["graph_draws"], links_per_graph=m / t["graph_draws"])
        if not n:
            return result
        pr, pe = v["root_p"], v["link_p"]
        forced, g = v["forced"].astype(bool), v["ground"].astype(bool)
        result.update(
            entropy_per_node=t["entropy"] / n,
            disagreement=t["changed"] / (2 * n),
            expected_disagreement=t["expected_changes"] / (2 * n),
            forced_share=rate(forced),
            slope_low=rate(v["output_slope"] < 0.05),
            root_adjusted=rate(v["root_adjusted"]),
            link_adjusted=rate(v["link_adjusted"]),
            ground_links=int(g.sum()),
            a_root_corr=corr(v["a"][~forced], pr[~forced]),
        )
        for label, p in (("root", pr[~forced]), ("link", pe)):
            result[label + "_near0"] = rate(p <= EPS)
            result[label + "_near1"] = rate(p >= 1 - EPS)
            result[label + "_extreme"] = rate((p <= EPS) | (p >= 1 - EPS))
        for label in ("a", "raw", "b"):
            if label + "_grad_abs" in v:
                result[label + "_grad_zero"] = rate(v[label + "_grad_abs"] == 0)
        groups = {"interior": ~g, "ground": g}
        if "c" in v:
            low, high = v["c_low"], v["c_high"]
            result.update(
                c_root_corr=corr(v["c"][~forced], pr[~forced]), c_extreme=rate((v["c"] <= 0.05) | (v["c"] >= 0.95))
            )
            groups.update(
                {
                    "low-low": (~g) & (high <= 0.25),
                    "mixed": (~g) & (low <= 0.25) & (high >= 0.75),
                    "high-high": (~g) & (low >= 0.75),
                }
            )
            # Include every interior cell in a symmetric grid, including the middle.
            bins = np.array([0.25, 0.5, 0.75])
            i, j = np.digitize(low, bins), np.digitize(high, bins)
            for x in range(4):
                for y in range(x, 4):
                    groups[f"Q{x + 1}-Q{y + 1}"] = (~g) & (i == x) & (j == y)
        result["groups"] = {}
        for key, mask in groups.items():
            row = {"n": int(mask.sum())}
            for name in ("link_p", "link_sample", "b", "isolated_log_odds", "interaction", "compatibility"):
                if name in v:
                    row[name] = rate(v[name][mask])
            result["groups"][key] = row
        return result


def probe(model, batch, info, train, draws, seed, device):
    model.eval()  # Keep weights and module buffers fixed during repeated draws.
    agg = {name: Observations() for name in LEVELS}
    losses = []
    for i in range(draws):
        main = torch.Generator(device=device).manual_seed(seed + 2 * i)
        other = torch.Generator(device=device).manual_seed(seed + 2 * i + 1)
        model.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(train), capture(model) as cache:
            out = model(batch.complex, batch.x, mode="sample", generator=main, require_probabilities="rb")
            loss = T.per_graph_loss(out.prediction, batch.y, info.loss)
            if train:
                one_sample_loss(loss, out.samples).backward()
            losses.append(float(loss.detach().mean()))
            for name, bi, k, pool in levels(model):
                sample = out.samples[bi]
                agg[name].add(pool, sample.matching.complex, sample.levels[k], cache[bi, k], other, train)
        del out, cache, loss
    model.zero_grad(set_to_none=True)
    return {"single_draw_mae": distribution(losses), "levels": {k: x.finish() for k, x in agg.items()}}


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def train_epoch(net, opt, batches, cfg, info, device):
    net.train()
    stats = T.Stats()
    weights = {}
    for name, _, k, pool in levels(net):
        s = pool.scorer
        for role, w, bound in (
            ("root", s.root[k - 1].weight, ROOT_RADIUS),
            ("link", s.link[k - 1][-1].weight, LINK_RADIUS),
        ):
            weights[name, role] = w, bound if s.absolute else None
    # Adam's post-hook runs before optimization_step projects the readouts.
    proposed = {}

    def after_adam(*_):
        for key, (w, _) in weights.items():
            proposed[key] = w.detach().norm()

    records = defaultdict(list)
    hook = opt.register_step_post_hook(after_adam)
    sync(device)
    start = time.perf_counter()
    try:
        for batch in batches:
            before = {key: w.detach().clone() for key, (w, _) in weights.items()}
            loss = T.optimization_step(net, batch.to(device), cfg, info, stats, opt)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            with torch.no_grad():
                for key, (w, _) in weights.items():
                    old = before[key]
                    records[key].append(torch.stack((old.norm(), proposed[key], w.norm(), (w - old).norm())))
    finally:
        hook.remove()
    sync(device)
    elapsed = time.perf_counter() - start
    metrics = stats.mean()
    updates = {}
    for key, values in records.items():
        name, role = key
        prev, proposed_norm, current, step = torch.stack(values).double().cpu().numpy().T
        ok = prev > 0
        cap = weights[key][1]
        entry = {
            "before_mean": rate(prev),
            "after": float(current[-1]),
            "step_mean": rate(step),
            "relative_step": rate(step[ok] / prev[ok]),
            "proposed_max": float(proposed_norm.max()),
            "zero_before": int((~ok).sum()),
            "batches": len(prev),
        }
        if cap:
            entry.update(radius_fraction=float(current[-1] / cap), projection_rate=rate(proposed_norm > cap))
            if np.max(current) > cap + 1e-5:
                raise ArithmeticError("Projection did not enforce the scorer bound")
        updates.setdefault(name, {})[role] = entry
    return metrics, updates, elapsed


def initialise(cfg, info):
    # The compatibility head loses a bias parameter. Match all shared weights
    # explicitly so that RNG consumption in the head cannot change the backbone.
    T._seed(cfg.seed)
    reference = T.build_model(cfg.replace(score_mode="coupled", min_margin=-4.0), info)
    if cfg.score_mode == "coupled":
        return reference
    T._seed(cfg.seed)
    net = T.build_model(cfg, info)
    old = reference.state_dict()
    with torch.no_grad():
        for name, value in net.state_dict().items():
            if name in old and old[name].shape == value.shape:
                value.copy_(old[name])
            elif ".scorer.link." not in name or value.count_nonzero():
                raise RuntimeError(f"Unexpected unmatched parameter {name}")
    return net


def step(arm, epoch, a, data, probes, cfg, device, folder, token):
    checkpoint = folder / "last.pt"
    net = initialise(cfg, data.info).to(device)
    opt = T.build_optimizer(cfg, net)
    scheduler = T._scheduler(cfg, opt, data.info)
    if epoch:
        saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
        if saved["epoch"] != epoch - 1 or saved["token"] != token:
            raise ValueError("Checkpoint mismatch. Use another --out folder.")
        net.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        del saved
    T._seed(a.seed + 7919 * epoch)
    row = {"arm": arm, "epoch": epoch, "params": T.count_parameters(net), "lr": opt.param_groups[0]["lr"]}
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    if epoch:
        train = loader(data, "train", cfg.batch_size, shuffle=True, seed=a.seed * 100003 + epoch - 1)
        row["train"], row["updates"], row["train_seconds"] = train_epoch(net, opt, train, cfg, data.info, device)
        if device.type == "cuda":
            row["train_peak_mib"] = torch.cuda.max_memory_allocated(device) / 2**20
        start = time.perf_counter()
        row["val"] = T.evaluate(net, loader(data, "val", cfg.eval_batch_size), cfg, data.info, device)
        sync(device)
        row["val_seconds"] = time.perf_counter() - start
        scheduler.step(row["val"]["metric"])
    if epoch in (0, 1, a.epochs) or epoch % a.probe_every == 0:
        start = time.perf_counter()
        row["probe"] = {}
        for j, (split, ids) in enumerate(probes.items()):
            batch = data.store.batch(ids).to(device)
            row["probe"][split] = probe(
                net, batch, data.info, split == "train", a.draws, a.seed + 3000000 + 2 * j * a.draws, device
            )
        sync(device)
        row["probe_seconds"] = time.perf_counter() - start
    if device.type == "cuda":
        row["peak_mib"] = torch.cuda.max_memory_allocated(device) / 2**20
    encoded = json.dumps(row, allow_nan=False)
    payload = {
        "epoch": epoch,
        "model": net.state_dict(),
        "optimizer": opt.state_dict(),
        "scheduler": scheduler.state_dict(),
        "token": token,
        "row": encoded,
    }
    atomic(checkpoint, lambda tmp: torch.save(payload, tmp))
    put(folder / f"epoch-{epoch:04d}.json", encoded)
    return row


def val(d, path):
    for part in path.split("."):
        if not isinstance(d, dict) or part not in d:
            return None
        d = d[part]
    return d


def fmt(x):
    if x is None:
        return "—"
    if isinstance(x, (float, np.floating)):
        return f"{x:.4g}"
    return str(x)


def pct(x):
    return f"{x * 100:.2f}%" if x is not None else "—"


def flat(d, prefix=""):
    for k, v in d.items():
        path = prefix + k
        if isinstance(v, dict):
            yield from flat(v, path + ".")
        elif not isinstance(v, list):
            yield path, v


def csv_dump(path, rows):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
    writer.writeheader()
    writer.writerows(rows)
    put(path, buf.getvalue())


def export(folder, rows):
    epoch_rows, probe_rows, groups = [], [], []
    for r in rows:
        epoch_rows.append(dict(flat({k: v for k, v in r.items() if k != "probe"})))
        for split, p in r.get("probe", {}).items():
            for name, l in p["levels"].items():
                base = {"arm": r["arm"], "epoch": r["epoch"], "split": split, "level": name}
                probe_rows.append({**base, **dict(flat({k: v for k, v in l.items() if k != "groups"}))})
                for group, d in l.get("groups", {}).items():
                    groups.append({**base, "group": group, **d})
    csv_dump(folder / "epochs.csv", epoch_rows)
    csv_dump(folder / "probes.csv", probe_rows)
    csv_dump(folder / "semantics.csv", groups)
    put(folder / "trace.jsonl", "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows))


def table(head, rows):
    def cells(tag, line):
        return "<tr>" + "".join(f"<{tag}>{html.escape(fmt(x))}</{tag}>" for x in line) + "</tr>"

    return (
        '<div class="scroll"><table><thead>'
        + cells("th", head)
        + "</thead><tbody>"
        + "".join(cells("td", row) for row in rows)
        + "</tbody></table></div>"
    )


def chart(rows, arms, title, path, log=False):
    series = {
        a: [(r["epoch"], val(r, path)) for r in rows if r["arm"] == a and val(r, path) is not None] for a in arms
    }
    values = [v for s in series.values() for _, v in s]
    if not values:
        return ""
    transform = (lambda y: math.log10(y)) if log else (lambda y: y)
    ys = [transform(v) for v in values if not log or v > 0]
    if not ys:
        return f"<section><b>{title}</b><p>No positive readings</p></section>"
    low, high = min(ys), max(ys)
    span = high - low or max(abs(high) * 0.1, 0.1)
    low -= 0.08 * span
    high += 0.08 * span
    end = max(1, max(t for s in series.values() for t, _ in s))
    svg = ['<svg viewBox="0 0 440 201" role="img" aria-label="' + title + '">']
    for i in range(5):
        y = 15 + i * 38
        v = high - (high - low) * i / 4
        label = 10**v if log else v
        svg.append(
            f'<path d="M74 {y}H423" stroke="#dce3e6"/><text x="69" y="{y + 4}" text-anchor="end">{label:.3g}</text>'
        )
    for t in sorted({0, end // 2, end}):
        svg.append(f'<text x="{74 + 349 * t / end}" y="186" text-anchor="middle">{t}</text>')
    for arm, pts in series.items():
        prev = None
        for t, v in pts:
            if log and v <= 0:
                prev = None
                continue
            x, y = 74 + 349 * t / end, 15 + 152 * (high - transform(v)) / (high - low)
            if prev:
                svg.append(
                    f'<path d="M{prev[0]} {prev[1]}L{x} {y}" stroke="{COLORS[arm]}" stroke-width="2" fill="none"/>'
                )
            svg.append(
                f'<circle cx="{x}" cy="{y}" r="3.3" fill="{COLORS[arm]}"><title>{arm} epoch {t} · {v:.6g}</title></circle>'
            )
            prev = x, y
    return "<section><b>" + title + (" · log scale" if log else "") + "</b>" + "".join(svg) + "</svg></section>"


def histogram(name, d):
    peak = max(d["hist"]) or 1
    bars = []
    for j, n in enumerate(d["hist"]):
        h = 58 * n / peak
        bars.append(
            f'<rect x="{j * 13 + 4}" y="{65 - h}" width="11" height="{h}" fill="#187c79"><title>'
            f"{d['edges'][j]:.3g} to {d['edges'][j + 1]:.3g} · {n}</title></rect>"
        )
    return (
        f'<section><b>{name}</b><svg viewBox="0 0 216 86">'
        + "".join(bars)
        + f'<text x="4" y="80">{d["edges"][0]:.3g}</text><text x="212" y="80" text-anchor="end">'
        f"{d['edges'][-1]:.3g}</text></svg></section>"
    )


STYLE = """
*{box-sizing:border-box}body{margin:auto;max-width:1220px;padding:3vw 3vw 80px;color:#20344a;
font:15px/1.55 system-ui,sans-serif;background:#f5f7f8}h1,h2,h3{line-height:1.2;margin:1.6em 0 .6em}
h1{font-size:clamp(28px,4vw,44px);margin-top:.35em;letter-spacing:-.04em}
h2{border-top:1px solid #ccd9de;padding-top:.8em}h3{color:#12685f}p{max-width:96ch}
small,svg text{color:#546272;fill:#546272;font:12px system-ui,sans-serif}summary{cursor:pointer;font-weight:650;
padding:10px 0}details{background:white;border:1px solid #dae2e6;border-radius:8px;padding:4px 14px;margin:9px 0}
.scroll{overflow:auto;border-radius:8px;margin-bottom:15px;background:white}
table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums;white-space:nowrap}
td,th{padding:8px 11px;text-align:right;border-bottom:1px solid #e5ebed}th{background:#e5eef0}
td:first-child,th:first-child{text-align:left;position:sticky;left:0;background:#eff5f6;font-weight:600}
.grid,.hist{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(395px,100%),1fr));gap:10px}
.hist{grid-template-columns:repeat(auto-fit,minmax(min(178px,100%),1fr))}
section{background:white;padding:14px;border:1px solid #d9e1e4;border-radius:8px}svg{display:block;width:100%}
header{font-weight:700;letter-spacing:.1em;color:#146f62}strong{color:#115d58}
.note{border-left:4px solid #b96b23;padding:10px 15px;background:#fff4e4}code{word-break:break-all}
a{color:#075f6a;margin-right:18px}li{margin:.4em 0}@media print{details,section,table{break-inside:avoid}body{padding:0}}
"""


def details(name, d, train):
    result = [f"<details><summary>{name} · {d['nodes']:,} nodes and {d['links']:,} links across draws</summary>"]
    if d["nodes"]:
        result.append(
            '<div class="hist">'
            + "".join(histogram(key, st) for key, st in d["stats"].items() if "hist" in st)
            + "</div>"
        )
        keys = ["n", "mean", "sd", "minimum", "p05", "p25", "median", "p75", "p95", "maximum"]
        result.append(
            table(["Distribution", *keys], [[k] + [v.get(f) for f in keys] for k, v in d["stats"].items()])
        )
        result.append(
            table(
                [
                    "Endpoints",
                    "Count",
                    "Mean b",
                    "Isolated log odds",
                    "Interaction",
                    "Compatibility",
                    "Exact P(link)",
                    "Draw frequency",
                ],
                [
                    [
                        label,
                        r["n"],
                        r["b"],
                        r["isolated_log_odds"],
                        r.get("interaction"),
                        r.get("compatibility"),
                        r["link_p"],
                        r["link_sample"],
                    ]
                    for label, r in d["groups"].items()
                ],
            )
        )
    if train:
        result.append(
            table(
                [
                    "Gradient",
                    "Draws",
                    "Missing",
                    "Zero",
                    "Mean norm",
                    "Median norm",
                    "Norm of mean",
                    "RMS noise",
                    "Signal/noise",
                ],
                [
                    [
                        label,
                        v["draws"],
                        v["missing"],
                        v.get("zero"),
                        val(v, "norm.mean"),
                        val(v, "norm.median"),
                        v.get("mean_vector_l2"),
                        v.get("rms_noise"),
                        v.get("signal_noise"),
                    ]
                    for label, v in d["gradients"].items()
                ],
            )
        )
    result.append(
        table(
            ["Measure", "Value"],
            [[k, v] for k, v in d.items() if not isinstance(v, dict)] + [[k, v] for k, v in d["checks"].items()],
        )
    )
    return "".join(result) + "</details>"


def report(folder, meta, rows):
    arms = meta["arms"]
    histories = {a: {r["epoch"]: r for r in rows if r["arm"] == a} for a in arms}
    common = set.intersection(*(set(s) for s in histories.values()))
    matched = max(common or [-1])
    checked = max([t for t in common if all("probe" in s[t] for s in histories.values())] or [-1])
    title = "Synthetic smoke check" if meta["smoke"] else "ZINC-12k scorer diagnostics"
    parts = [
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
        f"<title>{title}</title><style>{STYLE}</style><body><header>EMPOOL / SCORER LAB</header><h1>{title}</h1>",
    ]
    append = parts.append
    c = meta["settings"]
    if meta["smoke"]:
        append(
            '<p class="note">Synthetic data only. Use this run to check the pipeline. Its MAE and gradients do not estimate ZINC performance.</p>'
        )
    append(
        f"<p>Seed {c['seed']} · {meta['n_train']:,} training and {meta['n_val']:,} validation graphs · "
        f"batch {c['batch_size']} · {c['eval_copies']} validation predictions per graph · "
        f"{c['draws']} fixed-batch draws per probe · {html.escape(meta['hardware'])}</p>"
    )
    if (folder / "failure.txt").exists():
        append(
            '<p class="note">Run interrupted. Only completed epochs appear below. See failure.txt for details.</p>'
        )
    append(
        '<nav><a href="#compare">Comparison</a><a href="#curves">Trajectories</a><a href="#deep">All probes</a>'
        '<a href="#methods">Definitions</a></nav>'
    )
    append('<h2 id="compare">Performance at equal training budgets</h2>')
    if matched >= 1:
        append(
            f"<p>Through epoch {matched}. Each best MAE uses the lowest validation value within this shared window. "
            "A single seed cannot establish a ranking. Training loss uses single draws and changing weights.</p>"
        )
        scores = []
        for arm, seq in histories.items():
            rs = [r for t, r in seq.items() if 0 < t <= matched]
            best = min(rs, key=lambda r: r["val"]["metric"])
            r = seq[matched]
            scores.append(
                [
                    arm + " · " + NAMES[arm],
                    r["params"],
                    r["train"]["loss"],
                    r["val"]["metric"],
                    best["val"]["metric"],
                    best["epoch"],
                    np.median([z["train_seconds"] for z in rs]),
                    max((z.get("peak_mib", 0) for z in rs), default=0) or None,
                ]
            )
        append(
            table(
                ["Arm", "Parameters", "Train MAE", "Val MAE ↓", "Best val", "Epoch", "Median train s", "Peak MiB"],
                scores,
            )
        )
        append(
            table(
                [
                    "Val retention",
                    "B1 vertices",
                    "B1 edges",
                    "B1 faces",
                    "B2 vertices",
                    "B2 edges",
                    "B2 faces",
                    "B2 V / B1 V",
                ],
                [
                    [a]
                    + [pct(seq[matched]["val"].get(f"kept{b}_{k}")) for b in (1, 2) for k in range(3)]
                    + [pct(seq[matched]["val"].get("step_kept2_0"))]
                    for a, seq in histories.items()
                ],
            )
        )
    else:
        append("<p>Waiting for a complete training epoch in every requested arm.</p>")
    if checked >= 0:
        append(f"<h2>Second primal block · shared probe at epoch {checked}</h2>")
        append(
            "<p>Compare the gradient entering the link score b with the gradient reaching the last scalar output. "
            "A large drop here isolates the effect of the output transform. The new scorers use an additive compatibility term.</p>"
        )
        focus = []
        notes = []

        def at(d, k):
            return val(d, "stats." + k + ".mean")

        for a, seq in histories.items():
            d = seq[checked]["probe"]["train"]["levels"]["B2 primal"]
            f, b = at(d, "raw_grad_rms"), at(d, "b_grad_rms")
            focus.append(
                [
                    a,
                    d["links_per_graph"],
                    pct(d.get("slope_low")),
                    b,
                    f,
                    f / b if b else None,
                    val(d, "gradients.link.norm.median"),
                    pct(d.get("link_extreme")),
                    d.get("entropy_per_node"),
                ]
            )
            if not d["links"]:
                notes.append(f"{a} had no eligible links here. Gradients alone cannot diagnose this case.")
            elif b is not None and b == 0:
                notes.append(
                    f"{a} received zero link-score gradient throughout this probe. Check eligibility, draw disagreement and the loss signal."
                )
            elif b and f is not None and f / b < 0.1:
                notes.append(
                    f"{a} retained only {pct(f / b)} of the mean link-score RMS gradient at its scalar output."
                )
            if checked and a != "E" and "stats" in d:
                std = val(d, "stats.c.sd")
                if std is not None and std < 0.02:
                    notes.append(
                        f"{a} has little criticality spread (SD {fmt(std)}). Check the root weights and input features."
                    )
            if checked:
                proj = val(seq[checked], "updates.B2 primal.link.projection_rate")
                if proj is not None and proj > 0.5:
                    notes.append(f"{a} projected the link readout on {pct(proj)} of optimizer steps this epoch.")
        append(
            table(
                [
                    "Arm",
                    "Links/graph",
                    "Slope < .05",
                    "RMS ∇b",
                    "RMS ∇raw",
                    "Ratio",
                    "Median ‖∇w link‖",
                    "Extreme P(link)",
                    "Nats/node",
                ],
                focus,
            )
        )
        if notes:
            append("<ul>" + "".join("<li>" + s + "</li>" for s in notes) + "</ul>")
        append(
            "<p>These ratios use the means of within-draw RMS gradients. A ratio near one verifies local transmission only. "
            "Use the gradient noise and actual parameter updates below to assess learning.</p>"
        )
        fields = []
        for arm, seq in histories.items():
            for name, d in seq[checked]["probe"]["train"]["levels"].items():
                fields.append(
                    [
                        arm + " · " + name,
                        d["nodes"],
                        d["links"],
                        pct(d.get("forced_share")),
                        pct(d.get("root_extreme")),
                        pct(d.get("link_extreme")),
                        d.get("entropy_per_node"),
                        pct(d.get("expected_disagreement")),
                        pct(d.get("disagreement")),
                        val(d, "stats.c.sd"),
                        d.get("c_root_corr"),
                        val(d, "stats.compatibility.sd"),
                    ]
                )
        append(
            table(
                [
                    "Train probe",
                    "N",
                    "L",
                    "Forced",
                    "Extreme roots",
                    "Extreme links",
                    "Nats/node",
                    "Expected Δ",
                    "Observed Δ",
                    "SD c",
                    "Corr(c,P root)",
                    "SD f",
                ],
                fields,
            )
        )
        append("<h3>Gradient transmission across all four levels</h3>")
        append(
            "<p>These are mean norms over present gradients on the fixed training batch. "
            "Feature factors are medians. With zero readout weights, a zero hidden gradient at epoch zero is expected. "
            "A dash means the quantity was undefined or the corresponding feature transform was absent.</p>"
        )
        grads = []
        for arm, seq in histories.items():
            for name, d in seq[checked]["probe"]["train"]["levels"].items():
                grads.append(
                    [
                        arm + " · " + name,
                        at(d, "a_grad_norm"),
                        at(d, "b_grad_norm"),
                        at(d, "raw_grad_norm"),
                        *[
                            val(d, "gradients." + role + ".norm.mean")
                            for role in ("root", "link", "hidden", "projection")
                        ],
                        val(d, "gradients.link.signal_noise"),
                        val(d, "stats.feature_radial.median"),
                        val(d, "stats.feature_tangential.median"),
                    ]
                )
        append(
            table(
                [
                    "Arm and level",
                    "∇a",
                    "∇b",
                    "∇raw",
                    "∇root",
                    "∇link",
                    "∇hidden",
                    "∇P",
                    "Link S/N",
                    "Radial",
                    "Tangential",
                ],
                grads,
            )
        )
        updates = []
        for a, seq in histories.items():
            for name, roles in seq[checked].get("updates", {}).items():
                for role, u in roles.items():
                    updates.append(
                        [
                            a + " · " + name,
                            role,
                            u["after"],
                            pct(u.get("radius_fraction")),
                            pct(u.get("projection_rate")),
                            u["step_mean"],
                            pct(u["relative_step"]),
                            u["zero_before"],
                        ]
                    )
        if updates:
            append("<h3>Optimizer updates at the shared probe epoch</h3>")
            append(
                table(
                    [
                        "Readout",
                        "Role",
                        "‖w‖",
                        "Radius used",
                        "Steps projected",
                        "Mean ‖Δw‖",
                        "Mean relative step",
                        "Zero starts",
                    ],
                    updates,
                )
            )
    append(
        '<h2 id="curves">Trajectories by epoch</h2><p>'
        + " &nbsp; ".join(
            f'<b style="color:{COLORS[a]}">{a} · {NAMES[a]}</b> through {max(seq) if seq else "—"}'
            for a, seq in histories.items()
        )
        + "</p>"
    )
    append(
        "<p>Points mark observations. Lines connect recorded epochs. Log plots omit zero values. Hover over a point for its value.</p>"
    )

    def curves(specs):
        return '<div class="grid">' + "".join(chart(rows, arms, *s) for s in specs) + "</div>"

    append(
        curves(
            [
                ("Validation MAE", "val.metric"),
                ("Training MAE", "train.loss"),
                ("B2 vertex retention vs input", "val.kept2_0"),
                ("Training seconds", "train_seconds"),
            ]
        )
    )
    for name in LEVELS:
        b, k = LEVELS.index(name) // 2 + 1, LEVELS.index(name) % 2 + 1
        t = f"train.b{b}_k{k}_"
        q = "probe.train.levels." + name + "."
        append("<details " + ("open" if name == "B2 primal" else "") + "><summary>" + name + "</summary>")
        append(
            curves(
                [
                    ("Root readout gradient", t + "root_grad_l2", True),
                    ("Link readout gradient", t + "link_grad_l2", True),
                    ("Mean RMS gradient at b", q + "stats.b_grad_rms.mean", True),
                    ("Mean RMS gradient at raw", q + "stats.raw_grad_rms.mean", True),
                    ("Entropy in nats per node", q + "entropy_per_node"),
                    ("Fraction of extreme link probabilities", q + "link_extreme"),
                    ("Mean feature norm", q + "stats.feature_norm.mean"),
                    ("Compatibility SD", q + "stats.compatibility.sd"),
                ]
            )
        )
        append("</details>")
    append(
        '<h2 id="deep">All fixed-batch probes</h2><p>Expand any row for score histograms, distribution quantiles, '
        "endpoint groups, and numerical checks. Gradient tables are training-only. Each histogram scales to its own highest bin.</p>"
    )
    for r in sorted((r for r in rows if "probe" in r), key=lambda v: (-v["epoch"], v["arm"])):
        for split, p in r["probe"].items():
            append(
                f"<details><summary>{r['arm']} · epoch {r['epoch']} · {split} · mean single-draw MAE {fmt(p['single_draw_mae']['mean'])}</summary>"
            )
            for name, d in p["levels"].items():
                append(details(name, d, split == "train"))
            append("</details>")
    append("""<h2 id="methods">How to read the evidence</h2>
    <p>Each arm uses the same initial shared weights, subset, shuffle schedule and probe IDs. Random streams start at matching
    seeds. Sampling paths can diverge. No test metrics are evaluated. Epoch zero uses untrained parameters.
    Training uses the repository RB surrogate and Adam. The plateau scheduler follows validation MAE.
    Probe passes use evaluation mode with explicit stochastic RB sampling, frozen weights and independent seeds.
    Train gradients include the sampled loss advantage. Repeated draws measure conditional Monte Carlo variability on one batch.
    They do not measure variation over training sets or seeds.</p>
    <h3>Score and gradient measures</h3>
    <p>For E, raw is the logit entering the two-sided softplus transform. For I and J, raw is the additive compatibility f.
    A low slope means the absolute derivative of b with respect to raw is below .05. Its value is one by construction for I and J.
    The root gradient includes the dependence through b. RMS divides the tensor norm by the square root of the number of active entries.
    Link and root weight statistics cover the final readout weights. Hidden covers the first link linear layer including bias.
    Projection in the gradient table denotes the learned endpoint matrix P. RMS noise is the square root of the trace of the
    sample covariance of present gradient vectors. Signal/noise divides the norm of the sample mean by that noise.
    It is descriptive and can be optimistic with few draws. Zero gradients count present vectors only.
    At initialization the zero final weights can block hidden gradients.</p>
    <p>Radial and tangential factors are the theoretical eigenvalues of the smooth normalization Jacobian at the
    observed input norms. They do not measure the total gradient of the network. Projection rates count proposed Adam
    steps above the norm bound, before projection. Relative updates divide the actual step norm by the previous weight norm,
    excluding zero starts. Epoch means weight each batch equally for gradients and each graph equally for MAE.</p>
    <h3>Conditional forest law</h3>
    <p>N and L count available nodes and eligible links across all histories, including repeated graphs. Exact marginals
    and entropy use the sampler's float64 matrix calculation at each realized history. Entropy divides total nats by total N.
    Isolated nodes are forced roots and excluded from extreme root rates and correlations. Extreme probabilities are at most .01
    or at least .99. Δ is the symmetric difference of root and undirected link indicator sets divided by 2N, compared with
    its exact conditional expectation Σ p(1−p)/N. Two independent draws share their upstream history. Link sensitivity is
    p(1−p) for a free conditioned logit. Mass error is the maximum per-graph deviation of summed marginals from the active node count.
    Root and link adjustment rates exclude the common sampler shift. Formula error compares actual b to a float64 reconstruction.</p>
    <p>c is a local score. Its Pearson correlation with the conditional root probability pools eligible non-isolated nodes.
    Low means c ≤ .25, high means c ≥ .75. Mixed uses one of each. Q1 to Q4 are fixed intervals with boundaries .25, .50, .75,
    allocated to the higher interval on ties. Groups overlap the aggregate rows. Ground links are separate.
    Isolated log odds summarize a hypothetical single link with its endpoints. Exact P(link) uses the full conditional graph.
    Missing values and empty groups appear as dashes. The optional flags for RMS transmission below .1, SD of c below .02
    or projection on more than half the steps are descriptive heuristics. Training time includes logging and
    excludes data preparation, validation, probing and checkpoint writes.
    GPU peak allocation includes validation and probes. CPU runs omit GPU memory.</p>""")
    append(
        '<details><summary>Run settings and provenance</summary><pre style="white-space:pre-wrap;overflow-wrap:anywhere">'
        + html.escape(json.dumps(meta, indent=2))
        + "</pre></details></body></html>"
    )
    put(folder / "report.html", "\n".join(parts))


def publish(folder, meta, rows):
    rows.sort(key=lambda r: (r["epoch"], meta["arms"].index(r["arm"])))
    export(folder, rows)
    report(folder, meta, rows)

    def bundle(path):
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name in (
                "report.html",
                "manifest.json",
                "epochs.csv",
                "trace.jsonl",
                "probes.csv",
                "semantics.csv",
                "failure.txt",
            ):
                if (folder / name).is_file():
                    archive.write(folder / name, name)

    atomic(folder / "diagnostics.zip", bundle)


def run(a):
    folder = a.out.resolve()
    manifest = folder / "manifest.json"
    if a.report_only:
        meta = read(manifest)
        rows = [read(path) for arm in meta["arms"] for path in (folder / arm).glob("epoch-*.json")]
        publish(folder, meta, rows)
        return
    torch.set_num_threads(a.threads)
    d = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    device = T.resolve_device(d)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Use --device cpu, auto or cuda[:index].")
    if device.type == "cuda":
        torch.cuda.set_device(device.index if device.index is not None else 0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU " + platform.machine()
    print(f"{hardware} | PyTorch {torch.__version__} | {folder}", flush=True)
    if not CONFIG.exists():
        raise SystemExit("Missing configs/zinc-absolute.yaml. Update benchmarking to c2319e4 or compatible.")
    cfg = T.Config.from_file(CONFIG).replace(
        seed=a.seed,
        device=str(device),
        root=str(a.root),
        batch_size=a.batch_size,
        eval_batch_size=a.eval_batch_size,
        eval_copies=a.eval_copies,
        epochs=a.epochs,
        out=str(folder),
        log_scorer_gradients=True,
    )
    if (
        cfg.estimator,
        cfg.pools,
        cfg.scorer_layers,
        cfg.scorer_optimizer,
        cfg.sampler_dtype,
        cfg.scheduler,
        cfg.eval_mode,
        cfg.learn_scores,
        cfg.pooling,
        cfg.dataset,
    ) != ("rb", 2, 2, "adam", "float64", "plateau", "sample", True, True, "zinc"):
        raise ValueError("This diagnostic expects the benchmarking ZINC absolute RB preset.")
    configs = {arm: cfg.replace(score_mode=MODES[arm], min_margin=-4.0 if arm == "E" else None) for arm in a.arms}
    print(
        "Using synthetic fixtures." if a.smoke else "Loading ZINC-12k. The first run may download and convert data.",
        flush=True,
    )
    data, probes = get_data(a, cfg)
    print(data, flush=True)
    src = BASE / "src/Lefschetz"
    digest = hashlib.sha256()
    for f in sorted(src.rglob("*.py")):
        digest.update(f.relative_to(src).as_posix().encode())
        digest.update(f.read_bytes())
    settings = {k: v for k, v in vars(a).items() if k not in ("out", "report_only", "epochs", "root")}
    meta = {
        "arms": a.arms,
        "smoke": a.smoke,
        "settings": settings,
        "revision": revision(),
        "hardware": hardware,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "device": str(device),
        "code_sha256": digest.hexdigest(),
        "script_sha256": hashlib.sha256(HERE.read_bytes()).hexdigest(),
        "data_sha256": preprocessing_sha256(data),
        "split_sha256": data.split_sha256,
        "n_train": len(data.splits["train"]),
        "n_val": len(data.splits["val"]),
        "selected_ids_sha256": {
            s: hashlib.sha256(data.splits[s].cpu().numpy().tobytes()).hexdigest() for s in ("train", "val")
        },
        "fixed_ids": {k: v.tolist() for k, v in probes.items()},
        "constants": {"A": ROOT_RADIUS, "F": LINK_RADIUS, "alpha": PENALTY, "beta": MIX},
        "configs": {arm: asdict(c) for arm, c in configs.items()},
    }
    identity = {**meta, "configs": {arm: T._experiment(asdict(c)) for arm, c in configs.items()}}
    token = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    meta.update(token=token, requested_epochs=a.epochs)
    if manifest.exists():
        old = read(manifest)
        if old["token"] != token or old["requested_epochs"] > a.epochs:
            raise SystemExit(
                "Run settings, environment or inputs differ. Use a fresh --out or restore the original settings."
            )
    elif any(p.name != ".run.lock" for p in folder.iterdir()):
        raise SystemExit("Output directory is not empty. Supply a dedicated --out directory.")
    save_json(manifest, meta)
    rows = []
    progress = {}
    for arm in a.arms:
        arm_dir = folder / arm
        arm_dir.mkdir(exist_ok=True)
        ckpt = arm_dir / "last.pt"
        progress[arm] = -1
        if ckpt.exists():
            saved = torch.load(ckpt, map_location="cpu", weights_only=True)
            if saved["token"] != token:
                raise ValueError("Incompatible checkpoint")
            progress[arm] = saved["epoch"]
            put(arm_dir / f"epoch-{saved['epoch']:04d}.json", saved["row"])
            del saved
            for t in range(progress[arm] + 1):
                rows.append(read(arm_dir / f"epoch-{t:04d}.json"))
            print(f"{arm} restored through epoch {progress[arm]}", flush=True)
    failure = folder / "failure.txt"
    failure.unlink(missing_ok=True)
    try:
        for epoch in range(a.epochs + 1):
            for arm in a.arms:
                if progress[arm] >= epoch:
                    continue
                print(f"{arm} {NAMES[arm]} | epoch {epoch}/{a.epochs}", flush=True)
                r = step(arm, epoch, a, data, probes, configs[arm], device, folder / arm, token)
                rows.append(r)
                if epoch:
                    print(
                        f"  train {r['train']['loss']:.5f}  val {r['val']['metric']:.5f}  "
                        f"train {r['train_seconds']:.2f}s  B2 vertex retention {pct(r['val'].get('kept2_0'))}",
                        flush=True,
                    )
                if "probe" in r:
                    b2 = r["probe"]["train"]["levels"]["B2 primal"]
                    print(
                        "  B2 primal | links/graph",
                        fmt(b2["links_per_graph"]),
                        "| median link grad",
                        fmt(val(b2, "gradients.link.norm.median")),
                        "| extreme P(link)",
                        pct(b2.get("link_extreme")),
                        flush=True,
                    )
                publish(folder, meta, rows)
    except (Exception, KeyboardInterrupt):
        put(failure, traceback.format_exc())
        publish(folder, meta, rows)
        raise
    publish(folder, meta, rows)


def main():
    a = args()
    a.out.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(str(a.out / ".run.lock"), timeout=0):
            run(a)
    except Timeout:
        raise SystemExit("The output folder is in use. Choose a different --out for a concurrent job.")
    except torch.cuda.OutOfMemoryError:
        raise SystemExit(
            "GPU memory exhausted. Try --batch-size 32 --eval-batch-size 16 --probe-size 16 with a fresh --out."
        )
    print("Open", (a.out / "report.html").resolve())
    print("Share", (a.out / "diagnostics.zip").resolve())


if __name__ == "__main__":
    main()
