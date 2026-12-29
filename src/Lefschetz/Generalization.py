"""Frozen-checkpoint MANTRA generalization on paired triangulations."""
import hashlib
import io
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, f1_score

from .Training import Config, build_model, resolve_device, scores
from .data import load_spec
from .data.audit import preprocessing_sha256
from .data.subdivisions import default_variants, select_parents, subdivision_shards


def _metrics(truth, pred):
    return dict(balanced_accuracy=float(balanced_accuracy_score(truth, pred)),
                accuracy=float((truth == pred).mean()),
                macro_f1=float(f1_score(truth, pred, average="macro", zero_division=0)))


def paired_metrics(truth, original, shifted):
    """All three vectors must be in the same parent order."""
    before, after = _metrics(truth, original), _metrics(truth, shifted)
    return dict(id=before, ood=after,
                drop_pp=100 * (before["balanced_accuracy"] - after["balanced_accuracy"]),
                agreement=float((original == shifted).mean()))


def _controls(data, seed):
    from sklearn.ensemble import RandomForestClassifier

    train = data.splits["train"]
    counts = data.store.num_cells[train].numpy()
    y = data.store.y[train, 0].numpy()
    signs = (-1) ** np.arange(counts.shape[1])
    features = {"counts_rf": lambda x: x, "euler_rf": lambda x: (x @ signs)[:, None]}
    return {name: (fn, RandomForestClassifier(n_estimators=100, random_state=seed).fit(fn(counts), y))
            for name, fn in features.items()}


@torch.no_grad()
def _predict(model, shards, cfg, data, device, batch_size, copies, seed, controls):
    """Consume shards in parent order without holding a full subdivided dataset in memory."""
    generator = torch.Generator(device=device).manual_seed(seed) if cfg.eval_mode == "sample" else None
    parents, counts, predictions = [], [], []
    for ids, store in shards:
        # Original store indices are global. Subdivision stores are local to each shard.
        indices = ids if store is data.store else list(range(len(store)))
        if not torch.equal(store.y[indices], data.store.y[ids]):
            raise ValueError("subdivision parent labels changed")
        parents.extend(ids)
        counts.extend(store.num_cells[indices].tolist())
        for start in range(0, len(indices), batch_size):
            batch = store.batch(indices[start:start + batch_size]).to(device)
            out = model(batch.complex, batch.x, copies=copies, mode=cfg.eval_mode, generator=generator)
            score = scores(out.prediction, data.info.task).view(copies, len(batch), -1).mean(0)
            if not torch.isfinite(score).all():
                raise ValueError("non-finite subdivision prediction")
            pred = score[:, 0] > 0.5 if data.info.task == "binary" else score.argmax(1)
            predictions.append(pred.long().cpu())
    result = {"model": torch.cat(predictions).numpy()}
    for name, (fn, clf) in controls.items():
        result[name] = clf.predict(fn(np.asarray(counts))).astype(int)
    return parents, counts, result


def evaluate_subdivisions(checkpoint, *, root=None, device=None, variants=None, subdivision_seed=0,
                          bary_per_type=100, batch_size=None, eval_mode=None, eval_copies=None,
                          controls=False, log=print):
    """Evaluate a trusted best.pt. No optimizer, validation search or training-set subdivision."""
    contents = Path(checkpoint).read_bytes()
    digest = hashlib.sha256(contents).hexdigest()
    saved = torch.load(io.BytesIO(contents), map_location="cpu", weights_only=True)
    del contents
    if "epoch" not in saved:
        raise ValueError("expected a validation-selected best.pt")
    overrides = dict(device=device, eval_mode=eval_mode, eval_copies=eval_copies)
    cfg = Config(**saved["config"]).replace(**{k: v for k, v in overrides.items() if v is not None})
    spec = cfg.dataset_spec()
    if not spec.balanced:
        raise ValueError("subdivision evaluation requires a balanced MANTRA checkpoint")
    root = cfg.root if root is None else root
    data = load_spec(spec, root)
    info = data.info
    opts = info.options
    fingerprint = saved.get("split_sha256")
    if fingerprint is not None and fingerprint != opts["split_sha256"]:
        raise ValueError("checkpoint split does not match this MANTRA cohort and partition")
    if fingerprint is None:
        log("Legacy checkpoint without a split fingerprint. Verify the original manifest before reporting.")
    preprocessing = preprocessing_sha256(data)
    if saved.get("preprocessing_sha256") is not None and saved["preprocessing_sha256"] != preprocessing:
        raise ValueError("checkpoint preprocessing differs from the MANTRA inputs")
    variants = default_variants(info.dim) if variants is None else list(variants)
    if not variants or len(set(variants)) != len(variants):
        raise ValueError("choose at least one variant, without duplicates")
    batch_size = cfg.eval_batch_size if batch_size is None else batch_size
    if batch_size < 1 or subdivision_seed < 0:
        raise ValueError("require a positive batch size and a nonnegative subdivision seed")
    parents = {v: select_parents(data, v, bary_per_type) for v in variants}
    device = resolve_device(cfg.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = cfg.tf32
        torch.backends.cudnn.allow_tf32 = cfg.tf32
    model = build_model(cfg, info)
    model.load_state_dict(saved["model"], strict=True)
    model.to(device).eval()
    copies = cfg.eval_copies if cfg.eval_mode == "sample" and model.pools else 1
    seed = cfg.seed if cfg.eval_seed is None else cfg.eval_seed
    control_models = _controls(data, cfg.seed) if controls else {}
    cohort = opts["cohort"]

    def predict(shards, size):
        return _predict(model, shards, cfg, data, device, size, copies, seed, control_models)

    test, original_counts, original = predict([(data.splits["test"].tolist(), data.store)], batch_size)
    index = {p: i for i, p in enumerate(test)}
    truth = data.store.y[test, 0].long().numpy()
    report = dict(schema=1, checkpoint_sha256=digest, epoch=saved["epoch"], dataset=spec.split_options(),
                  task=spec.task, features=spec.features, classes=info.classes, split_sha256=opts["split_sha256"],
                  preprocessing_sha256=preprocessing, preprocessing_verified=saved.get("preprocessing_sha256") is not None,
                  split_verified=fingerprint is not None, shared_source_counts=opts["shared_source_counts"],
                  types=cohort["classes"], eval_mode=cfg.eval_mode, eval_copies=copies, eval_seed=seed,
                  training_seed=cfg.seed, device=str(device), tf32=cfg.tf32, batch_size=batch_size,
                  subdivision_seed=subdivision_seed, bary_per_type=bary_per_type, variants={})
    report["id"] = dict(parents=test, ids=[cohort["ids"][i] for i in test],
                        source_ids=[cohort["source_ids"][i] for i in test],
                        type_ids=[opts["type_ids"][i] for i in test], labels=truth.tolist(),
                        counts=original_counts, predictions={k: p.tolist() for k, p in original.items()},
                        metrics={k: _metrics(truth, p) for k, p in original.items()})
    for variant, ids in parents.items():
        size = 1 if variant == "barycentric" else batch_size
        shards = subdivision_shards(data, root, variant, seed=subdivision_seed, bary_per_type=bary_per_type)
        actual, counts, shifted = predict(shards, size)
        if actual != ids:
            raise ValueError("subdivision parent set or order changed")
        positions = [index[i] for i in ids]
        results = {k: paired_metrics(truth[positions], original[k][positions], p) for k, p in shifted.items()}
        report["variants"][variant] = dict(parents=ids, counts=counts, batch_size=size, metrics=results,
                                           predictions={k: p.tolist() for k, p in shifted.items()})
        for name, m in results.items():
            log(f"{variant} {name} n={len(ids)}  ID {m['id']['balanced_accuracy']:.2%}  "
                f"OOD {m['ood']['balanced_accuracy']:.2%}  drop {m['drop_pp']:+.2f} pp  agreement {m['agreement']:.2%}")
    return report
