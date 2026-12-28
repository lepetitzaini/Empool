"""Reproducible partitions on original examples, independent of their representation."""
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch import Tensor


def _stratified(strata: Sequence, fractions: tuple[float, ...], seed: int) -> dict[str, Tensor]:
    """Split ids into train/val/test, each stratum in the given proportions (rounded), from a seed."""
    rng = np.random.default_rng(seed)
    groups: dict = {}
    for i, s in enumerate(strata):
        groups.setdefault(s, []).append(i)
    out: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    for s in sorted(groups, key=str):
        ids = rng.permutation(groups[s])
        n_train = int(round(fractions[0] * len(ids)))
        n_val = int(round((fractions[0] + fractions[1]) * len(ids))) - n_train
        out["train"] += ids[:n_train].tolist()
        out["val"] += ids[n_train:n_train + n_val].tolist()
        out["test"] += ids[n_train + n_val:].tolist()
    return {k: torch.tensor(sorted(v), dtype=torch.long) for k, v in out.items()}


def partition(spec, y: Tensor, root) -> dict[str, Tensor]:
    """Partition original examples before any optional test subdivision."""
    if spec.split_protocol == "predefined":
        path = Path(root, "predefined", f"{spec.name}.json")
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or any(not isinstance(v, list) or any(type(i) is not int for i in v)
                                            for v in raw.values()):
            raise ValueError(f"expected a mapping of split names to integer lists in {path}")
        splits = {k: torch.tensor(ids, dtype=torch.long) for k, ids in raw.items()}
        validate_splits(splits, len(y))
        return splits
    # Match the v1 grouping (including lexicographic order for Betti tuples).
    if y.shape[1] == 1:
        strata = y[:, 0].long().tolist()
    else:
        strata = [tuple(row) for row in y.long().tolist()]
    if spec.split_protocol == "stratified":
        return _stratified(strata, (0.6, 0.2, 0.2), spec.split_seed)
    if spec.split_protocol != "stratified_kfold":
        raise ValueError("expected a generated split protocol")
    # Rotate a fixed set of disjoint folds. Every example is tested once.
    groups = {}
    for i, label in enumerate(strata):
        groups.setdefault(label, []).append(i)
    if min(map(len, groups.values())) < spec.num_folds:
        raise ValueError("each stratum must have at least num_folds examples")
    rng = np.random.default_rng(spec.split_seed)
    fold_ids = np.empty(len(strata), dtype=np.int64)
    start = 0
    for label in sorted(groups, key=str):
        ids = rng.permutation(groups[label])
        fold_ids[ids] = (np.arange(len(ids)) + start) % spec.num_folds
        start += len(ids)
    test = fold_ids == spec.fold
    val = fold_ids == (spec.fold + 1) % spec.num_folds
    return {key: torch.from_numpy(np.flatnonzero(mask))
            for key, mask in (("train", ~(test | val)), ("val", val), ("test", test))}


def validate_splits(splits: dict, size: int) -> None:
    """Official, predefined and generated indices must partition the original dataset."""
    if set(splits) != {"train", "val", "test"}:
        raise ValueError("expected train, val, test")
    for key, ids in splits.items():
        if ids.dtype != torch.long or ids.ndim != 1 or not len(ids):
            raise ValueError(f"{key} needs a nonempty vector of integer indices")
    ids = torch.cat(list(splits.values()))
    if not torch.equal(ids.sort().values, torch.arange(size)):
        raise ValueError("split indices overlap, are out of bounds or omit examples")
