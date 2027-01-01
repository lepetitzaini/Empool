"""Graph experiment bookkeeping, also usable without importing PyTorch on login nodes."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Objective:
    loss: str
    metric: str
    monitor: str
    maximize: bool

    @property
    def selection(self):
        direction = "max" if self.maximize else "min"
        return f"{direction}_val_{self.metric}"

    def improved(self, val, best):
        if best is None:
            return True
        score, previous = val[self.metric], best[f"val_{self.metric}"]
        return score > previous if self.maximize else score < previous


MAE = Objective("l1", "mae", "mae", False)
CLASSIFICATION = Objective("ce", "accuracy", "ce", True)
BINARY = Objective("bce", "rocauc", "bce", True)
MULTILABEL = Objective("bce", "ap", "bce", True)


def objective_for(spec):
    loss = spec["training"]["loss"]
    # Both molecular classification tasks use BCE, with different ranking metrics.
    if spec.get("data", {}).get("dataset") == "peptides-func":
        task = MULTILABEL if loss == MULTILABEL.loss else None
    else:
        task = {"l1": MAE, "ce": CLASSIFICATION, "bce": BINARY}.get(loss)
    if task is None or spec["selection"] != task.selection:
        raise ValueError("unsupported graph loss or checkpoint selection")
    return task


def run_name(method, seed, fold=None):
    suffix = "" if fold is None else f"-f{fold}"
    return f"{method}{suffix}-s{seed}"


def published_cases(spec, methods):
    """The i-th seed belongs to fold i. Repeated seeds across folds are valid."""
    data = spec["data"]
    if (data.get("dataset") not in ("reddit-binary", "proteins", "nci1")
            or data.get("lifting") != "graph" or data.get("split_protocol") != "published"
            or data.get("num_folds") != 10 or "fold" in data or data.get("split_seed", 0) != 0
            or objective_for(spec) != CLASSIFICATION):
        raise ValueError("expected a published ten-fold TU graph classification protocol")
    seeds = spec["seeds"]
    if (not isinstance(seeds, list) or len(seeds) != data["num_folds"]
            or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds)):
        raise ValueError("expected one nonnegative 32-bit training seed per fold")
    return [dict(method=m, seed=seed, fold=i) for i, seed in enumerate(seeds) for m in methods]
