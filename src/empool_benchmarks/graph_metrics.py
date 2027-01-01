"""Ranking metrics on complete graph splits, independent of the training device."""
import numpy as np


def binary_rocauc(targets, scores, *, smoke_subset=False):
    """Single-task OGB ROC-AUC on raw logits. MolHIV has fully observed targets."""
    from sklearn.metrics import roc_auc_score

    if (targets.ndim != 2 or targets.shape[1] != 1 or not len(targets)
            or targets.shape != scores.shape or not np.isin(targets, (0, 1)).all()):
        raise ValueError("expected paired [N,1] scores and binary targets")
    if not np.isfinite(scores).all():
        raise FloatingPointError("non-finite binary logits")
    if targets.min() == targets.max():
        if smoke_subset:
            return None
        raise ValueError("ROC-AUC requires both classes in a complete split")
    return float(roc_auc_score(targets[:, 0], scores[:, 0]))


def peptides_ap(targets, scores, *, smoke_subset=False):
    """Macro AP on whole-split logits, with one diagnostic per label in source order."""
    from sklearn.metrics import average_precision_score

    if (targets.ndim != 2 or targets.shape[1] != 10 or not len(targets)
            or targets.shape != scores.shape or not np.isin(targets, (0, 1)).all()):
        raise ValueError("expected paired [N,10] scores and binary Peptides-func targets")
    if not np.isfinite(scores).all():
        raise FloatingPointError("non-finite Peptides-func logits")
    # Match Lefschetz.Training.metrics on constant columns. Retain the label
    # positions in JSON so the set contributing to the mean is auditable.
    values = [float(average_precision_score(y, s)) if y.min() != y.max() else None
              for y, s in zip(targets.T, scores.T)]
    valid = [value for value in values if value is not None]
    if not valid and not smoke_subset:
        raise ValueError("AP requires a label with both classes in a complete split")
    return {"ap": float(np.mean(valid)) if valid else None, "ap_per_label": values}
