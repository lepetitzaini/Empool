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
