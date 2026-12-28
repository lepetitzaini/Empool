"""Shared dataset interface. Source, lifting and partition choices live in DatasetSpec."""
from typing import Optional

from .cache import load_cached, manifest_path
from .registry import REGISTRY, DatasetSpec
from .storage import Batch, ComplexStore, Data, DatasetInfo, loader

__all__ = ["Batch", "ComplexStore", "Data", "DatasetInfo", "DatasetSpec", "REGISTRY",
           "load", "load_spec", "loader", "manifest_path"]


def load_spec(spec: DatasetSpec, root="data", *, verify=1000, workers=0, force=False) -> Data:
    data = load_cached(spec, REGISTRY[spec.name], root, workers, verify, force)
    if spec.split_protocol == "stratified_kfold":
        data.info.options.update(split_protocol=spec.split_protocol, fold=spec.fold, num_folds=spec.num_folds)
    elif spec.split_protocol == "predefined":
        data.info.options.pop("split_seed", None)
        data.info.options["split_protocol"] = "predefined"
    return data


def load(name: str, root: str = "data", max_ring: Optional[int] = None, task: Optional[str] = None,
         features: str = "none", split_seed: int = 0, subdivide_test: bool = False, min_class: int = 50,
         verify: int = 1000, workers: int = 0, force: bool = False, version: str = "latest", *,
         lifting: str = "auto", split_protocol: str = "auto", fold: int = 0, num_folds: int = 10) -> Data:
    """Convert once and reuse the store. See DatasetSpec for representation and split options.

    verify checks up to this many MANTRA examples during conversion (-1 for all).
    workers=0 converts locally. force rebuilds the store, preserving split integrity.
    """
    spec = DatasetSpec(name, lifting=lifting, max_ring=max_ring, task=task, features=features,
                       split_protocol=split_protocol, split_seed=split_seed, fold=fold, num_folds=num_folds,
                       subdivide_test=subdivide_test, min_class=min_class, version=version)
    return load_spec(spec, root, verify=verify, workers=workers, force=force)
