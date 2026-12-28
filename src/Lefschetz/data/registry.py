"""Resolve dataset defaults before selecting a cache or opening any raw files."""
import re
from collections.abc import Callable
from dataclasses import dataclass

from .adapters import mantra, molecular


@dataclass(frozen=True)
class Adapter:
    convert: Callable
    source: str  # shared downloads must also share a conversion lock
    liftings: tuple[str, ...]
    protocols: tuple[str, ...]
    max_ring: int | None = None


RING_DEFAULTS = {"zinc": 18, "zinc-full": 18, "molhiv": 6, "peptides-func": 8, "peptides-struct": 8}
REGISTRY = {
    name: Adapter(molecular.convert, name.split("-")[0], ("ring", "graph"), ("official",), bound)
    for name, bound in RING_DEFAULTS.items()
}
for name in ("mantra-2", "mantra-3"):
    REGISTRY[name] = Adapter(mantra.convert, name, ("simplicial",), ("stratified", "stratified_kfold", "predefined"))


@dataclass(frozen=True)
class DatasetSpec:
    """Only data choices. First supported lifting and protocol are the legacy defaults."""

    name: str
    lifting: str = "auto"
    max_ring: int | None = None
    task: str | None = None
    features: str = "none"
    split_protocol: str = "auto"
    split_seed: int = 0
    fold: int = 0
    num_folds: int = 10
    subdivide_test: bool = False
    min_class: int = 50
    version: str = "latest"

    def __post_init__(self):
        object.__setattr__(self, "name", self.name.lower())
        if self.name not in REGISTRY:
            raise ValueError(f"unknown dataset {self.name!r}")
        adapter = REGISTRY[self.name]
        for key, choices in (("lifting", adapter.liftings), ("split_protocol", adapter.protocols)):
            if getattr(self, key) == "auto":
                object.__setattr__(self, key, choices[0])
            elif getattr(self, key) not in choices:
                raise ValueError(f"{self.name} requires {key} in {choices}")
        if self.lifting == "ring":
            if self.max_ring is None:
                object.__setattr__(self, "max_ring", adapter.max_ring)
            if type(self.max_ring) is not int or self.max_ring < 3:
                raise ValueError("max_ring must be an integer >= 3")
        elif self.max_ring is not None:
            raise ValueError("max_ring requires ring lifting")
        if type(self.subdivide_test) is not bool:
            raise ValueError("subdivide_test must be a boolean")
        if type(self.split_seed) is not int or self.split_seed < 0:
            raise ValueError("split_seed must be a nonnegative integer")
        if type(self.fold) is not int or type(self.num_folds) is not int:
            raise ValueError("fold and num_folds must be integers")
        if self.split_protocol == "stratified_kfold":
            if self.num_folds < 3 or not 0 <= self.fold < self.num_folds:
                raise ValueError("require num_folds >= 3 and 0 <= fold < num_folds")
        elif self.fold != 0 or self.num_folds != 10:
            raise ValueError("fold and num_folds require stratified_kfold")
        if self.name.startswith("mantra-"):
            if self.task not in ("orientability", "betti", "name"):
                raise ValueError("MANTRA needs task = 'orientability', 'betti' or 'name'")
            if self.features not in ("none", "degree"):
                raise ValueError(f"unknown MANTRA features {self.features!r}")
            if type(self.min_class) is not int or self.min_class < 0:
                raise ValueError("min_class must be a nonnegative integer")
            if not isinstance(self.version, str) or not re.fullmatch(r"[\w-][\w.-]*", self.version):
                raise ValueError("version must be a release name")
        elif self.task is not None or self.features != "none" or self.subdivide_test:
            raise ValueError("task, features and subdivide_test are MANTRA options")

    def split_options(self) -> dict:
        result = {"name": self.name, "protocol": self.split_protocol}
        if self.task is not None:
            result.update(task=self.task, version=self.version)
            if self.task == "name":
                result["min_class"] = self.min_class
        if self.split_protocol.startswith("stratified"):
            result["split_seed"] = self.split_seed
        if self.split_protocol == "stratified_kfold":
            result.update(fold=self.fold, num_folds=self.num_folds)
        return result
