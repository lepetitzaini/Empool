"""Resolve dataset defaults before selecting a cache or opening any raw files."""
import re
from collections.abc import Callable
from dataclasses import dataclass

from .adapters import balanced as balanced_mantra
from .adapters import mantra, mesh, molecular, tu


@dataclass(frozen=True)
class Adapter:
    convert: Callable
    source: str  # shared downloads must also share a conversion lock
    liftings: tuple[str, ...]
    protocols: tuple[str, ...]
    max_ring: int | None = None
    partition: Callable | None = None  # attach after loading a split-independent store


RING_DEFAULTS = {"zinc": 18, "zinc-full": 18, "molhiv": 6, "peptides-func": 8, "peptides-struct": 8}
REGISTRY = {
    name: Adapter(molecular.convert, name.split("-")[0], ("ring", "graph"), ("official",), bound)
    for name, bound in RING_DEFAULTS.items()
}
for name, source in mesh.SOURCES.items():
    REGISTRY[name] = Adapter(mesh.convert, name, ("simplicial",), (source.protocol,), partition=mesh.splits)
for name in tu.SOURCES:
    REGISTRY[name] = Adapter(tu.convert, name, ("graph",),
                             ("published", "stratified_kfold", "stratified", "predefined"), partition=tu.splits)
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
    balanced: bool = False
    balance_seed: int = 42
    target_count: int | None = None
    n_moves: int = 30
    max_vertices: int | None = None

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
        elif self.split_protocol == "published":
            if self.num_folds != 10 or not 0 <= self.fold < 10 or self.split_seed != 0:
                raise ValueError("published splits require num_folds=10, fold in 0..9 and split_seed=0")
        elif self.fold != 0 or self.num_folds != 10:
            raise ValueError("fold and num_folds require stratified_kfold")
        if type(self.balanced) is not bool:
            raise ValueError("balanced must be a boolean")
        if self.max_vertices is not None:
            if not self.balanced or type(self.max_vertices) is not int or self.max_vertices < 1:
                raise ValueError("max_vertices requires balanced MANTRA and a positive integer")
        if self.balanced:
            if not self.name.startswith("mantra-") or self.task not in ("name", "homeomorphism", "orientability"):
                raise ValueError("balanced MANTRA requires task=homeomorphism or orientability")
            if self.task == "name":
                object.__setattr__(self, "task", "homeomorphism")
            if self.version not in ("latest", balanced_mantra.VERSION) or self.min_class != 50:
                raise ValueError("balanced MANTRA is version-pinned and does not merge rare classes")
            object.__setattr__(self, "version", balanced_mantra.VERSION)
            if self.target_count is None:
                object.__setattr__(self, "target_count", 2500 if self.name == "mantra-2" else 5000)
            for key, minimum in (("balance_seed", 0), ("target_count", 5), ("n_moves", 1)):
                if type(getattr(self, key)) is not int or getattr(self, key) < minimum:
                    raise ValueError(f"{key} must be an integer >= {minimum}")
        elif self.target_count is not None or self.n_moves != 30 or self.balance_seed != 42:
            raise ValueError("target_count, n_moves and balance_seed require balanced MANTRA")
        if self.name in mesh.SOURCES:
            if self.features == "none":
                object.__setattr__(self, "features", "geometry")
            if self.features not in ("geometry", "constant"):
                raise ValueError("mesh features must be geometry or constant")
            if self.task is not None or self.subdivide_test or self.min_class != 50 or self.version != "latest":
                raise ValueError("MANTRA options do not apply to meshes")
        elif self.name in tu.SOURCES:
            choices = tu.SOURCES[self.name].features
            if self.features == "none":  # legacy default for unspecified features
                object.__setattr__(self, "features", choices[0])
            if self.features not in choices:
                raise ValueError(f"{self.name} requires features in {choices}")
            if self.task is not None or self.subdivide_test or self.min_class != 50 or self.version != "latest":
                raise ValueError("MANTRA options do not apply to TU datasets")
        elif self.name.startswith("mantra-"):
            if not self.balanced and self.task not in ("orientability", "betti", "name"):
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
        if self.balanced:
            result.update(task="homeomorphism", balanced=True, balance_seed=self.balance_seed,
                          target_count=self.target_count, n_moves=self.n_moves, balancer=balanced_mantra.REVISION)
            if self.max_vertices is not None:
                result["max_vertices"] = self.max_vertices
        if self.name in mesh.SOURCES:
            source = mesh.SOURCES[self.name]
            result.update(archive_sha256=source.archive_sha256, split_seed=self.split_seed,
                          validation_per_class=source.validation_per_class)
        if self.split_protocol.startswith("stratified"):
            result["split_seed"] = self.split_seed
        if self.split_protocol == "published":
            source = tu.SOURCES[self.name]
            result.update(source=tu.SPLIT_REVISION, split_path=source.split_path, fold=self.fold, num_folds=10)
        if self.name in tu.SOURCES:
            result["archive_sha256"] = tu.SOURCES[self.name].archive_sha256
        if self.split_protocol == "stratified_kfold":
            result.update(fold=self.fold, num_folds=self.num_folds)
        return result
