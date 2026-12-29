"""Benchmarks as Lefschetz complexes: convert once, cache, batch fast (notes, Section 2.1).

    data = load("zinc", root="data")                       # Data(store, splits, info)
    for batch in loader(data, "train", batch_size=128, shuffle=True):
        batch = batch.to(device, non_blocking=True)
        out = model(batch.complex, batch.x, copies=4)

Datasets (standard splits, so that baselines run on identical data):
  shrec11, cube-engraving     Triangular meshes, geometric edge inputs, classification accuracy.
  proteins, nci1, reddit-binary  TU graphs with vertex inputs and published folds, accuracy.
  zinc, zinc-full             PyG ZINC (12k subset / 250k), ring lifting; regression, MAE.
  molhiv                      OGB ogbg-molhiv, scaffold split, ring lifting; binary, ROC-AUC.
  peptides-func, -struct      PyG LRGBDataset, ring lifting; multilabel AP / regression MAE.
  mantra-2, mantra-3          MANTRA surfaces / 3-manifolds (GitHub release), simplicial, no lifting;
                              task = orientability (binary), betti (regression, as MANTRA: MSE, rounded)
                              or name (multiclass); stratified 60/20/20 split from split_seed.
Ring sizes default to the CWN / CIN++ settings (ZINC 18, MolHIV 6, Peptides 8), so that comparisons
with them use the same complexes. Pass max_ring to change it. For vertex-only molecular inputs
use lifting="graph". The implementation and dataset registry live in Lefschetz.data.

Inputs per dimension (CellEmbedding specs in info.in_channels): molecules carry the atom features
(categorical), the bond features (categorical) and the ring size (categorical). MANTRA has no
features: "none" gives every cell a learned constant per dimension, "degree" gives log(1 + number of
faces) and log(1 + number of cofaces).

Storage: one flat store per dataset (all splits), as PyG's InMemoryDataset: concatenated local
incidences, cells and features with per-graph offsets, in compact dtypes. A batch is built from a
list of graph ids by a few vectorised gathers, never from per-graph Python objects.

Compute nodes may have no internet: run load() once on a machine that has (lab PC, login node),
then copy root/ over. The processed cache is root/processed/<name>-<options>.pt.
"""

from .data import Batch, ComplexStore, Data, DatasetInfo, DatasetSpec, load, loader
from .data.adapters.mantra import MANTRA_URL, mantra_raw, parse_torsion
from .data.adapters.molecular import molecule
from .data.cache import CONVERTER_VERSION
from .data.registry import RING_DEFAULTS
from .data.splits import _stratified

__all__ = [
    "Batch", "ComplexStore", "Data", "DatasetInfo", "DatasetSpec", "load", "loader",
    "MANTRA_URL", "mantra_raw", "parse_torsion", "molecule", "CONVERTER_VERSION", "RING_DEFAULTS",
]
