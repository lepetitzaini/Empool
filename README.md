# Empool

Empool learns stochastic Morse reductions of cell complexes. The Python package
in this checkout is named `Lefschetz`.

## First run

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run
this command from the repository root. CI uses uv 0.13.15.

```sh
uv run --locked --extra cpu python scripts/smoke.py
```

uv finds or downloads Python 3.12, creates `.venv`, installs the locked CPU
dependencies and runs the model. The initial setup needs internet access.
The smoke test trains on synthetic 1D, 2D and 3D inputs and checks gradients,
matchings and integral homology after two reductions. Look for three
`H_Z OK` lines and a final `PASS`. Loss values can vary. No dataset download
or GPU is needed.

## Choose an environment

Pick one of the following commands. Both include tests and the optional
PyTorch Geometric and OGB loaders for ZINC, molhiv and Peptides. Omit
`--extra data` when working only with MANTRA or synthetic examples.

```sh
# CPU
uv sync --locked --extra cpu --extra data --extra test

# NVIDIA GPU on Linux or Windows x86-64
uv sync --locked --extra cuda --extra data --extra test
```

The reference build uses PyTorch 2.9.1. The CUDA build bundles the CUDA 12.6
runtime and requires a compatible NVIDIA driver. Check the driver with
`nvidia-smi` before training. Run `uv run --no-sync python scripts/smoke.py --device cuda`
to verify the GPU. A requested CUDA run fails if no GPU is visible.

Use exactly one of `cpu` and `cuda`. A bare `uv sync` can select the much
larger default PyPI build on Linux. After syncing, use `uv run --no-sync` to
keep the selected build and extras. Repeat the sync after changing profiles
or pulling an updated lockfile. No shell activation is required.

## Tests and training

After syncing the desired environment, run the [test suite](tests/README.md).

```sh
uv run --no-sync python -m pytest -ra
```

To run a short training job with the molecular loaders installed, prepare the
dataset once and use a separate output directory for the trial.

```sh
uv run --no-sync python scripts/prepare_data.py configs/molhiv.yaml
uv run --no-sync python scripts/train.py configs/molhiv.yaml device=cuda epochs=2 batch_size=8 eval_batch_size=8 out=runs/trial
```

For CPU training, change `device=cuda` to `device=cpu`. Training resumes a
matching checkpoint by default. Dataset preparation needs internet access
on the first run and caches files under `data/`. For a cluster, prepare the
data and sync the environment once on a compatible machine with shared
storage. Run jobs from the same checkout with `uv run --no-sync` and the
prepared cache. Recreate the environment on a new machine from `uv.lock`.

### Two-sided coupled scorer

Set `min_margin` to bound the learned link residual from below. The upper
bound remains `gap`. For raw MLP output `r`, lower bound `l` and upper
bound `u`, both primal and dual levels use

```text
rho = l + softplus(r - l) - softplus(r - u)
b   = min(a_x, a_y) + rho
```

The bound is relative to the smaller root score. A ground link uses its
single root score. When `span` raises that reference, the sampler raises
the link score by the same amount. The margin alone does not guarantee a
minimum link selection probability. Gradients can still vanish in the tails.

The output bias is calibrated so the initial residual equals `merge`.
Two-sided scoring requires `score_mode=coupled` and finite
`min_margin < merge < gap`. Omit `min_margin` to retain the original scoring,
conditioning and run IDs. Use a fresh run directory for each changed bound.

With ZINC-12k already prepared, a short check of the asymmetric setting is

```sh
uv run --no-sync python scripts/gpu_check.py configs/zinc.yaml \
  estimator=rb message_passing=flow feature_pooling=full channels=60 \
  min_margin=-2 gap=4 steps=3
```

Use the same settings with `scripts/train.py` and omit `steps` for training.
Add `device=cpu` for a CPU check.

### Absolute criticality scorer

The ZINC pilot uses two FlowMP blocks, full feature pooling, one RB training
draw and eight evaluation draws. With ZINC-12k prepared, run each arm from
the repository root. The three commands produce distinct run IDs.

```sh
uv run --no-sync python scripts/train.py configs/zinc-absolute.yaml
uv run --no-sync python scripts/train.py configs/zinc-absolute.yaml score_mode=absolute_sigmoid
uv run --no-sync python scripts/train.py configs/zinc-absolute.yaml score_mode=coupled min_margin=-4.0
```

The first two runs use the same architecture and differ only in the map
from root score `a` to criticality `c`. The third is the two-sided control.
Both new modes use `N(h) = h / sqrt(1 + ||h||²)` on each feature vector.
With `x = N(h)` and `p = N(Px)`, the scores are

```text
a_u = w_aᵀ x_u
c_u = (a_u + 2) / 4                                     (absolute_linear)
    = (sigmoid(a_u) - sigmoid(-2)) / (sigmoid(2) - sigmoid(-2))  (absolute_sigmoid)
z   = concat(N(h_link), x_u + x_v, p_u * p_v)
f   = w_fᵀ N(MLP(z))
r   = -2 c_u c_v + (1 + 2 log 2) [c_u (1 - c_v) + c_v (1 - c_u)]
b   = -logaddexp(-a_u, -a_v) + r + f
```

For a ground link the learned outside vector enters `z` and
`b = a_u + 1 - 2 c_u + f`. Both final weights start at zero, giving
`a = b = 0`. Training projects them onto Euclidean balls of radii 2 and 1,
respectively, after Adam or before each natural-gradient trial is scored.
Custom Adam loops should call `pool.scorer.project_readouts_()` after each
step. Use `merge=0` and omit `min_margin`. The default `span=30` and
`gap=4` leave these scores unchanged apart from the common shift.

The pilot enables `log_scorer_gradients=true`. In `metrics.jsonl`,
`train_b2_k1_link_grad_l2` is the epoch mean of the second block's primal
link readout gradient norm before clipping or preconditioning. The suffix
`_zero` gives the fraction of present gradients with zero norm and
`_missing` gives the fraction of batches without a gradient. Each root
and link readout has its own entries. The compatibility term enters with
unit slope, but rare forest choices can still yield small task gradients.

## Dataset protocols

Training, preparation and the GPU check resolve the same `DatasetSpec`.
Existing YAML files keep their default lifting, split and run IDs.

| Dataset | Default lifting | Other lifting | Default split |
| --- | --- | --- | --- |
| ZINC, ZINC-full, MolHIV, Peptides | `ring` | `graph` | `official` |
| PROTEINS, NCI1, REDDIT-BINARY | `graph` | — | `published` (10 folds) |
| SHREC11 | `simplicial` | — | `split16` |
| Cube Engraving | `simplicial` | — | `official` (archive) |
| MANTRA-2, MANTRA-3 | `simplicial` | — | `stratified` (60/20/20) |

For graph pooling comparisons, `lifting=graph` builds the undirected
one-dimensional complex with vertex attributes only. Bond attributes and
rings are omitted. Use the same example IDs across methods. Ring lifting
keeps the existing bond features, ring sizes and per-dataset ring bounds.

```sh
uv run --no-sync python scripts/prepare_data.py configs/zinc.yaml lifting=graph
uv run --no-sync python scripts/prepare_data.py configs/mantra2-orientability.yaml split_protocol=stratified_kfold num_folds=5 fold=0 split_seed=17
```

Pass the same overrides to `scripts/train.py`. For generated splits, `split_seed`
controls partition generation independently of the training `seed`. Sampled
evaluation uses `eval_seed` if supplied and defaults to the training seed.
With `stratified_kfold`, fold i is test and (i + 1) modulo K is validation. The rest
form the training set. Use zero-based folds, K ≥ 3 and at least K examples
per stratum. For `split_protocol=predefined`, provide
`<root>/predefined/<dataset>.json` with keys `train`, `val`, `test` and
arrays of zero-based indices in original dataset order. Use a separate
root for a different predefined partition. Subdivision follows splitting
and keeps the test order.

Preparation prints the JSON manifest path under `<root>/splits/`. Its
`splits` object contains the exact ordered indices for baseline loaders.
A conflicting manifest raises an error. Check the source version and
partition before preparing a new root. The first load of an older cache
needs write access to create this manifest. Copy it with `processed/` and
any `predefined/` files for offline use. Workers sharing a root rely on
filesystem support for advisory locks and atomic rename.

### Dataset verification and benchmarking

Prepare each config and its overrides once. All dataset tools accept multiple
YAML paths followed by shared `key=value` overrides. Use `--output path.json`
for an atomic report. Without it, preparation keeps the short console summary
and the other tools print JSON. Use separate report paths outside the cache.

```sh
cfg=configs/shrec11.yaml
uv run --no-sync python scripts/prepare_data.py "$cfg" workers=2 verify=-1 --output runs/preparation.json
uv run --no-sync python scripts/verify_data.py "$cfg" --output runs/verification.json
uv run --no-sync python scripts/dataset_stats.py "$cfg" --output runs/stats.json
uv run --no-sync python scripts/dataset_smoke.py "$cfg" device=cpu --output runs/smoke.json
```

Reports include the resolved dataset spec, feature widths and vocabularies,
partition sizes, target summaries, cell counts (min, mean, median, p95, max),
cache bytes and fingerprints. The original count excludes derived `test_sd`
examples. Balanced MANTRA reports shared source counts separately from
example overlap. A warm cache has `preprocessing_seconds: null`. On a miss
the preparation time includes any necessary downloads, conversion, checks
and cache publication. Use an empty root to measure cold preparation.

- `verify_data.py` rechecks the processed inputs even on cache hits. It checks
  coverage, target domains, feature ranges, offsets, local indices, multiplicities
  and the integer chain condition on every batch. Use `batch_size=16` to bound
  memory on large complexes. Throughput includes validation. Peak input bytes
  count the logical tensor payload of the largest visited batch. Raw MANTRA
  homology comparisons still run during initial conversion via `verify=-1`.
- `dataset_smoke.py` builds a fresh model for one shuffled optimizer step and
  checks deterministic MAP validation on one batch. It never updates a checkpoint
  or scores test examples. Step time includes backward and the optimizer. On CUDA
  it reports peak allocated PyTorch bytes through the first step, including the
  model. CPU reports null for this field. Use `scripts/gpu_check.py` for repeated
  timing and sampler comparisons.
- `prepare_subdivisions.py` populates the same held-out shards as
  `evaluate_subdivisions.py` without a model. The base config must be prepared
  balanced MANTRA with `subdivide_test=false`. Keep overrides before `--variants`.
  Omitting variants selects the dimension-specific defaults.

```sh
cfg=configs/mantra2-balanced-homeomorphism.yaml
uv run --no-sync python scripts/prepare_data.py "$cfg"
uv run --no-sync python scripts/prepare_subdivisions.py "$cfg" --variants stellar75 barycentric --bary-per-type 100 --output runs/shards.json
```

New training runs store two SHA-256 fingerprints in the best checkpoint,
resume state and summary. The split fingerprint covers the canonical manifest.
The preprocessing fingerprint covers the converter version, task, class and
feature schema, and ordered store tensors including targets and geometry.
It excludes paths and training seeds. Training-only standardization can change
these tensors when a split changes. Resume and evaluation reject mismatches.
Older checkpoints can lack either fingerprint. Check their original data
before comparing results. Only load trusted local caches and checkpoints.

```sh
uv run --no-sync python scripts/evaluate.py runs/my-run/best.pt --device cpu --output runs/validation.json
uv run --no-sync python scripts/evaluate.py runs/my-run/best.pt --split test --eval-mode sample --eval-copies 8 --eval-seed 0 --output runs/test.json
```

Standalone evaluation defaults to the validation set and the saved inference
settings. Use `--root` to relocate the data and `--batch-size` to change the
evaluation batch size. Check `unverified_fingerprints` for legacy checkpoints.
Undefined ROC AUC or AP on a split without both labels is reported as null.

### Mesh classification on SHREC11 and Cube Engraving

Use the downsampled triangular OBJ releases from [MeshCNN](https://github.com/ranahanocka/MeshCNN).
Both configs use cross-entropy and multiclass accuracy. The YAML settings are pilot choices.

```sh
uv run --no-sync python scripts/prepare_data.py configs/shrec11.yaml configs/cube-engraving.yaml workers=2 verify=-1
uv run --no-sync python scripts/gpu_check.py configs/shrec11.yaml steps=1
uv run --no-sync python scripts/train.py configs/shrec11.yaml split_seed=0 seed=0
```

| Config | Classes | Source train | Fit | Validation | Test |
| --- | ---: | ---: | ---: | ---: | ---: |
| `shrec11.yaml` | 30 | 480 | 420 | 60 | 120 |
| `cube-engraving.yaml` | 22 | 3,722 | 3,348 | 374 | 659 |

The SHREC11 `split16` protocol uses the specific archive's 16 train and 4 test
objects per class. Cube Engraving `official` uses the distributed train/test
folders. The [paper](https://arxiv.org/abs/1809.05910) reports 23 Cube classes
and 3,910/690 examples. This archive contains 22 classes and 3,722/659.
Report results as the archive variant. For model selection, `split_seed` draws
2 and 17 validation objects per class respectively from the source training
sets. Training uses the remaining objects. Changing this seed measures
validation sensitivity with a fixed test set. No augmented copies are loaded
or generated. Apply any future augmentation only after splitting, on training IDs.

The adapter checks the original archives' SHA-256 digests before reading any OBJ.
For manual preparation, place [shrec_16.tar.gz](https://dl.dropboxusercontent.com/s/w16st84r6wc57u7/shrec_16.tar.gz)
and [cubes.tar.gz](https://dl.dropboxusercontent.com/s/2bxs5f9g60wa0wr/cubes.tar.gz)
under `<root>/mesh/`. Keep the archives compressed. Copy `processed/` and
`splits/` to an offline machine. All validation seeds and feature views reuse
one raw geometry cache per dataset.

The native triangles generate the signed simplicial complex. The converter
checks indices, finite geometry, unique faces, exactly two faces per edge
and a single cycle around each vertex. Use `verify=-1` on initial preparation
to check the integer chain condition on every example. SHREC11 needs no repairs.
The pinned Cube release contains 34 collinear triangles across 33 objects.
For each, the converter replaces the longest edge with the diagonal joining
the middle vertex to the opposite vertex of the neighboring triangle.
This preserves vertex positions and cell counts. The manifest lists
`mesh_ids` in store order (sorted by class and filename), `classes`, and
`edge_flips` per affected ID. Each flip stores the two old endpoints followed
by the two new endpoints, in zero-based OBJ vertex order. Apply in list order.
Use the same repaired complexes and split manifest for every baseline.

Coordinates are centered per object and divided by maximum radius.
`store.pos` and `batch.pos` expose these coordinates separately from model
inputs. With `features=geometry`, `batch.x[1]` holds five edge features in
canonical edge order: interior dihedral angle (flat = pi), two sorted opposite
angles in radians, and two independently sorted altitude-to-edge-length ratios.
These are MeshCNN-style features with our own numerical conventions.
Each channel uses the training edges' mean and population standard deviation
(unit divisor for constant channels). The values are in
`data.info.options["edge_mean"]` and `["edge_scale"]`. Vertices and faces
start with learned constants. Use `features=constant` to remove all geometric
inputs while keeping the complex and split fixed.

### Q1.1 graph pooling on TU datasets

The three pilot configs use the original [TU datasets](https://chrsmrrs.github.io/datasets/).
Each graph becomes a simple undirected 1-complex. Vertex order and isolated
vertices are preserved. Duplicate and reverse arcs collapse, loops are
removed, and edge inputs are absent. The model uses two output logits and
cross-entropy, with accuracy as the primary metric.

| Config | Graphs | Default vertex inputs | Other choices for `features` |
| --- | ---: | --- | --- |
| `configs/proteins.yaml` | 1,113 | One continuous attribute and three one-hot label columns | `labels`, `constant`, `degree` |
| `configs/nci1.yaml` | 4,110 | 37 one-hot label columns | `constant`, `degree` |
| `configs/reddit-binary.yaml` | 2,000 | A scalar one | `degree` |

`degree` gives log(1 + undirected degree) after simplification. Keep the
same feature policy and manifest for every method in a comparison. The YAML
training settings are pilot choices, independent of the split source.

```sh
uv run --no-sync python scripts/prepare_data.py configs/proteins.yaml configs/nci1.yaml configs/reddit-binary.yaml
uv run --no-sync python scripts/gpu_check.py configs/proteins.yaml steps=1
uv run --no-sync python scripts/train.py configs/proteins.yaml fold=0 seed=0
```

`published` uses the [Errica et al. fold files](https://github.com/diningphil/gnn-comparison/tree/c524e97193e31195370efc2c3c344dd1d8f5c460/data_splits)
with their original training, validation and test indices. The files are
`CHEMICAL/PROTEINS_full`, `CHEMICAL/NCI1` and `COLLABORATIVE_1/REDDIT-BINARY`.
PROTEINS and PROTEINS_full share graph indicators, adjacency, graph labels
and vertex labels. Only indices come from the full variant. Changing the
REDDIT-BINARY input policy keeps its original fold file.

Choose `fold=0` through `fold=9` and leave `split_seed=0` for published
folds. One preparation downloads the entire fold file. The graph store is
shared across folds, and each requested fold gets a separate manifest.
For offline runs, copy both `processed/` and the full `splits/` directory,
including `splits/sources/`. Preparing a different feature policy also
requires the original archive under `tu/`.

A missing or changed download fails explicitly. For a separate split
sensitivity experiment use `split_protocol=stratified_kfold split_seed=17`.
The generated protocol rotates the validation fold. It has different
training and validation sizes from the published protocol. A single
`stratified` 60/20/20 split and local `predefined` indices are also supported.

### Q2 balanced MANTRA

The four `configs/mantra{2,3}-balanced-*.yaml` pilots use native simplicial
complexes with a learned constant per dimension. The primary task is
`homeomorphism`. The secondary task, `orientability`, reuses the exact same
examples and indices. Legacy MANTRA configs retain their original labels,
metrics and caches.

| Dimension | Types | Target per type | Total target |
| --- | ---: | ---: | ---: |
| 2 | 22 | 2,500 | 55,000 |
| 3 | 9 | 5,000 | 45,000 |

Preparation uses the [pinned MANTRA balancer](https://github.com/aidos-lab/mantra/tree/34d90949f60b069de6b4bfda2dc003d9b0ece274)
and checks the v0.0.19 release archives. The PyPI wheel with the same
version lacks this module. After syncing the Empool environment, install
the pinned code for preparation only. Its balancing routines use NetworkX,
which Empool already installs. Keep `--no-sync` when using this extra code.

```sh
uv pip install --no-deps -r requirements-mantra.txt
# Small end-to-end check on the real release
uv run --no-sync python scripts/prepare_data.py configs/mantra?-balanced-*.yaml target_count=32 verify=-1
uv run --no-sync python scripts/gpu_check.py configs/mantra3-balanced-homeomorphism.yaml target_count=32 steps=1 device=cpu
# Full targets, once, on a host with internet and enough CPU memory
uv run --no-sync python scripts/prepare_data.py configs/mantra?-balanced-*.yaml workers=2
```

The upstream generator uses Pachner moves, 2D gluing for missing types
and deduplication. If it cannot reach the requested count it fails.
Changing `n_moves`, `target_count` or `balance_seed` creates a new cohort.
The serialized cohort under `<root>/mantra/v0.0.19/` can be reused for
different features. Copy `processed/` and `splits/` to train offline, and
keep the cohort file for future conversions. Verification runs during
conversion only. `verify=-1` checks every selected complex against the
Betti and 2-torsion labels.

**Evaluation protocol.** Generate once with `balance_seed=42`. Vary
`split_seed` for stratified 60/20/20 partitions and `seed` for training.
The split unit is a balanced triangulation. The manifest records the type
vocabulary, ordered sample IDs, type IDs, original source IDs and a digest
of the triangulations. Distinct samples can share an original ancestor.
In particular, the raw 3D release has only one source each for T³ and
L(4,1). Inspect `shared_source_counts` before interpreting results. These
splits measure generalization to held-out triangulations and cannot
establish generalization to unseen augmentation families. Paired test
subdivisions, when enabled, inherit the held-out samples in test order.

No rare types are merged. Orientability is the top Betti number over
the rationals for these closed connected manifolds. Equal counts per
homeomorphism type give unequal binary counts, especially in 3D. Both
tasks select checkpoints by balanced accuracy (mean class recall) and
also log accuracy and macro F1. A smoke run with a reduced target count
is for pipeline checks only.

### Q2 paired subdivision evaluation

For the fixed vertex targets, use `max_vertices=20` in 2D and
`max_vertices=30` in 3D **during both preparation and training**.
The cap filters original sources and constrains balancing. It creates a
different cohort, split manifest and run directory. Omitting it retains
the earlier uncapped protocol. A small 2D example follows.

```sh
cfg=configs/mantra2-balanced-homeomorphism.yaml
uv run --no-sync python scripts/prepare_data.py "$cfg" target_count=32 max_vertices=20 verify=-1
uv run --no-sync python scripts/train.py "$cfg" target_count=32 max_vertices=20 name=q2-smoke epochs=1 device=cpu channels=8
uv run --no-sync python scripts/evaluate_subdivisions.py runs/q2-smoke/best.pt --controls
```

For benchmark runs, use the full target counts and normal training
settings. Leave `subdivide_test=false` and evaluate once after model
selection on the original validation split. The evaluator freezes
`best.pt` and checks its balanced split fingerprint. Earlier checkpoints
without a fingerprint are flagged with `split_verified=false`. Check their
original manifest manually. For uncapped runs, use
`--variants stellar75 stellar100 barycentric` or specify vertex targets
above the original sizes. An unreachable target fails before inference.

| Shift | 2D | 3D | Test parents |
| --- | --- | --- | --- |
| Exact vertex count | `v21` through `v24` | `v31` through `v34` | All |
| Fraction of original facets split | `stellar75`, `stellar100` | Same | All |
| All chains of faces | `barycentric` | Same | Up to 100 largest per homeomorphism type |

Each stellar move replaces a facet by cones over its boundary. The
75% count rounds to the nearest integer, ties to even. Larger targets
extend the same per-parent random permutation, exhausting each generation
before splitting children. Set `--subdivision-seed` separately from training
and sampling seeds. Barycentric selection ranks by original vertex count,
breaking ties by sample ID, including for orientability. Override the limit
with `--bary-per-type`. The data API `Lefschetz.data.subdivisions.subdivision_shards`
yields parent indices and local stores for other models. It rebuilds degree
features and checks chain conditions and simplex counts. Both tasks share
the geometry cache under `processed/subdivisions/`.

The evaluator uses the checkpoint's MAP or sample settings by default.
Use `--eval-mode sample --eval-copies 8` for probability averaging.
Each view starts from the same evaluation seed. Keep batch sizes fixed
for repeatability. Barycentric batches contain one parent. Use `--root`
or `--device` to move evaluation to another host. Optional `--controls`
fits two 100-tree random forests on the original training split, one on
simplex counts through the top dimension and one on Euler characteristic.

The default report is `subdivisions.json` beside the checkpoint. Use
`--output` to keep separate reports. Each variant lists parent indices,
counts, predictions, agreement, accuracy, macro F1 and balanced accuracy.
The ID baseline for each variant uses exactly its own parents. A positive
`drop_pp` is the loss in balanced accuracy in percentage points. Metrics
other than `drop_pp` are fractions.

## One-sample training

Use `estimator=rb` for the root-marginalized estimator. The existing YAML
files still default to RLOO. After syncing the desired environment, try

```sh
uv run --no-sync python scripts/smoke.py --estimator rb
# With CUDA and a prepared dataset
uv run --no-sync python scripts/gpu_check.py configs/molhiv.yaml estimator=rb device=cuda steps=20
uv run --no-sync python scripts/train.py configs/molhiv.yaml estimator=rb device=cuda
```

At each level, the main history determines the pairing graph and scores once.
Parallel cycle popping draws two independent forests on this graph. Only the
main draw changes the next graph, enters the reduction and routes features.
For each auxiliary component without the fixed outside root, replace its
sampled root score by the log-sum-exp over all possible roots. This includes
isolated vertices. Keep all selected auxiliary link scores. Use `estimator=mc`
to keep the sampled auxiliary roots instead, with the same sampling budget.

Both modes set training `copies=1`. Evaluation uses no auxiliary forests
and still supports `eval_copies`. Neither mode computes an exact partition
function or uses the dense fallback. The sampler raises if it exhausts
`max_rounds`. Leave `entropy_weight`, `ratio_weight` and `log_t1_entropy`
off because these require exact statistics.

For a custom loop, build `EmpoolNet(..., one_sample="rb")` and pass the
unreduced per-graph losses and `out.samples` to `Lefschetz.one_sample_loss`.
Its value equals the mean loss. Its backward adds the score gradient from
each block. The default baseline averages the other graphs' detached losses
(zero for a singleton). This assumes independent draws and no cross-graph
mixing after sampling. A custom baseline must be independent of the graph's
draws given its inputs. The returned `sample.score_delta` is a surrogate
term and cannot be used as a normalized log probability.

### Projected natural-gradient scorer optimisation

The default `scorer_optimizer=adam` preserves the original training and run IDs.
For a learned, single-trajectory RB (or MC) scorer, enable the experimental
matrix-free natural-gradient update:

```sh
uv run --no-sync python scripts/dataset_smoke.py configs/zinc.yaml estimator=rb scorer_optimizer=natural device=cuda batch_size=8
uv run --no-sync python scripts/train.py configs/zinc.yaml estimator=rb scorer_optimizer=natural device=cuda
```

The network outside the scorer still uses Adam. Scorers instead receive direct
increments from the exact conditional forest Fisher pullback (CG8), with
fixed sampled histories and detached input features. There is no extra forest
draw and the RB/MC loss is unchanged.

Defaults: `ng_step_size=0.25`, `ng_score_damping=0.001`,
`ng_parameter_damping=0.001`, `ng_cg_iterations=8`, `ng_score_cap=2.0`,
`ng_fisher_mode=full` (or `diagonal` for ablation), and FP64 Fisher/solver
arithmetic. The scorer step size follows the current/base Adam LR ratio,
including schedule and warmup after resume. Ordinary `clip` and
`weight_decay` affect Adam parameters only in this mode. Scorers are guarded
by the projected *actual* score-change cap, verified by replay/backtracking.
Rejected solves are skipped, not replaced by Adam updates. The startup
trainability guard still fails fast on nonfinite gradients.

Each metrics JSONL row reports `train_ng_step_size` and per-pool
`train_ng_b1_*`, `train_ng_b2_*`, etc. (means per batch update, status
fractions, and the maximum actual score change). Natural and Adam runs have
different configuration hashes and cannot resume one another's checkpoints.

### Natural-gradient profiling and ZINC pilot

First compare isolated-GPU step time and peak memory with the same seed, batch
size and RB estimator. These commands do not create training checkpoints:

```sh
uv run --no-sync python scripts/profile_ng.py configs/zinc.yaml estimator=rb scorer_optimizer=adam device=cuda --output runs/profile-adam.json
uv run --no-sync python scripts/profile_ng.py configs/zinc.yaml estimator=rb scorer_optimizer=natural device=cuda --output runs/profile-ng.json
```

The throughput phase has **no instrumentation**; a later short breakdown
records forward/backward, each pool's Fisher build, cached VJP setup, CG
JVP/Fisher/VJP calls, and nonlinear safeguard. CUDA events do not synchronize
at every stage. The regions are inclusive, and CUDA elapsed times include
stream gaps; they must not be added as exclusive kernel times. Peak allocated
and reserved GPU memory and padded Fisher storage are also reported. Profile
on an isolated GPU before choosing concurrency.

For a controlled pilot, prepare a 30-epoch, single-seed plan inside the repo:

```sh
uv run --no-sync python scripts/zinc_ng_pilot.py plan --root runs/zinc-ng-pilot --epochs 30 --seeds 0
# Inside a GPU allocation, start with --jobs 1 or increase only after profiling.
uv run --no-sync python scripts/zinc_ng_pilot.py run --root runs/zinc-ng-pilot --jobs 2 --diagnose
uv run --no-sync python scripts/zinc_ng_pilot.py status --root runs/zinc-ng-pilot
```

Default arms: `adam` (RB+Adam); `ng-full` (full CG8, initial step 0.25);
`ng-small` (full CG8, initial step 0.05); `ng-diag` (diagonal CG8).
Optional `ng-cg4` tests four iterations. Choose a subset with `--arms` and
more seeds with `--seeds 0 1 2`. Pass common scorer/data overrides when
creating the plan, e.g. `--set gap=4 --set min_margin=-4` if testing a bounded
scorer; every arm uses the same settings. Do not compare differently lifted
inputs or different estimators as if they were an optimizer ablation.
Use a new root for a changed experiment. The existing plan is reused on
resume; each case has its own JSON config, stdout/stderr log, and checkpoint.

`status` writes `results.csv`, with best validation MAE/epoch, runtime,
retention and NG diagnostics, including the maximum actual score change.
Select using validation, not test metrics. With `--diagnose`, completed
cases also get a fresh fixed-validation-subset `ng_diagnostic.json` for
`best.pt`; use `--diagnostic-device cuda` only if sufficient GPU headroom
is available. To diagnose best or last separately on either CPU or GPU:

```sh
uv run --no-sync python scripts/diagnose_ng.py runs/zinc-ng-pilot/runs/ng-full-s0/best.pt --split val --subset 128 --draws 4 --device cpu --output runs/diagnostic.json
```

The diagnostic reports MAP and sampled loss, MC mean-prediction loss, vertex,
edge and face retention fractions, per-level conditioned link margin quantiles,
exact root/link inclusion probabilities and cycle-popping rounds. Near-zero
or near-one marginal counts include structurally forced choices, so interpret
them jointly with margins and retention. Diagnostic draws are fresh rather
than historical training draws. Do not compare concurrent-run epoch times to
isolated step profiling as though both had the same GPU utilisation.

### Cycle-popping schedule

Pure cycle popping, including RB and MC, checks for completion after
`first_check=4` rounds, then doubles the interval up to the sampler's
`check_every` limit (8 by default). Completed forests stay fixed. The
chain-rule fallback path still checks after one round. The round limit
remains a hard guard and raises if a cycle is still detected at the limit.

At a check, `compact_threshold=0.5` rebuilds the working tensors when
graphs still popping account for at most half of the current nodes. Set
it to 0 to disable compaction or 1 to compact whenever the batch shrinks.
Main and auxiliary graphs can finish independently.

Compare the schedules on a prepared dataset using the same batch size.

```sh
uv run --no-sync python scripts/gpu_check.py configs/molhiv.yaml estimator=rb device=cuda steps=30
uv run --no-sync python scripts/gpu_check.py configs/molhiv.yaml estimator=rb device=cuda steps=30 first_check=1 compact_threshold=1
```

The second command checks earlier and compacts more aggressively. Changing
the schedule changes random number consumption, so identical seeds may
produce different samples. The target law is unchanged. Existing default
run directories are preserved. Use a fresh output directory for timing
or training comparisons across versions.

## Feature pooling

To run the integrated model, select all three options explicitly. After
syncing the desired environment, try

```sh
uv run --no-sync python scripts/smoke.py --estimator rb --feature-pooling full --message-passing flow
# With a CUDA environment and a prepared dataset
uv run --no-sync python scripts/train.py configs/molhiv.yaml estimator=rb feature_pooling=full message_passing=flow device=cuda
```

In `full` mode, each noncritical cell contributes its feature and a
relevance-weighted copy to each receiver, both scaled by the routing weight.
Relevance is an independent sigmoid of the scaled key-query dot product plus
a learned bias for the source and receiver dimensions. A split cell has a
separate gate for each receiver. The implementation uses sparse route
indices and scatter sums. It never constructs an all-pairs attention matrix.

The MLP receives the critical cell's own feature and the projected sums
for each source dimension. A bias-free residual projection also carries
the critical feature directly to the output. A critical edge receives
only its own feature. The key and query width defaults to `relevance_dim=16`.
Use `--relevance-dim` in the smoke test.

| `feature_pooling` | Operation |
| --- | --- |
| `full` | Both sums, dimension-specific projections, MLP and self residual |
| `critical` | Only the critical feature through the MLP and self residual |
| `no_relevance` | Additive sums by source dimension, MLP and self residual |
| `no_separation` | Both sums across source dimensions, sharing the key map, bias and projection across senders for each receiver rank |
| `sum` | Parameter-free sum of all routed values, including the critical feature once |
| `legacy` (default) | Previous additive MLP without a self residual, compatible with existing checkpoints |

Use `sum` with `estimator=rb` for the common aggregation benchmark. The
older `magic` and `value` estimator gates are separate from learned relevance
and still act on values when selected. Both `sum` and `no_separation` require
a common input width, as provided by `EmpoolNet`. The sum preserves this width.

## Implicit flow message passing

Set `message_passing=flow` to use FlowMP after each pooling stage. The
encoder stays cellular. The default `cellular` keeps previous run IDs
and checkpoints. Use `flow_unit` for an ablation with unit arrow weights.
All three settings work with the existing estimator options.

```sh
uv run --no-sync python scripts/smoke.py --estimator rb --message-passing flow
# After syncing the CUDA environment and preparing molhiv
uv run --no-sync python scripts/gpu_check.py configs/molhiv.yaml estimator=rb message_passing=flow device=cuda steps=20
uv run --no-sync python scripts/train.py configs/molhiv.yaml estimator=rb message_passing=flow device=cuda
```

Start from a finite regular CW complex and use `rule=mu`. FlowMP checks
for unit input facet multiplicities, which alone cannot certify regularity.
A self-loop in the original input violates this assumption. Loops created by
a reduction are supported. Each forward pass tracks the roles of eliminated
cells and recovers the cumulative matching on the original facets by
degree-one peeling. Later pairs can be nonincident in the original input.

The quotient DAG keeps one arrow per original strict face relation between
distinct blocks, including parallel arrows. Given projected survivor features
`H`, the sparse sweep applies `E.T @ (I - A)^(-1) @ E - I` to `H` by
topological substitution. It includes paths through other survivors and
excludes identity paths. The first-order backward pass sweeps in reverse.
Neither pass constructs the inverse or enumerates paths.

In `flow`, a learned sigmoid gate per original source and target dimension
pair is divided by the number of outgoing arrows of the source block.
Each rank has its own residual MLP update. In `flow_unit`, raw path counts
can grow quickly. To test other parametrizations, pass one scalar per arrow
to `FlowGraph.messages(H, weights)` in the order of `graph.src` and
`graph.dst`. Feature rows follow rank order, then pooled cell order.

The schedule is reused across the message-passing layers within each
block. For B blocks, A stored arrows and F channels, each sweep costs
O((B + A) F). This excludes strict face construction, matching recovery
and sorting. These use device tensors with some host synchronization for
variable sizes, peeling progress and wave widths. Deep paths require more
sequential waves.

## Incidence notation

**Migration from 0.1.0.** The meaning of `cx.kappa(k)` has changed. Replace
calls that expect binary values with `cx.kappa_mod2(k)`.

| Quantity | Current accessor | Previous accessor |
| --- | --- | --- |
| Multiplicity $\mu = \mu^+ + \mu^-$ | `cx.mu(k)` | `cx.mu_abs(k)` |
| Integer incidence $\kappa = \mu^+ - \mu^-$ | `cx.kappa(k)` | `cx.eps(k)` |
| Incidence modulo two | `cx.kappa_mod2(k)` | `cx.kappa(k)` |

All three tensors follow the order of `cx.mu_index[k]`. For example, a loop
at a vertex has multiplicity two and signed incidence zero. The stored
`mu_plus` and `mu_minus` counts are unchanged. The old `eps()` and `mu_abs()`
methods remain available as deprecated aliases.

Code level `k` pairs cells of dimensions `k-1` and `k`, corresponding to
$\Gamma_{k-1}$ in the paper. Use `rule=mu` (the default) for unit
multiplicity. The `rule=kappa` ablation uses unit absolute integer incidence
and can accept pairs with multiplicity greater than one. The old `rule=eps`
setting still works and shares the same run directories as `rule=kappa`.

## Graph pooling benchmarks

Install the `data` extra for PyTorch Geometric. The benchmark consumes the
same graph-lifted batches and splits as the dataset tools. It uses only vertex
features. Input edge attributes such as categorical bond IDs are ignored.

```python
from Lefschetz.data import load
from empool_benchmarks.graph import GCNBackbone, IdentityPool

data = load("proteins", lifting="graph")
batch = data.store.batch(data.splits["train"][:8])
model = GCNBackbone(data.info.in_channels[0], data.info.out_channels,
                    pools=[IdentityPool(), IdentityPool()])
out = model(batch)
print(out.prediction.shape, out.sizes)
```

The control keeps all four GCN layers by default. Two layers precede the
first pool and one follows each pool. The head reads concatenated per-graph
sums from the encoder and both blocks. Use `jk="last"` for final features
only or `readout="mean"` for averages. Keep these choices fixed across
methods. Use a fresh operator per stage for independent parameters.

Subclass `PoolingOperator` and return a `PoolingResult` with the same feature
width and graph IDs. COO entries run from source to target. Each non-loop
input edge appears in both directions, each loop once. Parallel edges remain
distinct. Optional scalar weights follow this directed order and must be
finite and nonnegative. Each GCN block normalizes its incoming adjacency
after adding a unit diagonal. These message-passing weights and extra loops
never enter the next pool. For soft assignments, `PoolingResult.from_dense`
converts a fixed number of clusters per graph and preserves gradients on
nonzero entries. Remove padding first.

The result exposes raw predictions, unweighted scalar losses (for example
`pool0.entropy`), per-stage samples and batch totals of nodes and directed
edges. Loss weights and any score-function estimator belong to the training
loop. Adapter validation is enabled by default. Use `validate=False` for
timing after checking the operators to avoid additional CUDA synchronizations.

See [graph Empool for Q1.1](docs/graph-empool-v1.md) for the CPU pilot,
paired runs and Slurm arrays on all six graph datasets.

### Sparse baselines on ZINC-12k

The [frozen Q1.1 protocol](docs/zinc-graph-v1.md) covers the graph suite.
See [running the 16 cases](docs/zinc-graph-v1.md#running-the-16-cases)
for deterministic training, verification, Slurm arrays and resumption.
Load the benchmark specification with JSON. The following example builds
one model and runs a forward pass from the repository root.

```python
import json
from pathlib import Path
from Lefschetz.data import load
from empool_benchmarks.graph import GCNBackbone, make_sparse_pools

spec = json.loads(Path("configs/benchmarks/zinc-graph-v1.json").read_text(encoding="utf-8"))
data = load("zinc", lifting="graph", split_protocol="official")
method = "sag"  # identity, topk, sag or edge
backbone = spec["backbone"]
pools = make_sparse_pools(method, backbone["channels"], spec["stages"],
                          **spec["sparse_methods"][method])
model = GCNBackbone(data.info.in_channels[0], data.info.out_channels, pools, **backbone)
batch = data.store.batch(data.splits["train"][:8])
print(model(batch).sizes)
```

For custom stacks, import `TopKPool`, `SAGPool` and `EdgePool` from
`empool_benchmarks.graph`. Each stage discards obsolete complex state.
TopK and SAG filter optional scalar weights along with the retained edges.
EdgePool sums explicit weights over each ordered cluster pair. In contrast,
the default unweighted path uses one unit per coalesced arc, so supplying
explicit ones can change the result after contraction. The native PyG
scorers do not use these weights.

## Development

Run `uv lock` after editing dependencies. Commit `pyproject.toml` and
`uv.lock` together. Check consistency with `uv lock --check`. Build the
wheel with `uv build --wheel`. CI tests the wheel on Python 3.10 and 3.12.
