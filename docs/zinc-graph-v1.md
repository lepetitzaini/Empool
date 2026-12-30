# Q1.1 · ZINC-12k graph pooling protocol v1

Frozen for the controlled comparison of pooling operators. The
[machine-readable specification](../configs/benchmarks/zinc-graph-v1.json)
records the shared settings and the first four methods. It is a benchmark
specification for the graph trainer. The existing `scripts/train.py` expects
a flat Lefschetz training config and cannot consume this file directly.

## Data and model

- Use ZINC-12k (`zinc`), the official 10,000 / 1,000 / 1,000 train,
  validation and test split, and `lifting="graph"`. Record the split and
  preprocessing hashes. Use identical example IDs across methods.
- All graph methods, including graph Empool, receive the atom type and
  undirected connectivity only. Exclude bond labels, rings and positional
  encodings. Keep the ring-lifted cellular suite and NG pilots separate.
- Use the common 128-channel GCN. Two encoder layers precede two independent
  pooling stages, each followed by one GCN layer. Retain the backbone's
  ReLU, unit diagonal for message passing and zero dropout. Sum node
  embeddings separately after the encoder and each block, concatenate the
  three graph vectors, then apply a two-layer MLP (384 → 128 → 1).
- Fix backbone width and depth across methods. Report total trainable
  parameters including the pool. The identity control retains all four GCN
  layers and all three readouts.

| Method key | Pooling at both stages | Trainable parameters |
| --- | --- | ---: |
| `identity` | Identity | 119,041 |
| `topk` | TopKPooling, ratio 0.5, tanh | 119,297 |
| `sag` | SAGPooling, GraphConv scorer, ratio 0.5, tanh | 119,557 |
| `edge` | EdgePooling, incoming softmax, score offset 0.5, dropout 0 | 119,555 |

Counts use a 28-category atom embedding and PyG 2.8.1. TopK and SAG retain
ceil(0.5 × current node count) **per graph**. EdgePool selects disjoint
edges greedily and has no target ratio. Preserve PyG's coalesced topology,
including self-loops. Use the native unweighted path (`edge_weight=None`).
Do not inject the GCN's extra diagonal into the pool.

## Training and selection

1. Train with seeds 0, 1, 2 and 3 on the same split. Pair seeds and training
   example order across methods. Use batch size 128, Adam, initial learning
   rate 0.001, zero weight decay and L1 task loss. These four methods have
   no auxiliary losses.
2. Evaluate validation MAE every epoch. Use ReduceLROnPlateau in min mode
   with factor 0.5 and patience 10. Stop when the learning rate falls below
   0.00001 or after 1,000 epochs, whichever comes first. The threshold is a
   stopping criterion, not a scheduler floor.
3. Select the earliest checkpoint with the lowest validation MAE per seed.
   Evaluate the test split only at that checkpoint. Report per-seed test
   MAE and the mean and sample standard deviation across all four seeds.
   Keep failed runs visible and retry the same configuration and seed.
4. Record commit, resolved config, software versions, seed, parameter count,
   loss curves, best epoch and validation MAE. Record per-stage node and
   directed COO counts. Compute retention as the ratio of totals across
   graphs, relative to both the preceding stage and the original input.
   Profile runtime and peak memory on an isolated device. Concurrent runs
   are suitable for predictive metrics.

Use these settings unchanged for the primary comparison. Any additional
method-specific tuning belongs to a separately labelled comparison with
the same predeclared validation budget per method. Record deviations under
a new protocol version. Keep the Empool + natural-gradient ablation separate
from the common Adam comparison.

The schedule and split follow the ZINC conventions of
[Dwivedi et al., Appendix C.1](https://jmlr.org/papers/v24/22-0567.html).
The common GCN, vertex-only inputs, pooling stages and checkpoint rule are
choices for this study.

## Running the 16 cases

Install the locked CUDA environment with the data extra. Work from the
repository root in a committed checkout. Prepare the graph cache once if
compute nodes lack network access. The ring cache alone is insufficient.

```bash
unset LD_LIBRARY_PATH LD_PRELOAD
.venv/bin/python scripts/prepare_data.py configs/zinc.yaml lifting=graph
# On an interactive GPU, verify all four operators without writing results.
PYTHONHASHSEED=0 .venv/bin/python scripts/graph_benchmark.py smoke
```

Submit from the login node. The wrapper calls sbatch and forwards account,
partition, GPU type and wall-time flags. For example, if your account and
partition are set by default, run

```bash
bash scripts/slurm/submit_zinc_graph.sh
squeue -u "$USER"
.venv/bin/python scripts/graph_benchmark.py status
```

Each array index runs one (seed, method) on one allocated GPU. The default
limit is two simultaneous allocations, with a six-hour limit **per case**.
Use a homogeneous GPU partition, with whole GPUs assigned exclusively to
tasks. Set `MAX_PARALLEL=1` for a single GPU quota. Increase the limit only
within your allocation policy. Queue delays and resource contention determine
the wall-time benefit. The scripts never start multiple training processes on
the same allocated device. They do not set CUDA_VISIBLE_DEVICES.

The order within each seed is identity, topk, sag, edge. Indices 0–3 use
seed 0, 4–7 seed 1, 8–11 seed 2 and 12–15 seed 3. The wrapper creates
`runs/zinc-graph-v1/plan.json` and pins the submitted Git revision. Each
worker extracts that revision into job-local scratch, using the checkout's
shared data cache and virtual environment. Keep the Git objects and environment
available. A changed commit, runtime, GPU model or data hash cannot be mixed
into the same result set. For a new study use a new `BENCH_ROOT` and pass
the same directory to `status --root`. To resume use the original revision.

```bash
# Retry e.g. array indices 3 and 7 after their previous tasks have stopped.
CASES=3,7 MAX_PARALLEL=1 bash scripts/slurm/submit_zinc_graph.sh --time=10:00:00
# To run just one case directly in an existing GPU allocation
PYTHONHASHSEED=0 .venv/bin/python scripts/graph_benchmark.py plan
PYTHONHASHSEED=0 .venv/bin/python scripts/graph_benchmark.py run --index 0
```

For scheduler failures or timeouts, check `sacct` and the files in
`runs/slurm/zinc-graph-<array job id>_<index>.{out,err}`. The local status
command reads files only. Pending means no training log yet and partial
means an incomplete run, which may still be running. Each successful array
task refreshes the CSVs. Run status again after the array finishes.

## Reproducibility and artifacts

- Pool construction and shared initialization use independent seeds.
  The trainer resets the backbone seed after pool construction and checks
  its initial tensor digest across methods for every seed. Training batches
  come from a dedicated CPU permutation seeded by `1000003 * seed + epoch`
  (one-based epochs). RNGs are reset at each epoch boundary. The metrics
  include a hash of the actual ordered sample IDs for paired checks.
- The launcher fixes the Python hash seed and limits CPU threading. Workers
  seed Python, NumPy and PyTorch, enable strict deterministic algorithms,
  disable TF32 and cuDNN autotuning, and set the cuBLAS workspace before
  CUDA initialization. Unsupported operations raise errors. Each new or
  resumed run first repeats two updates and one validation batch twice
  from scratch and compares metrics and model digests exactly. These checks
  use no test examples. The check is a short reproducibility probe, not a
  guarantee across hardware, library versions or all training trajectories.
- Each method-seed directory has config and smoke records, metrics.jsonl,
  last.pt and, at completion, best.pt and summary.json. last.pt atomically
  stores the current model, optimizer, scheduler, history and best snapshot.
  Interrupted epochs are replayed. Completed cases are skipped. A failed
  fit writes failure.json. Inspect Slurm logs for errors before fit starts.
- results.csv lists all 16 cases. aggregate.csv publishes mean and sample
  standard deviation only for methods with all four seeds complete.
  Per-epoch training seconds include batching and transfer. GPU memory is
  peak PyTorch allocation during training. Use isolated profiling for
  publication-quality efficiency comparisons. Zero-denominator retention
  ratios are null. The trainer supports single-target MAE.

## B-04 · Dense pooling extension

The [dense config](../configs/benchmarks/zinc-graph-dense-v1.json) adds
two methods to the frozen protocol. It inherits the graph inputs, official
split, GCN, optimizer, batch size, schedule and seed order above. Each method
has 125,233 trainable parameters, including the assignment convolutions.
The dense plan has eight cases. Even indices run DiffPool, odd indices run
MinCutPool, with seeds 0 to 3 in consecutive pairs.

Each stage uses one independent GCNConv on the current embeddings to produce
assignment logits. It adds an identity for messages only. The two heads have
32 and 16 outputs, using a fixed 64-node input capacity. Larger inputs raise
an error. For each graph with N current nodes, use the first ceil(N/2)
columns and mask the remainder **before** row softmax. The capacity is not
a target cluster count. Padding contributes no assignment mass. Compute
SᵀX and SᵀAS on the disjoint graphs, summing parallel entries in A. Return
active clusters and weighted edges to the shared GCN. This matches the
nominal TopK and SAG node counts. It does not guarantee balanced clusters.

- **DiffPool** retains the weighted diagonal. Use the Frobenius norm of
  A − SSᵀ divided by N² and the mean node assignment entropy.
- **MinCutPool** uses the negative trace ratio and the Frobenius distance
  between the unit-normalized assignment Gram matrix and unit-normalized
  identity over active columns. Use zero cut loss for zero-degree graphs.
  Remove the pooled diagonal and symmetrically normalize before the next GCN.

Compute each penalty per graph, then average over graphs. This follows
individual unpadded PyG calls even for mixed graph sizes. The training
objective adds both penalties at both stages to MAE with untuned unit
coefficients. Log the raw terms in `aux_losses` and the total in
`train.objective`. Selection, scheduling and reported scores use MAE alone.

### Launching the eight dense cases

After committing, run the smoke check on an interactive GPU. Then submit
from the login node with `--dense` first and the same site flags as B-03.
The example assumes PARTITION is set to the working GPU partition.

```bash
unset LD_LIBRARY_PATH LD_PRELOAD
PYTHONHASHSEED=0 .venv/bin/python scripts/graph_benchmark.py smoke --dense
# On the login node
bash scripts/slurm/submit_zinc_graph.sh --dense -p "${PARTITION:?set GPU partition}"
.venv/bin/python scripts/graph_benchmark.py status --dense
```

The default dense root is `runs/zinc-graph-dense-v1`. Keep it separate from
the existing sparse array. The same `--dense` flag applies to `plan` and
`run`. Each array has its own concurrency limit. If both are active, budget
for their combined allocations. The config, seed digests, checkpoint files
and CSVs follow the same layout. Before combining results, compare split
and preprocessing hashes, runtime details, per-seed shared initialization
and common epoch order hashes across roots. The commit IDs will differ.

## B-05 · ASAP

The [ASAP config](../configs/benchmarks/zinc-graph-asap-v1.json) extends
the same ZINC protocol with four cases. Array indices 0 through 3 equal
the paired seeds. The independent ASAP stages each retain ceil(N/2) centres
per graph. Use PyG 2.8.1's default local attention, LEConv fitness and
SelectTopK, with no intra-cluster GNN, attention dropout or auxiliary loss.
The expected total is 153,353 parameters including the backbone and both pools.

Use unit weights on the original graph. These encode connectivity only.
PyG discards the output weights when called without explicit edge weights.
Keep the weighted ASAP output for the next GCN and the next pool. Add
missing unit loops inside ASAP, compute SᵀAS with the selected attention
columns, and remove its diagonal before the shared GCN adds its own loops.
For differentiable coarsening, use batched dense products per graph with
zero padding up to the largest graph in the minibatch. Reject graphs above
64 nodes. This implementation targets small graphs such as ZINC.

### Launching the four ASAP cases

Commit the patch first. Use `--asap` for `plan`, `smoke`, `run` and
`status`, and as the first argument of the submission script. The default
root is `runs/zinc-graph-asap-v1`. Leave BENCH_ROOT and CASES unset for
a fresh four-seed run. The B-03 and B-04 plans and roots are unchanged.

```bash
# Interactive GPU
unset LD_LIBRARY_PATH LD_PRELOAD
PYTHONHASHSEED=0 .venv/bin/python scripts/graph_benchmark.py smoke --asap
# Login node, after smoke succeeds
bash scripts/slurm/submit_zinc_graph.sh --asap -p "${PARTITION:?set GPU partition}"
.venv/bin/python scripts/graph_benchmark.py status --asap
```

The interactive check compares the shared initialization with the identity
control and repeats the ASAP updates under strict determinism. Check the
same hashes across suites as in B-04 before combining the CSVs.

## B-06 · SpreadEdgePool

The [SpreadEdgePool config](../configs/benchmarks/zinc-graph-spread-v1.json)
inherits the original graph split, atom inputs, paired initialization, GCN,
training schedule and selection rule. The method has no learned pooling
parameters or auxiliary losses. The expected total is 119,041 parameters.

### Contraction and aggregation

Follow Algorithm 1 of [Limbeck et al. (NeurIPS 2025)](https://proceedings.neurips.cc/paper_files/paper/2025/hash/e76c24095f4f6fcd77a2e594062085a9-Abstract-Conference.html)
and the one-step diffusion metric and unit scale in the
[authors' implementation](https://github.com/aidos-lab/mag_edge_pool/tree/e5af8bd15a638014126eb79fd22f15db195dd32d).
Use the full spread change for every candidate edge, with no distance
approximation. For a connected component, form the symmetric normalized
Laplacian L. The Euclidean distances between its rows equal those between
the rows of U diag(λ) because the remaining factor Uᵀ is orthogonal.
Compute spread as the sum over vertices i of 1 / Σⱼ exp(−dᵢⱼ).
Score each edge by the absolute change after contracting that edge alone.
Other components cancel. Isolated vertices survive.

Select the lowest-scoring available edge, excluding both endpoints for
the rest of that round. Break near ties with a private random stream
keyed by run seed, dataset ID and stage. Use the reference tolerances
of 1e-8 relative and 1e-12 absolute. At each of the two stages target
ceil(N/2) vertices per graph to match TopK, SAG and ASAP. Follow the
paper's rescoring rule when a matching falls short, even at ratio 0.5.
The reference code's single-pass branch can stop earlier. Stop when
the target is reached or no non-loop edge remains.

Use simple undirected graphs for scoring. At each stage, average all
features assigned to the same final cluster, then remap and coalesce
the input arcs, retaining quotient loops as in the released PyTorch
layer. Graphs larger than 64 vertices are outside this ZINC configuration.

### Running the four cases

Use `--spread` with `plan`, `smoke`, `run` and `status`. The default
root is `runs/zinc-graph-spread-v1`. The four array indices equal seeds
0 through 3. Commit before submission and leave BENCH_ROOT and CASES
unset for a fresh array.

```bash
# Interactive GPU
unset LD_LIBRARY_PATH LD_PRELOAD
PYTHONHASHSEED=0 .venv/bin/python scripts/graph_benchmark.py smoke --spread
# Login node, after smoke succeeds
bash scripts/slurm/submit_zinc_graph.sh --spread -p "${PARTITION:?set GPU partition}"
.venv/bin/python scripts/graph_benchmark.py status --spread
```

The interactive smoke check rebuilds assignments for its small subset
in both trials. Each full run precomputes both stages on CPU once per
seed using only graph incidence. Keep `spread.pt` with the checkpoints.
On resume, the trainer checks the topology, revision, seed, options and
assignment digest. The per-run `spread.json` records the digest and
precomputation seconds. Account for this one-time cost separately from
epoch timing in any efficiency comparison. Verify the shared protocol
hashes as in B-04 before combining results.
