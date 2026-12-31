B-13. PROTEINS and NCI1 graph pooling
=====================================

Each dataset has a separate 80-case plan. Fold f uses the published training,
validation and test indices with seed f for every method. No additional split
or seed sweep is applied. The model receives one-hot vertex labels and, on
PROTEINS, the native vertex attributes. All methods see the same graph with
unit input edge weights. The YAML files prepare the data. The committed
configs/benchmarks/{proteins,nci1}-graph-v1.json files define training.

The shared GCN has width 64 and 2 + 1 + 1 layers. The head concatenates
sum readouts from all three resolutions. Use two pooling stages, no batch
normalization or dropout, batches of 32, and at most 200 epochs. Adam starts
at 0.001 without weight decay. Halve the rate on a validation cross-entropy
plateau with patience 15 and stop below 1e-5. Select the earliest checkpoint
with highest validation accuracy. Evaluate that checkpoint on the test fold.
Each method needs all ten folds for its mean and sample standard deviation.

Task indices
------------

For fold f in 0 through 9, add the offset to 8 times f.

======  ============  ============================================
Offset  Method        Pooling rule
======  ============  ============================================
0       identity      Keep every vertex
1       topk          Half by feature projection
2       sag           Half by attention
3       edge          Adaptive greedy matching
4       diffpool      Half with link and entropy losses
5       mincut        Half with cut and orthogonality losses
6       asap          Half with weighted coarsening
7       spread        Target half with exact spread scores
======  ============  ============================================

Dense assignments activate ceil(n/2) columns separately per graph at
each stage. Both auxiliary losses have unit weight at each stage. Dense
assignment head capacities use input bounds of 1024 vertices for PROTEINS
and 128 for NCI1. These bounds affect parameter counts and initialization.
The loader checks every graph against the bounds and rejects oversize
inputs without truncation. ASAP and the dense methods use the packed
implementations. SpreadEdgePool uses the dense reference through 64
vertices and incremental scoring for larger graphs.

Prepare and check
-----------------

Use a committed checkout on a network-enabled host with shared storage::

    unset LD_LIBRARY_PATH LD_PRELOAD PYTHONPATH
    .venv/bin/python scripts/prepare_data.py configs/proteins.yaml configs/nci1.yaml
    .venv/bin/python scripts/verify_data.py configs/proteins.yaml configs/nci1.yaml --output runs/tu-verify.json

Run on an interactive GPU with four CPU cores from the same checkout::

    unset LD_LIBRARY_PATH LD_PRELOAD PYTHONPATH
    export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    .venv/bin/python scripts/graph_benchmark.py smoke --proteins --fold 0 --device cuda
    .venv/bin/python scripts/graph_benchmark.py smoke --nci1 --fold 0 --device cuda

Smoke replays training and validation twice on ordinary batches and
on the largest training graphs. Check the shared initialization and
peak CUDA memory in runs/<dataset>-preflight/fold-0-*/smoke.json.
To run a short pilot on selected methods or measure exact SpreadEdgePool
preprocessing on six training size quantiles, use for example::

    .venv/bin/python scripts/graph_benchmark.py smoke --proteins --methods identity diffpool --pilot-epochs 5
    .venv/bin/python scripts/graph_benchmark.py profile --nci1 --fold 0

The optional pilot accepts 1 to 10 epochs. Including spread in a pilot
precomputes the full training and validation hierarchy. Smoke alone
prepares only the graphs it uses. No test examples are batched or assigned
during these checks. Pilot checkpoints and caches stay in the preflight
directory. The optional CPU profile uses runs/<dataset>-spread-preflight.
The --methods filter applies only to smoke and pilot runs.

Submit and monitor
------------------

On the login node, inspect the plans first. Dry runs write plan.json and
print the sbatch command. Each array defaults to 0-79%2, so both together
can use up to four GPUs. Set MAX_PARALLEL=1 on each command to limit the
two arrays together to two GPUs. Each task gets one GPU and one run::

    bash scripts/slurm/submit_tu_graph.sh proteins --dry-run
    bash scripts/slurm/submit_tu_graph.sh nci1 --dry-run
    bash scripts/slurm/submit_tu_graph.sh proteins
    bash scripts/slurm/submit_tu_graph.sh nci1
    .venv/bin/python scripts/graph_benchmark.py status --proteins
    .venv/bin/python scripts/graph_benchmark.py status --nci1

Each task uses the gpu partition, the account in reddit_graph.sbatch,
four CPU cores, 16 GiB host memory and a six-hour allocation. Production
requires an 80 GB A100. All eight methods have a cumulative 24-hour limit
per fold including preprocessing, verification, training and evaluation.
Queue time is excluded. See docs/reddit-graph-v1.rst for accounting and
terminal states. Logs use runs/slurm/<dataset>-graph-<array>_<task>.*.
Status refreshes results.csv and aggregate.csv in runs/<dataset>-graph-v1.
Accuracy is a fraction. The graphs field tracks SpreadEdgePool preprocessing.

Use CASES for a subset or a paused task. For example, to run only fold zero
and later enqueue the other nine folds, use these commands instead of the
full PROTEINS array::

    CASES=0-7 bash scripts/slurm/submit_tu_graph.sh proteins
    CASES=8-79 bash scripts/slurm/submit_tu_graph.sh proteins

Resume paused cases explicitly from the original revision and root. If
Slurm killed the supervisor, check that the allocation ended, then reconcile
the affected index against sacct before retrying. For example, for task 7::

    .venv/bin/python scripts/graph_benchmark.py reconcile --proteins --index 7
    CASES=7 bash scripts/slurm/submit_tu_graph.sh proteins

The existing submit_reddit_graph.sh entry point retains its flags, task
ordering and result paths. Earlier plans remain pinned to their own commits.
