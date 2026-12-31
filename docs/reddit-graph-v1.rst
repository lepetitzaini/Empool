REDDIT-BINARY sparse pooling benchmark
======================================

The graph CLI's --reddit flag selects configs/benchmarks/reddit-graph-v1.json.
The YAML is used only to prepare and verify the data. Each published fold f
uses training seed f for every method, with the same initialization for the
shared weights, the same minibatch order and the original validation split.

The input is a constant scalar per vertex on the original graph. Four GCN
layers (2 + 1 + 1) have width 64. Sum readouts from all three resolutions are
concatenated before a 192 -> 64 -> 2 head. There is no batch normalization
or dropout. TopK and SAG retain half the nodes per stage. EdgePool uses
adaptive contraction. The identity control keeps all nodes.

Train for at most 200 epochs with batches of 8 and Adam at 0.001 without
weight decay. Halve the learning rate on a validation cross-entropy plateau
(patience 15) and stop before an epoch with lr below 1e-5. The earliest
checkpoint maximizing validation accuracy is used for test evaluation.
The aggregate is the unweighted mean and sample standard deviation of ten
test accuracies (fractions). Incomplete methods have blank aggregates.

Toubkal
-------

From the committed checkout, on a host with network access and shared data
storage, prepare the TU archive and the published split source once::

    unset LD_LIBRARY_PATH LD_PRELOAD
    .venv/bin/python scripts/prepare_data.py configs/reddit-binary.yaml
    .venv/bin/python scripts/verify_data.py configs/reddit-binary.yaml --output runs/reddit-preflight/verify.json

The adapter creates the other fold manifests on first access. On an
interactive GPU node run the following from the same repository root::

    unset LD_LIBRARY_PATH LD_PRELOAD PYTHONPATH
    export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    .venv/bin/python scripts/graph_benchmark.py smoke --reddit --device cuda --fold 0 --pilot-epochs 5

Omit --pilot-epochs for the quick check. Each method repeats a normal
training and validation smoke, then a full batch of the largest training
graphs by vertex count. No test graphs are batched. Check for paired smoke
success. A smoke report in runs/reddit-preflight/fold-0-*/smoke.json records
the device, split, graph sizes, replay times and peak allocated bytes.
Replay times include initialization and repeated trials. Use the optional
pilot's per-epoch metrics.jsonl under pilot/ for training times and memory.
The pilot runs 1 to 10 epochs per method and stops before test evaluation.
Its checkpoints are separate from the main benchmark.

On the login node, inspect the array plan, then submit after checking the
pilot. The dry run writes plan.json without calling sbatch::

    bash scripts/slurm/submit_reddit_graph.sh --dry-run
    bash scripts/slurm/submit_reddit_graph.sh
    .venv/bin/python scripts/graph_benchmark.py status --reddit

The default array is 0-39 with two tasks active at once. Each task requests
one GPU, four CPUs, 16 GiB host memory and six hours. Forward site options
such as --partition or --account to the submission script, after --dry-run
if used. The default account matches the committed ZINC launcher. Check the
wall time against pilot timings, especially for EdgePool. Tasks run a Git
archive of the planned commit with the shared .venv and data directory.

Task 4*f + j uses fold f and method j in order identity, TopK, SAG, EdgePool.
For example, retry only two tasks from the same commit with::

    CASES=3,7 MAX_PARALLEL=1 bash scripts/slurm/submit_reddit_graph.sh

Slurm stdout and stderr are under runs/slurm/reddit-graph-<array>_<task>.*.
The default result root is runs/reddit-graph-v1. Status refreshes results.csv
and aggregate.csv. To use a new revision, choose a fresh BENCH_ROOT and
pass the same directory to status with --root. Do not mix revisions in one
aggregate. No dense, ASAP, SpreadEdgePool or Empool runs are in this array.

B-10c. Exact SpreadEdgePool
---------------------------

The separate --reddit-spread plan extends this same REDDIT-BINARY protocol.
Index f uses published fold f and seed f, for ten cases. Each graph uses
its own topology only. Both stages target half the incoming nodes, using
the original dense scorer through 64 input vertices and B-10b incremental
scoring above 64 (128 rows per block). The 8192-node safety check rejects
an unexpected dataset without truncating or dropping any graph. The
distance approximation is never substituted. ZINC keeps its existing
configuration and the 40-case REDDIT array keeps its original mapping.

After preparing the data as above, use an interactive allocation with
four cores. The CPU profile is optional and can take a long time::

    unset LD_LIBRARY_PATH LD_PRELOAD PYTHONPATH
    export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    .venv/bin/python scripts/graph_benchmark.py smoke --reddit-spread --fold 0 --device cuda
    .venv/bin/python scripts/graph_benchmark.py profile --reddit-spread --fold 0

Smoke uses small training and validation graphs, including an incremental
training example when available. It checks identical shared initialization
with the identity control and repeats training and validation with the
prepared tables. Production repeats verification on the usual batches.
The profile selects training graphs at the 25th, 50th, 75th, 90th, 95th
and 100th vertex-count percentiles. Individual worker durations are in
spread-profile.json. Neither check batches test examples or supplies any
cache to production. Both use runs/reddit-spread-preflight. Profile times
are diagnostic only and do not establish a timeout.

On the login node, inspect the plan, submit fold zero first, then submit
the remaining cases when ready. The last two submission commands are
independent. Omit CASES to submit all ten at once::

    bash scripts/slurm/submit_reddit_graph.sh --spread --dry-run
    CASES=0 bash scripts/slurm/submit_reddit_graph.sh --spread
    .venv/bin/python scripts/graph_benchmark.py status --reddit-spread
    CASES=1-9 bash scripts/slurm/submit_reddit_graph.sh --spread

The dedicated root is runs/reddit-graph-spread-v1. Commit the patch before
planning. Place --spread first, followed by optional --dry-run and site
flags. Use the same BENCH_ROOT, --root and commit across retries. Two
array tasks can run in parallel, each with one GPU (80 GB A100 checked
at runtime), four CPU cores and 16 GiB of host memory. Each task keeps
its GPU allocation during CPU preprocessing. The job starts up to four
CPU workers with single-threaded numerical libraries. The parent commits
per-graph parts atomically. Each part is bound to the graph index, seed,
topology, options, revision and library versions. Completed parts are
reused on retry, then the completed hierarchy is saved in spread.pt.
An interrupted graph or epoch restarts from its last completed boundary.

Each fold has 86400 seconds of cumulative wall time across attempts.
The clock starts with the supervisor launching the worker and covers
imports, dataset loading, method preprocessing, smoke, training, validation,
checkpoints, test evaluation and worker shutdown. Queue time, external
preflight and Slurm shell setup are excluded. Parallel worker times overlap.
Use budget.json for cumulative timing, including failed attempts, and
results.csv for phase totals after each attempt. Training time there
includes validation and checkpoints. The seconds field in spread.json
measures only the final cache-building attempt. The status display adds
an estimate of current elapsed time while a worker is active.

Slurm requests six hours by default. Its advance warning pauses the case.
Resubmit paused indices explicitly, for example with CASES=0 and --spread.
A pause consumes elapsed time and leaves the remainder available. A hard
kill may leave a running marker. Once the job has ended, reconcile that
index against the matching sacct record before retrying::

    .venv/bin/python scripts/graph_benchmark.py reconcile --reddit-spread --index 0
    .venv/bin/python scripts/graph_benchmark.py status --reddit-spread

For a lost supervisor the conservative charge is the allocation's full
ElapsedRaw. A failed worker can also be reconciled if Slurm confirms
OUT_OF_MEMORY. Only a CUDA OOM exception counts as OOM (GPU). MemoryError
and confirmed Slurm memory kills count as OOM (CPU). Generic crashes
remain failures. TIME requires an exhausted cumulative budget. Terminal
cases cannot be restarted in this plan. Only ten completed folds produce
a mean and sample standard deviation. Keep any approximate method in a
separate ten-fold plan.

B-11. Weighted ASAP
-------------------

Use --reddit-asap for REDDIT-BINARY. The existing --asap Python option
still selects ZINC. The new plan uses the same ten published folds, seeds,
constant node features, GCN, optimization schedule and validation rule as
the four sparse controls. Both ASAP layers target half the current nodes.
The only change to coarsening is storage and evaluation of the weighted
matrix products. Each graph computes S^T A S at its own dimensions, retaining
gradients through the assignment and adjacency. No edges are pruned for
memory reasons. Inputs above 8192 vertices raise an error. Dense products
and the resulting pooled edge lists can still use substantial memory.

Run from the repository root on an interactive GPU after preparing the
same REDDIT data as above::

    unset LD_LIBRARY_PATH LD_PRELOAD PYTHONPATH
    export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    .venv/bin/python scripts/graph_benchmark.py smoke --reddit-asap --device cuda --fold 0 --pilot-epochs 5

The checks replay ordinary batches and the largest training graphs, and
compare the shared initialization with the identity model. Smoke reports,
peak allocated CUDA memory and validation-only pilot logs are under
runs/reddit-asap-preflight. Examine the largest batch and pilot timings
before launching the ten folds. The pilot never supplies production weights.

On the login node, use the same committed checkout. The submission script
takes --asap first and uses the gpu partition with the account specified
in reddit_graph.sbatch. A dry run creates the plan without submitting jobs::

    bash scripts/slurm/submit_reddit_graph.sh --asap --dry-run
    bash scripts/slurm/submit_reddit_graph.sh --asap
    .venv/bin/python scripts/graph_benchmark.py status --reddit-asap

The default array is 0-9%2. Task f trains ASAP for fold f with seed f.
Results go to runs/reddit-graph-asap-v1 and logs to runs/slurm with the
reddit-graph-asap prefix. The six-hour allocation, 24-hour cumulative limit,
A100 check and terminal states follow B-10c. ASAP has no offline hierarchy
cache. Use CASES=0 with the submission command to resume a paused first fold.
If Slurm killed the supervisor, reconcile the corresponding index first::

    .venv/bin/python scripts/graph_benchmark.py reconcile --reddit-asap --index 0

B-12. DiffPool and MinCutPool
-----------------------------

Use --reddit-dense in Python. The Python option --dense still selects
ZINC. Both REDDIT methods use the published folds, seed per fold, shared
GCN, batch size eight, optimizer, schedule and validation rule of B-08.
Each stage activates ceil(n/2) clusters for each graph independently.
The 8192-node bound sets assignment head capacity, so it also affects
parameter counts and initialization. Exceeding it raises an error.
Padding follows the largest graph in the batch.

Both stages use the ZINC auxiliary weights of one per term. DiffPool
uses link reconstruction and entropy. MinCutPool uses the cut and
orthogonality terms. Validation selection uses accuracy alone. The
assignment GCN aggregates normalized features before projecting to
the active output width. This avoids one wide message per edge and
preserves the weighted operator up to floating-point roundoff. The
shared GCN still receives every nonzero coarsened edge. Dense matrix
products and the resulting edge lists can still be expensive.

Check both methods on an interactive GPU from the repository root::

    unset LD_LIBRARY_PATH LD_PRELOAD PYTHONPATH
    export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    .venv/bin/python scripts/graph_benchmark.py smoke --reddit-dense --device cuda --fold 0 --pilot-epochs 5

Inspect runs/reddit-dense-preflight for deterministic replay on regular
and largest training batches, peak CUDA allocation, shared initialization
against identity, and validation-only pilot logs. The largest batch is
a stress test. Only production failures count towards benchmark outcomes.

After smoke passes, use the same committed revision on the login node.
Pass --dense first to the REDDIT submission script::

    bash scripts/slurm/submit_reddit_graph.sh --dense --dry-run
    bash scripts/slurm/submit_reddit_graph.sh --dense
    .venv/bin/python scripts/graph_benchmark.py status --reddit-dense

The default array is 0-19%2 on partition gpu with the account from
reddit_graph.sbatch. For fold f and seed f, task 2f runs DiffPool and
task 2f+1 runs MinCutPool. Each task gets its own GPU. Results go to
runs/reddit-graph-dense-v1 and logs to runs/slurm. The six-hour Slurm
allocation, 24-hour cumulative budget per case, A100 check and terminal
states follow B-10c. Resume paused cases with CASES, for example
CASES=0,1 for both methods on fold zero. After a hard scheduler kill,
reconcile the affected index before resubmission::

    .venv/bin/python scripts/graph_benchmark.py reconcile --reddit-dense --index 0
