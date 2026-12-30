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
