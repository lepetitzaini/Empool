B-14. MolHIV graph pooling
==========================

The eight methods share the official ogbg-molhiv scaffold split. Training
seeds 0 through 9 pair initialization and example order across methods.
The ten scores describe training variability on one split. The protocol
in configs/benchmarks/molhiv-graph-v1.json uses all nine categorical atom
fields, unit input edge weights and no bond attributes or higher cells.

Use the width-64 GCN with 2 + 1 + 1 layers, two pooling stages and
concatenated sum readouts. Batch normalization and dropout are disabled.
Use batches of 128 and at most 150 epochs. Adam starts at 0.001 without
weight decay. Halve the rate on a validation BCE plateau with patience 15
and stop below 1e-5. Training uses unweighted binary cross-entropy on
logits plus the configured auxiliary losses for dense pooling.

Rank raw logits over the entire validation set each epoch. Select the
earliest checkpoint attaining maximum validation ROC-AUC, then evaluate
it on the test set. A single-class smoke subset has null ROC-AUC. Full
splits require both classes. Report mean and sample standard deviation
in fractional units once all ten scores for a method are available.

Prepare and verify
------------------

On a login node use the project environment with the data extra installed.
The lifting override is required for the graph cache. The YAML supplies
dataset settings only. Run from a clean, committed checkout::

    unset LD_LIBRARY_PATH LD_PRELOAD PYTHONPATH
    .venv/bin/python scripts/prepare_data.py configs/molhiv.yaml lifting=graph
    .venv/bin/python scripts/verify_data.py configs/molhiv.yaml lifting=graph --output runs/molhiv-verify.json

On an interactive A100 with four CPU cores check all eight methods::

    unset LD_LIBRARY_PATH LD_PRELOAD PYTHONPATH
    export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    .venv/bin/python scripts/graph_benchmark.py smoke --molhiv --seed 0 --device cuda

Inspect runs/molhiv-preflight/seed-0-*/smoke.json for deterministic
replays on ordinary and largest training batches and peak CUDA memory.
Each replay uses training and validation examples only. Dense pooling,
ASAP and SpreadEdgePool have a 512-vertex input bound. Oversize graphs
fail validation before training. The optional pilot accepts 1 to 10 epochs.
A pilot including SpreadEdgePool prepares every training and validation
hierarchy. For a shorter check and a separate training-only profile use::

    .venv/bin/python scripts/graph_benchmark.py smoke --molhiv --device cuda --methods identity diffpool --pilot-epochs 3
    .venv/bin/python scripts/graph_benchmark.py profile --molhiv --seed 0

Submit and monitor
------------------

On the login node, after paired smoke passes at the same revision::

    bash scripts/slurm/submit_molhiv_graph.sh --dry-run
    bash scripts/slurm/submit_molhiv_graph.sh
    .venv/bin/python scripts/graph_benchmark.py status --molhiv

Task index is 8 times the seed plus the zero-based method offset in
this order: identity, topk, sag, edge, diffpool, mincut, asap, spread.
The default array 0-79%2 runs at most two one-GPU tasks at once. To start
with seed zero only, use the following in place of the full submission::

    CASES=0-7 bash scripts/slurm/submit_molhiv_graph.sh
    CASES=8-79 bash scripts/slurm/submit_molhiv_graph.sh

Each task requests four CPU cores, 16 GiB host memory and six hours.
Production checks for an 80 GB A100. Each case has a cumulative 24-hour
budget including preprocessing and evaluation. Queue time is excluded.
SpreadEdgePool checkpoints up to 64 graphs per file, preserving individual
graph IDs and seeds. Resume a paused task at the original revision with
CASES set to its index. If Slurm killed the supervisor, reconcile that
index against sacct before retrying, e.g. for task 7::

    .venv/bin/python scripts/graph_benchmark.py reconcile --molhiv --index 7
    CASES=7 bash scripts/slurm/submit_molhiv_graph.sh

Slurm logs are under runs/slurm/molhiv-graph-<array>_<task>.*.
Status refreshes results.csv and aggregate.csv in runs/molhiv-graph-v1.
