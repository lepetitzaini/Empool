B-15. Peptides-func graph pooling
=================================

The eight methods use the same official LRGB split. Pair seeds 0 through 9
across methods for shared initialization and epoch order. Report variability
across training runs on this fixed split. Use the nine categorical vertex
features, unit input edge weights and no bond attributes or higher cells.

The experiment is defined in configs/benchmarks/peptides-func-graph-v1.json.
Use the MolHIV width-64 GCN with 2 + 1 + 1 layers, two pooling stages,
concatenated sum readouts, no batch normalization and no dropout. Use
batches of 128 and at most 150 epochs. Adam starts at 0.001 without weight
decay. Halve the learning rate on a validation BCE plateau with patience 15
and stop below 1e-5. Each graph contributes the mean BCE over ten logits.
The dense methods retain their configured auxiliary losses.

Compute AP separately for each label across the entire split using raw
logits. Average those APs with equal weight. As in the project evaluator,
exclude constant columns and record null at those positions in ap_per_label.
A smoke subset can have no scorable labels. A full split then raises an
error. Select the earliest checkpoint attaining maximum validation AP and
evaluate it on the test split. The final CSV reports mean and sample standard
deviation as fractions after all ten seeds for that method have finished.

Data and interactive preflight
------------------------------

On a login node use the project environment with the data extra installed.
The YAML file supplies dataset settings. Override its default ring lifting
when building and checking the graph cache::

    unset LD_LIBRARY_PATH LD_PRELOAD PYTHONPATH
    .venv/bin/python scripts/prepare_data.py configs/peptides-func.yaml lifting=graph
    .venv/bin/python scripts/verify_data.py configs/peptides-func.yaml lifting=graph --output runs/peptides-func-verify.json

On an interactive A100 with four CPU cores, run the paired smoke test::

    unset LD_LIBRARY_PATH LD_PRELOAD PYTHONPATH
    export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    .venv/bin/python -X faulthandler -u scripts/graph_benchmark.py smoke --peptides-func --seed 0 --device cuda

Look for Paired smoke passed and inspect runs/peptides-func-preflight/seed-0-*/smoke.json
for ordinary and largest training batch replays and peak CUDA allocations.
The graph capacity is 512 vertices. Larger inputs fail before training.
Smoke and pilot checks use training and validation graphs only. The optional
CPU profile measures exact SpreadEdgePool on six training size quantiles.
For a short validation pilot, select methods explicitly. Including spread
in a pilot builds all training and validation assignments::

    .venv/bin/python scripts/graph_benchmark.py profile --peptides-func --seed 0
    .venv/bin/python scripts/graph_benchmark.py smoke --peptides-func --device cuda --methods identity diffpool --pilot-epochs 3

Submission and recovery
-----------------------

After smoke passes, use the same clean commit on the login node::

    bash scripts/slurm/submit_peptides_func_graph.sh --dry-run
    bash scripts/slurm/submit_peptides_func_graph.sh
    .venv/bin/python scripts/graph_benchmark.py status --peptides-func

The array defaults to 0-79%2. Each task uses one GPU. This throttle is per
array and independent of earlier submissions. To queue behind existing
arrays, pass --dependency=afterany:JOBID1:JOBID2 to the submission wrapper
with the actual parent array IDs. Use the same option for the dry run.
Task index equals eight times the seed plus the zero-based method offset
in the order identity, topk, sag, edge, diffpool, mincut, asap, spread.
To submit seed zero first, use CASES=0-7 and then CASES=8-79 in place of
the full submission.

Each task requests four CPU cores, 16 GiB host memory and six hours on the
gpu partition. Production requires an 80 GB A100. Each case has a cumulative
24-hour limit including preprocessing, training and evaluation. Queue time
is excluded. SpreadEdgePool saves up to eight graphs per resumable part.
Resume a paused case from the original revision with CASES set to its index.
If Slurm killed the supervisor, reconcile the stopped task against sacct
before retrying. For example, to reconcile and retry index 7::

    .venv/bin/python scripts/graph_benchmark.py reconcile --peptides-func --index 7
    CASES=7 bash scripts/slurm/submit_peptides_func_graph.sh

Logs use runs/slurm/peptides-func-graph-<array>_<task>.*. Status refreshes
results.csv and aggregate.csv in runs/peptides-func-graph-v1.
