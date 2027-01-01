# Q1.1 graph Empool

Use the existing graph runner from the repository root. The separate
`--empool` suite takes the identity cases from the frozen dataset plan.
It leaves previous arrays and outputs intact. Use matching versions of the
source and data cache on all workers.

| Dataset flag | Index | Validation selection |
| --- | --- | --- |
| default (ZINC-12k) | 0–3, one per seed | minimum MAE |
| `--proteins`, `--nci1`, `--reddit` | 0–9, one per published fold | maximum accuracy |
| `--molhiv` | 0–9, one per seed | maximum ROC-AUC |
| `--peptides-func` | 0–9, one per seed | maximum macro AP |

## Local CPU

Use Python 3.12. Commit the patch before planning or running full cases.
The runner checks for pending changes in the benchmark sources and pins
the commit. Smoke and pilot work before committing.

```bash
uv sync --locked --extra cpu --extra data
export PYTHONHASHSEED=0
uv run --no-sync python scripts/graph_benchmark.py smoke --empool --local --pilot-epochs 1
uv run --no-sync python scripts/graph_benchmark.py plan --empool --local
uv run --no-sync python scripts/graph_benchmark.py run --empool --local --index 0
uv run --no-sync python scripts/graph_benchmark.py status --empool --local
```

Add a dataset flag to each command to change dataset. Smoke checks the
initial shared weights against identity and replays training on ordinary
and large batches. Optional pilots of 1–10 epochs use training and
validation only and write to separate directories. The runner loads the
graph cache under `data` or prepares it on first use. For an offline
machine, transfer the graph cache and split manifests first. A ring
cache alone is insufficient. Pass `--data-root PATH` to smoke and run
for a nondefault cache.

For the full ZINC schedule, replace index 0 with 1, 2 and 3 for the
other seeds. Repeat a run command to resume at an epoch boundary.
Full cases evaluate test once after selecting the best validation checkpoint.
Status writes results.csv and aggregate.csv and reports a mean and sample
standard deviation only for a complete group. The default CPU directory
is `runs/zinc-graph-empool-v1-cpu`. The local plan removes GPU allocation
limits and records local_cpu. Keep these runs separate from GPU results.
Use `--local` consistently for plan, run and status.

## GPU

Use the project's CUDA environment and the same pre-staged graph cache
as the paired runs. As with the other methods, select one submission
command per study. No submission is needed for local runs.

```bash
uv sync --locked --extra cuda --extra data
PYTHONHASHSEED=0 .venv/bin/python scripts/graph_benchmark.py smoke --empool
bash scripts/slurm/submit_zinc_graph.sh --empool
.venv/bin/python scripts/graph_benchmark.py status --empool

# Other datasets. Remove --dry-run to submit.
bash scripts/slurm/submit_tu_graph.sh proteins --empool --dry-run
bash scripts/slurm/submit_tu_graph.sh nci1 --empool --dry-run
bash scripts/slurm/submit_reddit_graph.sh --empool --dry-run
bash scripts/slurm/submit_molhiv_graph.sh --empool --dry-run
bash scripts/slurm/submit_peptides_func_graph.sh --empool --dry-run
```

Production uses the existing Slurm resource settings. ZINC follows its
usual unbudgeted trainer with the Slurm allocation time limit. The other
five suites use the cumulative 24-hour A100 budget per case, including
the REDDIT extension convention. Keep the same --root across actions if
overriding the default. Check completed cases against the matching
baseline's initial_shared, split_sha256, preprocessing_sha256 and
order_sha256 for shared epochs before pooling results across revisions.

## Operator and objective

Two independent absolute-linear scorers see only current vertex embeddings
and connectivity. The edge input has width zero. For each sampled forest
the features are sums over its trees. The reduced 1-complex retains all
unselected edges, including parallel edges and loops. Each structural
loop occupies one COO entry with weight two. Reported arc counts count
entries. The shared GCN adds its usual unit diagonal only for messages.
Retention is measured, with no imposed target.

Training uses one main trajectory and the existing conditional auxiliary
draw for the root-Rao–Blackwellized estimator at each stage. The
per-graph stop-gradient correction leaves the task loss unchanged in
the forward pass. The shared Adam step is followed by readout projection.
Validation and test each use one stochastic trajectory per graph with
separate, reproducible seeds and no auxiliary draw. The same GCN,
optimizer settings, schedule, checkpoint selection, and metric functions
are used across methods. At 128 channels ZINC has 119,041 shared and
99,072 scorer parameters (218,113 total). The comparison fixes the
backbone and allows pool-specific parameter counts to vary.

For offline tests, sync with the additional `--extra test` and run
`uv run --no-sync python -m pytest -q tests/test_graph_training.py`.
