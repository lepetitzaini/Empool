#!/bin/bash
# Run on the login node. Forward site-specific resource flags to sbatch.
set -euo pipefail
cd "$(dirname "$0")/../.."
unset LD_LIBRARY_PATH LD_PRELOAD EMPOOL_GRAPH_SNAPSHOT
export PYTHONHASHSEED=0
parallel=${MAX_PARALLEL:-2}
[[ "$parallel" =~ ^([1-9]|1[0-6])$ ]] || { echo "MAX_PARALLEL must be 1..16" >&2; exit 2; }
suite=()
default_root=runs/zinc-graph-v1
indices=0-15
if [[ ${1:-} == --dense ]]; then
    shift
    suite=(--dense)
    default_root=runs/zinc-graph-dense-v1
    indices=0-7
fi
root=${BENCH_ROOT:-$default_root}
mkdir -p "$root" runs/slurm
root=$(cd "$root" && pwd -P)
if ! git diff --quiet HEAD -- src scripts/graph_benchmark.py scripts/slurm configs/benchmarks ||
   ! git ls-files --error-unmatch scripts/graph_benchmark.py src/empool_benchmarks/graph/training.py \
       configs/benchmarks/zinc-graph-dense-v1.json src/empool_benchmarks/graph/dense.py \
       scripts/slurm/zinc_graph.sbatch >/dev/null; then
    echo "Commit the benchmark patch before submitting. Jobs run the committed snapshot." >&2
    exit 1
fi
rev=$(git rev-parse HEAD)
.venv/bin/python scripts/graph_benchmark.py plan "${suite[@]}" --root "$root"
# An explicit CASES list allows retries without queuing all completed tasks.
sbatch "$@" --array="${CASES:-$indices}%$parallel" scripts/slurm/zinc_graph.sbatch "$root" "$rev" "${suite[@]}"
