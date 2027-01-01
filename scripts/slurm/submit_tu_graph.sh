#!/bin/bash
# Submit from the login node after interactive smoke. Pass additional Slurm flags as arguments.
set -euo pipefail
cd "$(dirname "$0")/../.."
unset LD_LIBRARY_PATH LD_PRELOAD EMPOOL_GRAPH_SNAPSHOT PYTHONPATH
export PYTHONHASHSEED=0
dataset=${1:-}
case "$dataset" in
    proteins|nci1|molhiv|peptides-func) max=79 ;;
    reddit) max=39 ;;
    *) echo "Usage: $0 {proteins|nci1|molhiv|peptides-func|reddit} [--dry-run] [sbatch options]" >&2; exit 2 ;;
esac
shift
suite=--$dataset
name=$dataset-graph
extension=()
if [[ ${1:-} == --empool ]]; then
    shift
    extension=(--empool)
    name=$dataset-graph-empool
    max=9
    git ls-files --error-unmatch configs/benchmarks/graph-empool-v1.json \
        src/empool_benchmarks/graph/empool.py >/dev/null
elif [[ $dataset == reddit && ( ${1:-} == --spread || ${1:-} == --asap || ${1:-} == --dense ) ]]; then
    method=${1#--}
    shift
    suite=--reddit-$method
    name=reddit-graph-$method
    max=9
    if [[ $method == dense ]]; then max=19; fi
fi
extra=()
if [[ $suite != --reddit || ${#extension[@]} -gt 0 ]]; then
    extra=(--signal=B:USR1@180 --job-name="$name" --output="runs/slurm/$name-%A_%a.out"
           --error="runs/slurm/$name-%A_%a.err" --cpus-per-task=4 --mem=16G --gres=gpu:1)
fi
parallel=${MAX_PARALLEL:-2}
cases=${CASES-0-$max}
[[ "$parallel" =~ ^[1-9][0-9]?$ ]] && (( parallel <= max + 1 )) || { echo "MAX_PARALLEL must be 1..$((max+1))" >&2; exit 2; }
# Accept a comma-separated list of indices and inclusive ranges, without a second throttle.
[[ "$cases" =~ ^[0-9]+(-[0-9]+)?(,[0-9]+(-[0-9]+)?)*$ ]] || { echo "Invalid CASES" >&2; exit 2; }
IFS=, read -ra ranges <<< "$cases"
for part in "${ranges[@]}"; do
    first=${part%-*}
    last=${part#*-}
    if [[ ! $first =~ ^([0-9]|[1-7][0-9])$ || ! $last =~ ^([0-9]|[1-7][0-9])$ ]] || (( first > last || last > max )); then
        echo "Invalid case range $part (expected 0..$max)" >&2
        exit 2
    fi
done
dry_run=0
if [[ ${1:-} == --dry-run ]]; then
    dry_run=1
    shift
fi
rev=$(git rev-parse HEAD)
if ! git diff --quiet "$rev" -- src scripts/graph_benchmark.py scripts/slurm configs/benchmarks ||
   ! git ls-files --error-unmatch scripts/graph_benchmark.py src/empool_benchmarks/graph_protocol.py \
       src/empool_benchmarks/graph/preflight.py src/empool_benchmarks/graph/training.py \
       "configs/benchmarks/$dataset-graph-v1.json" scripts/slurm/{submit_tu_graph.sh,reddit_graph.sbatch} >/dev/null; then
    echo "Commit benchmark changes before submission. Tasks use the committed snapshot." >&2
    exit 1
fi
if [[ $dataset == molhiv || $dataset == peptides-func ]]; then
    git ls-files --error-unmatch src/empool_benchmarks/graph_metrics.py \
        "scripts/slurm/submit_${dataset//-/_}_graph.sh" >/dev/null
fi
if [[ $dataset != reddit || ${#extension[@]} -gt 0 ]]; then
    git ls-files --error-unmatch src/empool_benchmarks/graph_budget.py \
        src/empool_benchmarks/graph/{sparse,dense,asap,spread,spread_incremental,spread_sparse,spread_jobs}.py >/dev/null
    extra+=(--partition=gpu)
elif [[ $suite == --reddit-asap || $suite == --reddit-dense ]]; then
    git ls-files --error-unmatch src/empool_benchmarks/graph_budget.py \
        "src/empool_benchmarks/graph/$method.py" "configs/benchmarks/$name-v1.json" >/dev/null
    extra+=(--partition=gpu)
elif [[ $suite == --reddit-spread ]]; then
    git ls-files --error-unmatch src/empool_benchmarks/graph_budget.py \
        src/empool_benchmarks/graph/{spread,spread_incremental,spread_jobs}.py \
        configs/benchmarks/reddit-graph-spread-v1.json >/dev/null
fi
root=${BENCH_ROOT:-runs/$name-v1}
mkdir -p "$root" runs/slurm
root=$(cd "$root" && pwd -P)
.venv/bin/python scripts/graph_benchmark.py plan "$suite" "${extension[@]}" --root "$root"
[[ $(git rev-parse HEAD) == "$rev" ]] || { echo "HEAD changed while planning" >&2; exit 1; }
cmd=(sbatch "$@" "${extra[@]}" --array="$cases%$parallel" scripts/slurm/reddit_graph.sbatch "$root" "$rev" "$suite" "${extension[@]}")
if (( dry_run )); then
    printf '%q ' "${cmd[@]}"
    printf '\n'
else
    "${cmd[@]}"
fi
