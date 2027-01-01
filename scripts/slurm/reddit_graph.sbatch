#!/bin/bash
#SBATCH --job-name=reddit-graph
#SBATCH --account=recsys-y8xnv0gztug-default-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=runs/slurm/reddit-graph-%A_%a.out
#SBATCH --error=runs/slurm/reddit-graph-%A_%a.err
#SBATCH --open-mode=append
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
unset LD_LIBRARY_PATH LD_PRELOAD PYTHONPATH
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONHASHSEED=0 PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 NVIDIA_TF32_OVERRIDE=0
root=${1:?use submit_tu_graph.sh}
export EMPOOL_GRAPH_SNAPSHOT=${2:?missing revision}
tmp=$(mktemp -d "${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/empool-reddit.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
git archive "$EMPOOL_GRAPH_SNAPSHOT" src scripts/graph_benchmark.py configs/benchmarks |
    tar -x -C "$tmp"
echo "commit=$EMPOOL_GRAPH_SNAPSHOT host=$(hostname) task=$SLURM_ARRAY_TASK_ID"
runner=(.venv/bin/python "$tmp/scripts/graph_benchmark.py")
suite=${3:---reddit}
case "$suite" in
    --reddit|--reddit-spread|--reddit-asap|--reddit-dense|--proteins|--nci1|--molhiv|--peptides-func) ;;
    *) echo "Unknown graph suite $suite" >&2; exit 2 ;;
esac
extension=()
if [[ ${4:-} == --empool ]]; then extension=(--empool); fi
if [[ $suite != --reddit || ${#extension[@]} -gt 0 ]]; then
    # Slurm delivers the advance warning only to this shell. The Python
    # supervisor stops the process group and records this attempt's time.
    child=
    notify_budget() { if [[ -n $child ]]; then kill -USR1 "$child" 2>/dev/null || true; fi; }
    trap notify_budget USR1 TERM
    "${runner[@]}" run "$suite" "${extension[@]}" --index "$SLURM_ARRAY_TASK_ID" --root "$root" --data-root "$PWD/data" --device cuda &
    child=$!
    code=0
    wait "$child" || code=$?
    if (( code > 128 )) && kill -0 "$child" 2>/dev/null; then
        code=0
        wait "$child" || code=$?
    fi
    child=
    "${runner[@]}" status "$suite" "${extension[@]}" --root "$root"
    exit "$code"
fi
"${runner[@]}" run --reddit --index "$SLURM_ARRAY_TASK_ID" --root "$root" --data-root "$PWD/data" --device cuda
"${runner[@]}" status --reddit --root "$root"
