#!/bin/bash
#SBATCH --job-name=zinc-graph
#SBATCH --account=recsys-y8xnv0gztug-default-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=runs/slurm/zinc-graph-%A_%a.out
#SBATCH --error=runs/slurm/zinc-graph-%A_%a.err
#SBATCH --open-mode=append
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
unset LD_LIBRARY_PATH LD_PRELOAD PYTHONPATH
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONHASHSEED=0 PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 NVIDIA_TF32_OVERRIDE=0
root=${1:?use submit_zinc_graph.sh}
export EMPOOL_GRAPH_SNAPSHOT=${2:?missing revision}
tmp=$(mktemp -d "${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/empool-graph.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
git archive "$EMPOOL_GRAPH_SNAPSHOT" src scripts/graph_benchmark.py configs/benchmarks/zinc-graph-v1.json |
    tar -x -C "$tmp"
echo "commit=$EMPOOL_GRAPH_SNAPSHOT host=$(hostname) task=$SLURM_ARRAY_TASK_ID"
.venv/bin/python "$tmp/scripts/graph_benchmark.py" run --index "$SLURM_ARRAY_TASK_ID" \
    --root "$root" --data-root "$PWD/data" --device cuda
.venv/bin/python "$tmp/scripts/graph_benchmark.py" status --root "$root"
