#!/bin/bash
# One run of a study per array task, one GPU per task. Submit from the repository root:
#
#   mkdir -p slurm
#   sbatch -J lr_rl --array=0-15 scripts/slurm/sweep.sbatch 01_lr_search_rl ~/datasets/ogbench
#
# The array range is 0..N-1 where N is the number of runs printed by
#   uv run python -m scripts.run_sweep --study=<name> --dry_run | wc -l

#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=15G
#SBATCH --time=1-00:00:00
#SBATCH --output=slurm/%x_%A_%a.out

set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"

study=$1
dataset_dir=${2:-}

args=(--study="$study" --index="$SLURM_ARRAY_TASK_ID")
[[ -n "$dataset_dir" ]] && args+=(--dataset_dir="$dataset_dir")
exec uv run python -m scripts.run_sweep "${args[@]}"
