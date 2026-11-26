#!/bin/bash
# Same resources on every Slurm node: one whole GPU and 6 logical CPUs.
#   sbatch -w <node> studies/04_step_time_breakdown/measure.sbatch <machine label>

#SBATCH --job-name=step_breakdown
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=15G
#SBATCH --time=01:00:00
#SBATCH --output=slurm/%x_%j.out

set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH=. MUJOCO_GL=egl XLA_PYTHON_CLIENT_PREALLOCATE=false

exec uv run python studies/04_step_time_breakdown/measure.py --machine="$1" --dataset_dir="$HOME/datasets/ogbench"
