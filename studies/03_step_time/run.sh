#!/bin/bash
# Commands of study 03. Run from the repository root.

# desktop (RTX 3060), commit bc947f6, when the study was still the `timing` sweep
uv run python -m scripts.run_sweep --study=03_step_time --dataset_dir=$HOME/datasets/ogbench --gpus=0 --jobs_per_gpu=1
uv run python -m analysis.aggregate --study=03_step_time --output_dir=studies/03_step_time/results/desktop
PYTHONPATH=. uv run python studies/03_step_time/bench.py --output=studies/03_step_time/results/desktop/bench_optimizer_step.csv

# server1 = node1 (RTX 3090), commit a66b7e5, jobs 7934 and 7939: one whole GPU, one run at a time
sbatch -J timing -w node1 --array=0 scripts/slurm/sweep.sbatch timing ~/datasets/ogbench
sbatch -J timing -w node1 --array=1-29%1 scripts/slurm/sweep.sbatch timing ~/datasets/ogbench
uv run python -m analysis.aggregate --study=03_step_time --output_dir=studies/03_step_time/results/server1
