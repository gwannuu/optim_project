#!/bin/bash
# Commands of study 11. Run from the repository root.

# server1 = node1 (RTX 3090): one GPU per run, six runs at once
sbatch -J task2 -w node1 --array=0-5 scripts/slurm/sweep.sbatch 11_second_task ~/datasets/ogbench
uv run python -m analysis.aggregate --study=11_second_task --output_dir=studies/11_second_task/results/server1

# desktop: figures from the results copied from server1
uv run python -m analysis.plot_curves --study=11_second_task --results_dir=studies/11_second_task/results/server1
