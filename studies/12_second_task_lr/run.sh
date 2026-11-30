#!/bin/bash
# Commands of study 12. Run from the repository root.

# server1 = node1 (RTX 3090): one GPU per run, six runs at a time (the six Muon runs first)
sbatch -J task2lr -w node1 --array=0-11%6 scripts/slurm/sweep.sbatch 12_second_task_lr ~/datasets/ogbench
uv run python -m analysis.aggregate --study=12_second_task_lr --output_dir=studies/12_second_task_lr/results/server1

# desktop: figures from the results copied from server1
uv run python -m analysis.plot_curves --study=12_second_task_lr --results_dir=studies/12_second_task_lr/results/server1
