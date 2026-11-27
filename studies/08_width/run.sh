#!/bin/bash
# Commands of study 08. Run from the repository root.

# server1 = node1 (RTX 3090): one shard per run, six runs at a time, after study 06
sbatch -J width -w node1 --gres=shard:1 --array=0-17%6 --dependency=afterany:8049 \
    scripts/slurm/sweep.sbatch 08_width ~/datasets/ogbench
uv run python -m analysis.aggregate --study=08_width --output_dir=studies/08_width/results/server1

# desktop: figures from the results copied from server1
uv run python -m analysis.plot_curves --study=08_width --results_dir=studies/08_width/results/server1 \
    --breakdown=studies/04_step_time_breakdown/results/server1.csv
