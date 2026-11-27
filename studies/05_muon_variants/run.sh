#!/bin/bash
# Commands of study 05. Run from the repository root.

# server1 = node1 (RTX 3090): one shard per run, six runs at a time, after study 08
sbatch -J variants -w node1 --gres=shard:1 --array=0-14%6 --dependency=afterany:8050 \
    scripts/slurm/sweep.sbatch 05_muon_variants ~/datasets/ogbench
uv run python -m analysis.aggregate --study=05_muon_variants --output_dir=studies/05_muon_variants/results/server1

# desktop: figures from the results copied from server1 (time axis from the runs' own logs, which share GPUs)
uv run python -m analysis.plot_curves --study=05_muon_variants --results_dir=studies/05_muon_variants/results/server1
