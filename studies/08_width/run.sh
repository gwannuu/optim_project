#!/bin/bash
# Commands of study 08. Run from the repository root.

# server1 = node1 (RTX 3090): one shard per run, six runs at a time, after study 06
sbatch -J width -w node1 --gres=shard:1 --array=0-17%6 --dependency=afterany:<job id of study 06> \
    scripts/slurm/sweep.sbatch 08_width ~/datasets/ogbench
uv run python -m analysis.aggregate --study=08_width --output_dir=studies/08_width/results/server1
