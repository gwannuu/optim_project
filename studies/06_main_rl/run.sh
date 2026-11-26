#!/bin/bash
# Commands of study 06. Run from the repository root.

# server1 = node1 (RTX 3090): one shard per run, six runs at a time
sbatch -J main_rl -w node1 --gres=shard:1 --array=0-15%6 scripts/slurm/sweep.sbatch 06_main_rl ~/datasets/ogbench
uv run python -m analysis.aggregate --study=06_main_rl --output_dir=studies/06_main_rl/results/server1
