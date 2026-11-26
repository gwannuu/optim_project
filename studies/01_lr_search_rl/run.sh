#!/bin/bash
# Commands of study 01. Run from the repository root.

# server1 = node1 (RTX 3090), commit a66b7e5, job 7940, when the study was still the `rl_lr` sweep:
# one shard per run, four runs at a time
sbatch -J rl_lr -w node1 --gres=shard:1 --array=0-15%4 scripts/slurm/sweep.sbatch rl_lr ~/datasets/ogbench
uv run python -m analysis.aggregate --study=01_lr_search_rl --output_dir=studies/01_lr_search_rl/results/server1

# server1: grids extended to six values (8 new runs; finished runs are skipped), six runs at a time
sbatch -J lr_rl -w node1 --gres=shard:1 --array=0-23%6 scripts/slurm/sweep.sbatch 01_lr_search_rl ~/datasets/ogbench
uv run python -m analysis.aggregate --study=01_lr_search_rl --output_dir=studies/01_lr_search_rl/results/server1
uv run python -m analysis.select_lr --study=01_lr_search_rl --machine=server1 --metric=success
