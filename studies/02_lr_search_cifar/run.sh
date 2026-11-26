#!/bin/bash
# Commands of study 02. Run from the repository root.

# server1 = node1 (RTX 3090), commit a66b7e5, job 7941, when the study was still the `cifar_lr` sweep:
# two shards per run (a run takes 8.5 GB of GPU memory), four runs at a time
sbatch -J cifar_lr -w node1 --gres=shard:2 --array=0-15%4 scripts/slurm/sweep.sbatch cifar_lr
uv run python -m analysis.aggregate --study=02_lr_search_cifar --output_dir=studies/02_lr_search_cifar/results/server1
