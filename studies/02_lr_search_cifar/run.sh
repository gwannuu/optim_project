#!/bin/bash
# Commands of study 02. Run from the repository root.

# server1 = node1 (RTX 3090), commit a66b7e5, job 7941, when the study was still the `cifar_lr` sweep:
# two shards per run (a run takes 8.5 GB of GPU memory), four runs at a time
sbatch -J cifar_lr -w node1 --gres=shard:2 --array=0-15%4 scripts/slurm/sweep.sbatch cifar_lr
uv run python -m analysis.aggregate --study=02_lr_search_cifar --output_dir=studies/02_lr_search_cifar/results/server1

# server1: grids extended to six values (8 new runs; finished runs are skipped), four runs at a time
sbatch -J lr_cifar -w node1 --gres=shard:2 --array=0-23%4 scripts/slurm/sweep.sbatch 02_lr_search_cifar
uv run python -m analysis.aggregate --study=02_lr_search_cifar --output_dir=studies/02_lr_search_cifar/results/server1
uv run python -m analysis.select_lr --study=02_lr_search_cifar --machine=server1 --metric=accuracy
