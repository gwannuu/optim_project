#!/bin/bash
# Commands of study 07. Run from the repository root.

# desktop (RTX 3060): one run at a time
uv run python -m scripts.run_sweep --study=07_main_cifar --gpus=0 --jobs_per_gpu=1
uv run python -m analysis.aggregate --study=07_main_cifar --output_dir=studies/07_main_cifar/results/desktop
uv run python -m analysis.plot_curves --study=07_main_cifar --metric=accuracy --results_dir=studies/07_main_cifar/results/desktop
