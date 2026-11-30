#!/bin/bash
# Commands of study 09. Run from the repository root.

# desktop (RTX 3060): four runs at a time
uv run python -m scripts.run_sweep --study=09_adam_lr_long --gpus=0 --jobs_per_gpu=4
uv run python -m analysis.aggregate --study=09_adam_lr_long --output_dir=studies/09_adam_lr_long/results/desktop
uv run python -m analysis.plot_curves --study=09_adam_lr_long --results_dir=studies/09_adam_lr_long/results/desktop
