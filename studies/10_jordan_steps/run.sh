#!/bin/bash
# Commands of study 10. Run from the repository root.

# desktop (RTX 3060): four runs at a time
uv run python -m scripts.run_sweep --study=10_jordan_steps --gpus=0 --jobs_per_gpu=4
uv run python -m analysis.aggregate --study=10_jordan_steps --output_dir=studies/10_jordan_steps/results/desktop
uv run python -m analysis.plot_curves --study=10_jordan_steps --results_dir=studies/10_jordan_steps/results/desktop
