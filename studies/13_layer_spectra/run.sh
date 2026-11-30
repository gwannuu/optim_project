#!/bin/bash
# Commands of study 13. Run from the repository root.

# desktop (RTX 3060): five runs at a time
uv run python -m scripts.run_sweep --study=13_layer_spectra --gpus=0 --jobs_per_gpu=5
