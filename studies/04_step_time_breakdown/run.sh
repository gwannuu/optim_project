#!/bin/bash
# Commands of study 04. Run from the repository root; results go to results/<machine>.csv.

# desktop (i9-14900, RTX 3060): no Slurm, pinned to 6 logical CPUs like the Slurm jobs
PYTHONPATH=. MUJOCO_GL=egl XLA_PYTHON_CLIENT_PREALLOCATE=false taskset -c 0-5 \
    uv run python studies/04_step_time_breakdown/measure.py --machine=desktop --dataset_dir=$HOME/datasets/ogbench

# server1 = node1 (Xeon Gold 6348, RTX 3090)
sbatch -w node1 studies/04_step_time_breakdown/measure.sbatch server1

# server2 = node2 (EPYC 7513, RTX 3090)
sbatch -w node2 studies/04_step_time_breakdown/measure.sbatch server2

# desktop: cost of one to five iterations and of the exact SVD at the width of studies 05 and 10
PYTHONPATH=. MUJOCO_GL=egl XLA_PYTHON_CLIENT_PREALLOCATE=false taskset -c 0-5 \
    uv run python studies/04_step_time_breakdown/measure.py --machine=desktop --settings=iterations --widths=256 \
    --steps=100 --repeats=3 --output_dir=studies/04_step_time_breakdown/results/iterations

# figures: results/step_time_vs_width.pdf and gpu_share_vs_width.pdf, one panel per machine; table: results/split.csv
PYTHONPATH=. uv run python studies/04_step_time_breakdown/plot.py
