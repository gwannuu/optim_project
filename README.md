# Does Muon help in offline RL?

Course project for AI51101 Optimization for AI (UNIST, Fall 2026).

Muon orthogonalizes the momentum of every weight matrix before the update. Its analysis and experiments are
set in supervised learning with a fixed objective. This repository checks how it behaves in offline RL (IQL
and ReBRAC on OGBench), where the networks are small MLPs trained with batch size 256 on bootstrapped
targets, and compares against SGD with momentum, Adam and AdamW. A CIFAR-10 CNN trained with the same
optimizer code serves as the supervised reference.

## Setup

```bash
uv sync
```

Python 3.12 and a CUDA 12 GPU are assumed. OGBench datasets are downloaded to `~/.ogbench/data` on first
use (pass `--dataset_dir` to use another location) and CIFAR-10 to `data/`.

## Layout

```
optim/      optimizers: SGD, Adam, AdamW, AMSGrad, AdaBelief, Muon (Jordan / Kim & Oh / SVD)
rl/         IQL and ReBRAC training (rl/train.py), adapted from the FQL codebase
cifar/      CIFAR-10 training (cifar/train.py)
configs/    task hyperparameters and sweep definitions
scripts/    sweep runner and the optimizer step-time benchmark
analysis/   aggregation of logs into CSV and plotting
results/    aggregated CSV files and figures
tests/      optimizer tests
```

## Single runs

```bash
# IQL on cube-single with Muon
MUJOCO_GL=egl uv run python -m rl.train --env_name=cube-single-play-singletask-v0 \
    --agent=rl/agents/iql.py --agent.alpha=1 --agent.optimizer=muon --agent.lr=1e-3

# CIFAR-10 with AdamW
uv run python -m cifar.train --exp_name=adamw --optimizer=adamw --lr=1e-3
```

Optimizer names and their fixed hyperparameters are listed in `optim/__init__.py`. For the RL agents the
actor can be given its own optimizer with `--agent.actor_optimizer` and `--agent.actor_lr`. Each run writes
`flags.json` (all settings, the resolved optimizer hyperparameters and the git commit), `train.csv` and
`eval.csv` to `exp/<run_group>/<exp_name>/`.

## Experiments

Sweeps are defined in `configs/sweeps.py`. Finished runs are skipped, so a sweep can be resumed.

```bash
uv run python -m scripts.run_sweep --sweep=<name> --gpus=0,1 --jobs_per_gpu=1
uv run python -m analysis.aggregate --sweep=<name>
```

On a Slurm cluster the same sweep can be submitted as a job array, one GPU per run:

```bash
mkdir -p slurm
sbatch -J rl_lr --array=0-15 scripts/slurm/sweep.sbatch rl_lr ~/datasets/ogbench
```

| sweep | content | runs |
|---|---|---|
| `timing` | time per training step for every optimizer and width 256/512/1024 (run with one job) | 30 |
| `rl_lr` | learning-rate search, IQL on cube-single, 200k steps | 16 |
| `cifar_lr` | learning-rate search, CIFAR-10, 30 epochs | 16 |
| `muon_variants` | Jordan, Kim & Oh (q = 1, 2, 3) and SVD orthogonalization, IQL, width 256 | 5 |

Figures:

```bash
uv run python -m scripts.bench_optimizer_step       # results/bench_optimizer_step.csv
uv run python -m analysis.plot_bench                # time per update vs. matrix width
uv run python -m analysis.plot_curves --sweep=rl_lr --metric=success --timing=results/timing_train.csv
uv run python -m analysis.plot_curves --sweep=cifar_lr --metric=accuracy
```

## Protocol

- Each optimizer is tuned over four learning rates (`LR_GRIDS` in `configs/sweeps.py`); all other optimizer
  hyperparameters are fixed to the defaults of the original papers.
- Algorithm hyperparameters follow Table 6 of the FQL paper and do not depend on the optimizer.
- Number of gradient steps, batch size, network and evaluation protocol are identical across optimizers.
  Wall-clock comparisons use step times measured one run at a time (`timing` sweep).
- Target networks receive no optimizer update or weight decay. Weight decay and Muon act on kernels only;
  for Muon the remaining parameters use Adam.

## Tests

```bash
uv run pytest
```

## Acknowledgments

The RL code in `rl/` is adapted from [FQL](https://github.com/seohongpark/fql) (MIT, see `rl/LICENSE`).
