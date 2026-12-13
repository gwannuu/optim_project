# Does Muon help in offline RL?

Course project for AI51101 Optimization for AI (UNIST, Fall 2026).

Muon orthogonalizes the momentum of every weight matrix before the update. Its analysis and experiments are
set in supervised learning with a fixed objective. This repository checks how it behaves in offline RL (IQL
on two OGBench tasks, cube-single and antmaze-large), where the networks are small MLPs trained with batch
size 256 on bootstrapped targets, and compares against SGD with momentum, Adam and AdamW. A CIFAR-10 CNN trained with the same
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
rl/         IQL training (rl/train.py), adapted from the FQL codebase; ReBRAC is included but was not used
cifar/      CIFAR-10 training (cifar/train.py)
configs/    task hyperparameters and learning-rate grids
studies/    one directory per experiment: run list, commands, results
scripts/    sweep runner
analysis/   aggregation of logs into CSV and plotting
report/     LaTeX source of the report (`report/report.tex`)
talk/       presentation slides and script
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

Every experiment belongs to a study in `studies/` (see `studies/README.md` for the list). A study holds its
run list or measurement script and a `run.sh` with the commands that were used. Finished runs are skipped,
so a study can be resumed.

```bash
uv run python -m scripts.run_sweep --study=01_lr_search_rl --gpus=0,1 --jobs_per_gpu=1
uv run python -m analysis.aggregate --study=01_lr_search_rl      # studies/01_lr_search_rl/results/
uv run python -m analysis.plot_curves --study=01_lr_search_rl --metric=success
uv run python -m analysis.report                                  # studies/index.html and one page per study
uv run python -m analysis.figures                                 # figures of the report, from all studies
python -m http.server 8000 --directory studies                   # read the reports in a browser
```

On a Slurm cluster the runs of a study can be submitted as a job array, one GPU per run:

```bash
mkdir -p slurm
sbatch -J lr_rl --array=0-15 scripts/slurm/sweep.sbatch 01_lr_search_rl ~/datasets/ogbench
```

## Protocol

- Each optimizer is tuned over six learning rates, half a decade apart (`LR_GRIDS` in `configs/sweeps.py`), on
  a seed that is not used for the reported runs; all other optimizer
  hyperparameters are fixed to the defaults of the original papers.
- Algorithm hyperparameters follow Table 6 of the FQL paper and do not depend on the optimizer.
- Number of gradient steps, batch size, network and evaluation protocol are identical across optimizers.
  Wall-clock comparisons use step times measured one run at a time (study `04_step_time_breakdown`).
- Target networks receive no optimizer update or weight decay. Weight decay and Muon act on kernels only;
  for Muon the remaining parameters use Adam.

## Results

The question, hypotheses, commands and finding of every study are listed in `studies/README.md`. Result files
are not tracked; they are produced by the commands in the `run.sh` of each study.

## Report

Once the studies have been run and aggregated, generate the figures and build the PDF report:

```bash
uv run python -m analysis.figures
cd report && latexmk -pdf report.tex
```

## Tests

```bash
uv run pytest
```

## Acknowledgments

The RL code in `rl/` is adapted from [FQL](https://github.com/seohongpark/fql) (MIT, see `rl/LICENSE`).
