"""Does the difference between Adam and Muon in study 06 show up on a second task?

Studies 06 and 09 use one task, cube-single (manipulation). There Adam and Muon reach the same peak and
differ afterwards: Adam declines from 500k steps, Muon does not. This study repeats the comparison on
antmaze-large-navigate (locomotion and navigation), with the task hyperparameters of configs/tasks.py.

Hypotheses
  H1  Muon is above Adam over the last two evaluations.
  H2  Adam declines from its peak by more than Muon does.

The learning rate is not searched again on this task: both optimizers use 1e-4, the value study 01 selected
for both on cube-single. This keeps the budget at six runs (seeds 1-3) and treats the two optimizers alike,
but neither is tuned for this task. 800k steps instead of 1M, which covers the range in which Adam declined
on cube-single.
"""

from configs.sweeps import rl_run


def runs():
    return [
        rl_run('antmaze-large', 'iql', optimizer, 1e-4, seed, steps=800000, eval_interval=100000)
        for seed in [1, 2, 3]
        for optimizer in ['adam', 'muon']
    ]
