"""Is the collapse of Muon on antmaze-large in study 11 caused by its learning rate?

Study 11 used 1e-4 for Adam and Muon, the value selected on cube-single, without a search on this task. Muon
collapsed after 500k steps (0.05 over the last two evaluations) while Adam ended at 0.39. Here both
optimizers are run with the two next smaller learning rates of their grids, so that together with study 11
each has three values on this task.

Hypotheses
  H1  With a smaller learning rate Muon does not collapse: its success rate over the last two evaluations
      stays above 0.3 for at least one of the two values.
  H2  At the best of the three learning rates of each optimizer, Muon is not below Adam.

Same settings as study 11: IQL on antmaze-large, 800k steps, seeds 1-3. The learning rate is compared on
the seeds that are reported, because there is no time for a separate search; all three values are reported
for both optimizers. The Muon runs come first in the list so that they finish first.
"""

from configs.sweeps import rl_run


def runs():
    return [
        rl_run('antmaze-large', 'iql', optimizer, lr, seed, steps=800000, eval_interval=100000)
        for optimizer in ['muon', 'adam']
        for lr in [3e-5, 1e-5]
        for seed in [1, 2, 3]
    ]
