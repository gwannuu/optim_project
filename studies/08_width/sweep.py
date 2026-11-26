"""How do the benefit and the cost of Muon change with the width of the network?

Hypotheses
  H1  Per step, the gap between Muon and Adam does not shrink as the width grows.
  H2  Per unit of time it does: the step-time ratio of study 04 grows with the width, so the width at
      which Muon stops paying off depends on the machine.

IQL on cube-single for 300k steps at widths 256, 512 and 1024, Adam against Muon, seeds 1-3. The learning
rates are the ones tuned at width 512 in study 01 and are not re-tuned per width.
"""

from configs.sweeps import TUNED_LR, rl_run


def runs():
    return [
        rl_run('cube-single', 'iql', optimizer, TUNED_LR['rl'][optimizer], seed, steps=300000, width=width)
        for seed in [1, 2, 3]
        for width in [256, 512, 1024]
        for optimizer in ['adam', 'muon']
    ]
