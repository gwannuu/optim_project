"""Is the late decline of Adam in study 06 caused by its learning rate?

The learning rates of study 01 were selected at 200k steps with one seed, and study 06 uses them for 1M
steps. In that search Adam at 3e-5 (0.91) was close to the selected 1e-4 (0.94). A smaller step may learn
more slowly and stay stable for longer, in which case the gap to Muon in study 06 is a tuning effect.

Hypotheses
  H1  With lr 3e-5 Adam declines less after 500k steps than with 1e-4: its mean success rate over the last
      two evaluations is above the 0.61 of study 06.
  H2  It still stays below Muon (0.90 over the last two evaluations in study 06).

IQL on cube-single, 1M steps, seeds 1-4, same settings as study 06 except the learning rate. Compared
against the Adam and Muon runs of study 06.
"""

from configs.sweeps import rl_run


def runs():
    return [
        rl_run('cube-single', 'iql', 'adam', 3e-5, seed, steps=1000000, eval_interval=100000) for seed in [1, 2, 3, 4]
    ]
