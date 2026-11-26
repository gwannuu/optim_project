"""Does Muon train IQL better than Adam, per gradient step and per unit of time?

Hypotheses
  H1  Per step Muon reaches a given success rate earlier than Adam, AdamW and SGD, as it does in the
      supervised experiments of the Muon papers.
  H2  Per unit of time the advantage shrinks by the step-time ratio of study 04, which depends on the
      machine.

IQL on cube-single, 1M steps, learning rates from study 01, seeds 1-4 (seed 0 was used for tuning).
The time axis is steps times the `loop` time of study 04, not the time logged by these runs, which share
GPUs.
"""

from configs.sweeps import MAIN_OPTIMIZERS, TUNED_LR, rl_run


def runs():
    return [
        rl_run('cube-single', 'iql', optimizer, TUNED_LR['rl'][optimizer], seed, steps=1000000, eval_interval=100000)
        for seed in [1, 2, 3, 4]
        for optimizer in MAIN_OPTIMIZERS
    ]
