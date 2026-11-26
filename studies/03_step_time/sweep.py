"""How long does one IQL training step take with each optimizer, and how does it grow with the width?

Expectation: Muon costs more per step than Adam and the gap widens with the width, since every
Newton-Schulz iteration multiplies width x width matrices. The step time is read from `time/epoch_time`
of short runs without evaluation, one run per GPU. bench.py times the update of a single matrix in
isolation.
"""

import itertools

from configs.sweeps import MUON_VARIANTS, rl_run


def runs():
    settings = [(name, {}) for name in ['sgd', 'adam', 'adamw', 'amsgrad', 'adabelief']] + MUON_VARIANTS
    result = []
    for (optimizer, overrides), width in itertools.product(settings, [256, 512, 1024]):
        steps = 300 if optimizer == 'muon_svd' else 6000
        result.append(
            rl_run(
                'cube-single', 'iql', optimizer, 3e-4, seed=0, steps=steps, width=width, eval_interval=0, **overrides
            )
        )
    return result
