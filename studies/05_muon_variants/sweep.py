"""Does the orthogonalization method change what IQL learns?

Jordan's coefficients (q = 5), the Kim & Oh polynomial (q = 1, 2, 3) and the exact polar factor (SVD)
share momentum and scaling. The SVD variant is slow, hence the narrower network and shorter run.
LR is a placeholder until study 01 has settled the learning rate of Muon.
"""

from configs.sweeps import MUON_VARIANTS, rl_run

LR = 1e-3


def runs():
    return [
        rl_run('cube-single', 'iql', optimizer, LR, seed=0, steps=100000, width=256, eval_interval=25000, **overrides)
        for optimizer, overrides in MUON_VARIANTS
    ]
