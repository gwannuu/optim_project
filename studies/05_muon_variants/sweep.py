"""Does the orthogonalization method change what IQL learns?

Jordan's coefficients (q = 5), the Kim & Oh polynomial (q = 1, 2, 3) and the exact polar factor (SVD)
share momentum and scaling, so only the accuracy of the orthogonalization differs.

Hypotheses
  H1  Success does not improve with a more accurate orthogonalization: q = 1 already matches SVD.
  H2  The update is far from orthogonal for small q (stable rank of the update, logged as
      spectrum/critic_update_srank) and reaches 1 only with SVD.

All variants use the learning rate tuned for Jordan's Muon in study 01. The SVD variant is slow, hence
the narrower network and shorter run. Seeds 1-3.
"""

from configs.sweeps import MUON_VARIANTS, TUNED_LR, rl_run


def runs():
    lr = TUNED_LR['rl']['muon']
    return [
        rl_run('cube-single', 'iql', optimizer, lr, seed, steps=100000, width=256, eval_interval=25000, **overrides)
        for seed in [1, 2, 3]
        for optimizer, overrides in MUON_VARIANTS
    ]
