"""Is the relative stable rank of the critic update the same in every hidden layer?

Studies 05 and 10 report one number per variant, the mean over the hidden layers of the critic. If the layers
differ, that mean hides which layer the Newton-Schulz iterations fail to orthogonalize.

Hypotheses
  H1  The relative stable rank of the update grows with q in every hidden layer.
  H2  The layers differ: for the same q, the layer closest to the input is the least orthogonal, because its
      gradient is the closest to rank one.

All hidden layers are reported, in their order in the network; none is selected after the fact. Short runs
are enough because the quantity is logged from the first steps: IQL on cube-single, width 256, 30k steps,
seed 1, Jordan's and Kim and Oh's coefficients with q = 1 to 5.
"""

from configs.sweeps import TUNED_LR, rl_run


def runs():
    lr = TUNED_LR['rl']['muon']
    return [
        rl_run('cube-single', 'iql', optimizer, lr, 1, steps=30000, width=256, eval_interval=30000, ns_steps=q)
        for optimizer in ['muon', 'muon_taylor']
        for q in [1, 2, 3, 4, 5]
    ]
