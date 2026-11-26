"""Which learning rate does each optimizer need for IQL on cube-single?

Every optimizer gets a grid of the same size. The best value of a grid has to lie in its interior before
it is used for the final seeds; otherwise the grid is extended on that side.
"""

from configs.sweeps import LR_GRIDS, MAIN_OPTIMIZERS, rl_run


def runs():
    return [
        rl_run('cube-single', 'iql', optimizer, lr, seed=0, steps=200000)
        for optimizer in MAIN_OPTIMIZERS
        for lr in LR_GRIDS['rl'][optimizer]
    ]
