"""Which learning rate does each optimizer need on CIFAR-10?

Supervised reference for study 01: same optimizers, same grids, a CNN instead of the RL agent.
"""

from configs.sweeps import LR_GRIDS, MAIN_OPTIMIZERS, cifar_run


def runs():
    return [cifar_run(optimizer, lr, seed=0) for optimizer in MAIN_OPTIMIZERS for lr in LR_GRIDS['cifar'][optimizer]]
