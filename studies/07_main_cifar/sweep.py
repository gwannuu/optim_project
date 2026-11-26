"""Supervised reference for study 06: the same optimizers on CIFAR-10.

Expectation: Muon reaches a higher test accuracy than Adam, AdamW and SGD at equal epochs and, since its
step costs about the same here, also at equal time. Learning rates from study 02, seeds 1-4.
"""

from configs.sweeps import MAIN_OPTIMIZERS, TUNED_LR, cifar_run


def runs():
    return [
        cifar_run(optimizer, TUNED_LR['cifar'][optimizer], seed)
        for seed in [1, 2, 3, 4]
        for optimizer in MAIN_OPTIMIZERS
    ]
