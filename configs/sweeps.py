"""Experiment definitions. Each sweep is a list of runs created by `rl_run` or `cifar_run`."""

import itertools

# Every optimizer is tuned over four learning rates, half a decade apart. The update scales of SGD and Muon
# differ from Adam's, so their grids are shifted rather than shared.
LR_GRIDS = {
    'sgd': [1e-3, 3e-3, 1e-2, 3e-2],
    'adam': [1e-4, 3e-4, 1e-3, 3e-3],
    'adamw': [1e-4, 3e-4, 1e-3, 3e-3],
    'amsgrad': [1e-4, 3e-4, 1e-3, 3e-3],
    'adabelief': [1e-4, 3e-4, 1e-3, 3e-3],
    'muon': [3e-4, 1e-3, 3e-3, 1e-2],
    'muon_taylor': [3e-4, 1e-3, 3e-3, 1e-2],
    'muon_svd': [3e-4, 1e-3, 3e-3, 1e-2],
}
MAIN_OPTIMIZERS = ['sgd', 'adam', 'adamw', 'muon']

# (optimizer, overrides) pairs covering every orthogonalization variant.
MUON_VARIANTS = [
    ('muon', {}),
    ('muon_taylor', {'ns_steps': 1}),
    ('muon_taylor', {'ns_steps': 2}),
    ('muon_taylor', {'ns_steps': 3}),
    ('muon_svd', {}),
]


def _suffix(overrides, lr, seed):
    parts = [f'{key}{value}' for key, value in sorted(overrides.items())]
    return '_'.join(parts + [f'lr{lr:g}', f's{seed}'])


def rl_run(task, agent, optimizer, lr, seed, steps, width=512, eval_interval=50000, **overrides):
    name = f'{agent}_{task}_w{width}_{optimizer}_{_suffix(overrides, lr, seed)}'
    return dict(
        kind='rl',
        name=name,
        task=task,
        agent=agent,
        optimizer=optimizer,
        lr=lr,
        seed=seed,
        steps=steps,
        width=width,
        eval_interval=eval_interval,
        overrides=overrides,
    )


def cifar_run(optimizer, lr, seed, epochs=30, width=64, **overrides):
    name = f'cifar_w{width}_{optimizer}_{_suffix(overrides, lr, seed)}'
    return dict(
        kind='cifar', name=name, optimizer=optimizer, lr=lr, seed=seed, epochs=epochs, width=width, overrides=overrides
    )


def rl_lr():
    """Learning-rate search for IQL on cube-single with a shortened training budget."""
    return [
        rl_run('cube-single', 'iql', optimizer, lr, seed=0, steps=200000)
        for optimizer in MAIN_OPTIMIZERS
        for lr in LR_GRIDS[optimizer]
    ]


def cifar_lr():
    """Learning-rate search for the CIFAR-10 reference."""
    return [cifar_run(optimizer, lr, seed=0) for optimizer in MAIN_OPTIMIZERS for lr in LR_GRIDS[optimizer]]


def muon_variants(lr=1e-3):
    """Compare orthogonalization methods. The SVD variant is slow, hence the narrower network and shorter run."""
    return [
        rl_run('cube-single', 'iql', optimizer, lr, seed=0, steps=100000, width=256, eval_interval=25000, **overrides)
        for optimizer, overrides in MUON_VARIANTS
    ]


def timing():
    """Short IQL runs without evaluation. Run them one at a time to measure the time per training step."""
    settings = [(name, {}) for name in ['sgd', 'adam', 'adamw', 'amsgrad', 'adabelief']] + MUON_VARIANTS
    runs = []
    for (optimizer, overrides), width in itertools.product(settings, [256, 512, 1024]):
        steps = 300 if optimizer == 'muon_svd' else 6000
        runs.append(
            rl_run(
                'cube-single', 'iql', optimizer, 3e-4, seed=0, steps=steps, width=width, eval_interval=0, **overrides
            )
        )
    return runs


SWEEPS = {'rl_lr': rl_lr, 'cifar_lr': cifar_lr, 'muon_variants': muon_variants, 'timing': timing}
