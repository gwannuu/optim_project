"""Helpers for the run lists in studies/*/sweep.py. A run is a dict created by `rl_run` or `cifar_run`."""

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
