"""Optimizer construction for the offline RL agents.

All networks of an agent live in one parameter tree with top-level keys `modules_<name>`. The tree is split
into a critic group (critic and, for IQL, the value function), an actor group, and frozen target networks.
The two trainable groups get independent optimizers, and within a group kernels and the remaining parameters
(biases, layer norm) are handled separately so that weight decay and Muon only ever see weight matrices.
"""

import jax
import optax

from optim.muon import muon

CRITIC, ACTOR, FROZEN = 'critic', 'actor', 'frozen'

# Everything except the learning rate is fixed to the defaults of the original papers.
OPTIMIZER_DEFAULTS = {
    'sgd': dict(momentum=0.9, nesterov=False),
    'adam': dict(b1=0.9, b2=0.999, eps=1e-8),
    'adamw': dict(b1=0.9, b2=0.999, eps=1e-8, weight_decay=1e-2),
    'amsgrad': dict(b1=0.9, b2=0.999, eps=1e-8),
    'adabelief': dict(b1=0.9, b2=0.999, eps=1e-16),
    'muon': dict(method='jordan', ns_steps=5, beta=0.95, nesterov=True),
    'muon_taylor': dict(method='taylor', ns_steps=3, beta=0.95, nesterov=True),
    'muon_svd': dict(method='svd', beta=0.95, nesterov=True),
}
OVERRIDABLE = ('weight_decay', 'ns_steps')


def resolve_hyperparams(name, **overrides):
    """Return the hyperparameters (excluding the learning rate) used for optimizer `name`."""
    if name not in OPTIMIZER_DEFAULTS:
        raise ValueError(f'Unknown optimizer: {name} (available: {sorted(OPTIMIZER_DEFAULTS)})')
    hparams = dict(OPTIMIZER_DEFAULTS[name])
    for key, value in overrides.items():
        if value is None:
            continue
        if key not in hparams:
            raise ValueError(f'Optimizer {name} has no hyperparameter {key}.')
        hparams[key] = value
    return hparams


def make_optimizer(name, lr, **overrides):
    """Return the (kernel optimizer, optimizer for all other parameters) pair for optimizer `name`."""
    hparams = resolve_hyperparams(name, **overrides)
    if name == 'sgd':
        return optax.sgd(lr, **hparams), optax.sgd(lr, **hparams)
    if name == 'adam':
        return optax.adam(lr, **hparams), optax.adam(lr, **hparams)
    if name == 'adamw':
        adam_hparams = {k: v for k, v in hparams.items() if k != 'weight_decay'}
        return optax.adamw(lr, **hparams), optax.adam(lr, **adam_hparams)
    if name == 'amsgrad':
        return optax.amsgrad(lr, **hparams), optax.amsgrad(lr, **hparams)
    if name == 'adabelief':
        return optax.adabelief(lr, **hparams), optax.adabelief(lr, **hparams)
    if name.startswith('muon'):
        # Non-matrix parameters fall back to Adam, as in the reference implementation.
        return muon(lr, **hparams), optax.adam(lr)
    raise AssertionError(name)


def group_of(module_key):
    """Return the optimizer group of a top-level parameter key (`modules_<name>`)."""
    name = module_key.removeprefix('modules_')
    if name.startswith('target_'):
        return FROZEN
    return ACTOR if name == 'actor' else CRITIC


def group_specs(config):
    """Return the resolved optimizer settings of the critic and actor groups."""
    critic_name = config['optimizer']
    actor_name = config['actor_optimizer'] if config['actor_optimizer'] is not None else critic_name
    actor_lr = config['actor_lr'] if config['actor_lr'] is not None else config['lr']

    def spec(name, lr):
        defaults = OPTIMIZER_DEFAULTS.get(name, {})
        overrides = {key: config[key] for key in OVERRIDABLE if key in defaults}
        return dict(name=name, lr=lr, **resolve_hyperparams(name, **overrides))

    return {CRITIC: spec(critic_name, config['lr']), ACTOR: spec(actor_name, actor_lr)}


def _labels(tree, prefix):
    if isinstance(tree, dict):
        return {k: f'{prefix}kernel' if k == 'kernel' else _labels(v, prefix) for k, v in tree.items()}
    return f'{prefix}other'


def make_param_optimizer(name, lr, params, **overrides):
    """Create optimizer `name` for a plain parameter tree (kernels and other parameters handled separately)."""
    kernel_tx, other_tx = make_optimizer(name, lr, **overrides)
    return optax.multi_transform({'kernel': kernel_tx, 'other': other_tx}, _labels(params, ''))


def make_network_optimizer(config, params):
    """Create the optimizer for an agent's full parameter tree."""
    transforms = {FROZEN: optax.set_to_zero()}
    for group, spec in group_specs(config).items():
        hparams = {k: v for k, v in spec.items() if k in OVERRIDABLE}
        transforms[f'{group}/kernel'], transforms[f'{group}/other'] = make_optimizer(
            spec['name'], spec['lr'], **hparams
        )

    labels = {}
    for key, sub in params.items():
        group = group_of(key)
        labels[key] = _labels(sub, f'{group}/') if group != FROZEN else jax.tree_util.tree_map(lambda _: FROZEN, sub)
    return optax.multi_transform(transforms, labels)
