import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from optim import OPTIMIZER_DEFAULTS, group_specs, make_optimizer
from rl.agents import agents
from rl.agents.iql import get_config as iql_config
from rl.agents.rebrac import get_config as rebrac_config

OBS_DIM, ACTION_DIM, BATCH = 7, 3, 32
CONFIGS = {'iql': iql_config, 'rebrac': rebrac_config}


def make_batch(seed=0):
    rng = np.random.default_rng(seed)
    return dict(
        observations=rng.normal(size=(BATCH, OBS_DIM)).astype(np.float32),
        next_observations=rng.normal(size=(BATCH, OBS_DIM)).astype(np.float32),
        actions=rng.uniform(-0.9, 0.9, size=(BATCH, ACTION_DIM)).astype(np.float32),
        next_actions=rng.uniform(-0.9, 0.9, size=(BATCH, ACTION_DIM)).astype(np.float32),
        rewards=rng.normal(size=(BATCH,)).astype(np.float32),
        masks=np.ones((BATCH,), dtype=np.float32),
    )


def make_agent(agent_name, **overrides):
    config = CONFIGS[agent_name]()
    config.actor_hidden_dims = (32, 32)
    config.value_hidden_dims = (32, 32)
    config.update(overrides)
    batch = make_batch()
    return agents[agent_name].create(0, batch['observations'], batch['actions'], config)


def tree_allclose(a, b, **kwargs):
    return all(jax.tree_util.tree_leaves(jax.tree_util.tree_map(lambda x, y: np.allclose(x, y, **kwargs), a, b)))


def tree_equal(a, b):
    return all(jax.tree_util.tree_leaves(jax.tree_util.tree_map(lambda x, y: np.array_equal(x, y), a, b)))


@pytest.mark.parametrize('agent_name', ['iql', 'rebrac'])
def test_adam_matches_upstream_single_optimizer(agent_name):
    """The grouped Adam must reproduce the upstream behaviour (one Adam over the whole parameter tree)."""
    agent = make_agent(agent_name)
    tx = optax.adam(3e-4)
    reference = agent.replace(network=agent.network.replace(tx=tx, opt_state=tx.init(agent.network.params)))

    for step in range(1, 6):
        batch = make_batch(step)
        agent, _ = agent.update(batch)
        reference, _ = reference.update(batch)

    assert tree_allclose(agent.network.params, reference.network.params, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize('agent_name', ['iql', 'rebrac'])
@pytest.mark.parametrize('optimizer', sorted(OPTIMIZER_DEFAULTS))
def test_target_networks_only_change_by_polyak_averaging(agent_name, optimizer):
    """With tau=0 the targets must stay bit-identical, whatever the optimizer (including weight decay)."""
    agent = make_agent(agent_name, optimizer=optimizer, tau=0.0)
    initial = {k: v for k, v in agent.network.params.items() if 'target_' in k}
    assert initial

    for step in range(1, 4):
        agent, info = agent.update(make_batch(step))

    final = {k: v for k, v in agent.network.params.items() if 'target_' in k}
    assert tree_equal(initial, final)
    assert all(np.isfinite(v) for v in info.values())


@pytest.mark.parametrize('agent_name', ['iql', 'rebrac'])
@pytest.mark.parametrize('optimizer', sorted(OPTIMIZER_DEFAULTS))
def test_all_trainable_modules_are_updated(agent_name, optimizer):
    agent = make_agent(agent_name, optimizer=optimizer)
    before = agent.network.params
    agent, info = agent.update(make_batch(1))
    for key, sub in agent.network.params.items():
        if 'target_' not in key:
            assert not tree_equal(before[key], sub), key
            assert info[f'update/{key.removeprefix("modules_")}_norm'] > 0


@pytest.mark.parametrize('optimizer', sorted(OPTIMIZER_DEFAULTS))
def test_optimizer_reduces_regression_loss(optimizer):
    """Each optimizer must make progress on a small least-squares problem with dense kernels."""
    rng = np.random.default_rng(0)
    x = jnp.asarray(rng.normal(size=(256, 8)), dtype=jnp.float32)
    y = jnp.asarray(rng.normal(size=(256, 4)), dtype=jnp.float32)
    params = {'dense': {'kernel': jnp.zeros((8, 4)), 'bias': jnp.zeros((4,))}}

    def loss_fn(p):
        return jnp.mean((x @ p['dense']['kernel'] + p['dense']['bias'] - y) ** 2)

    kernel_tx, other_tx = make_optimizer(optimizer, 1e-2)
    tx = optax.multi_transform(
        {'kernel': kernel_tx, 'other': other_tx}, {'dense': {'kernel': 'kernel', 'bias': 'other'}}
    )
    opt_state = tx.init(params)
    initial_loss = loss_fn(params)
    for _ in range(200):
        updates, opt_state = tx.update(jax.grad(loss_fn)(params), opt_state, params)
        params = optax.apply_updates(params, updates)

    assert loss_fn(params) < 0.99 * initial_loss


def kernel_update(name, grads, lr=1e-2, **overrides):
    """First-step update of optimizer `name` for a single kernel."""
    tx, _ = make_optimizer(name, lr, **overrides)
    params = jnp.zeros_like(grads)
    updates, _ = tx.update(grads, tx.init(params), params)
    return np.asarray(updates)


def test_muon_handles_each_ensemble_member_as_a_matrix():
    grads = jnp.asarray(np.random.default_rng(0).normal(size=(2, 8, 6)), dtype=jnp.float32)
    stacked = kernel_update('muon', grads)
    for member in range(2):
        np.testing.assert_allclose(stacked[member], kernel_update('muon', grads[member]), rtol=1e-4, atol=1e-7)


@pytest.mark.parametrize('shape', [(8, 6), (6, 8), (8, 8)])
def test_muon_svd_update_is_orthogonal(shape):
    grads = jnp.asarray(np.random.default_rng(0).normal(size=shape), dtype=jnp.float32)
    update = kernel_update('muon_svd', grads, lr=1.0)
    scale = np.sqrt(max(1.0, shape[1] / shape[0]))
    singular_values = np.linalg.svd(update, compute_uv=False)
    np.testing.assert_allclose(singular_values, scale, rtol=2e-3)


def test_newton_schulz_converges_to_the_polar_factor():
    """With enough steps the Taylor iteration must agree with the SVD on a well-conditioned matrix."""
    rng = np.random.default_rng(0)
    u, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    v, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    grads = jnp.asarray(u[:, :6] @ np.diag(np.linspace(0.5, 1.0, 6)) @ v.T, dtype=jnp.float32)
    exact = kernel_update('muon_svd', grads)
    np.testing.assert_allclose(kernel_update('muon_taylor', grads, ns_steps=10), exact, atol=1e-5)
    assert np.abs(kernel_update('muon_taylor', grads, ns_steps=1) - exact).max() > 1e-4


def test_adamw_decays_kernels_only():
    kernel_tx, other_tx = make_optimizer('adamw', 1e-1, weight_decay=0.5)
    ones = jnp.ones((4, 4))
    kernel_updates, _ = kernel_tx.update(jnp.zeros_like(ones), kernel_tx.init(ones), ones)
    other_updates, _ = other_tx.update(jnp.zeros_like(ones), other_tx.init(ones), ones)
    assert np.all(np.asarray(kernel_updates) < 0)
    assert np.all(np.asarray(other_updates) == 0)


def test_actor_can_use_a_different_optimizer_and_learning_rate():
    config = iql_config()
    config.update(optimizer='adamw', actor_optimizer='sgd', actor_lr=1e-2)
    specs = group_specs(config)
    assert specs['critic']['name'] == 'adamw' and specs['critic']['lr'] == 3e-4
    assert specs['critic']['weight_decay'] == OPTIMIZER_DEFAULTS['adamw']['weight_decay']
    assert specs['actor'] == dict(name='sgd', lr=1e-2, **OPTIMIZER_DEFAULTS['sgd'])


def test_unknown_optimizer_is_rejected():
    with pytest.raises(ValueError, match='Unknown optimizer'):
        make_optimizer('not-an-optimizer', 1e-3)


def test_muon_flattens_convolution_kernels():
    grads = jnp.asarray(np.random.default_rng(0).normal(size=(3, 3, 4, 8)), dtype=jnp.float32)
    update = kernel_update('muon_svd', grads, lr=1.0)
    assert update.shape == grads.shape
    singular_values = np.linalg.svd(update.reshape(36, 8), compute_uv=False)
    np.testing.assert_allclose(singular_values, 1.0, rtol=2e-3)


def test_param_optimizer_updates_a_cnn():
    from cifar.model import CNN
    from optim import make_param_optimizer

    model = CNN(width=8)
    images = jnp.asarray(np.random.default_rng(0).normal(size=(4, 32, 32, 3)), dtype=jnp.float32)
    params = model.init(jax.random.PRNGKey(0), images)['params']
    tx = make_param_optimizer('muon', 1e-2, params)
    grads = jax.grad(lambda p: model.apply({'params': p}, images).sum())(params)
    updates, _ = tx.update(grads, tx.init(params), params)
    assert all(np.all(np.isfinite(u)) and np.any(u != 0) for u in jax.tree_util.tree_leaves(updates))
