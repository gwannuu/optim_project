"""Muon with interchangeable orthogonalization (Newton-Schulz or exact SVD)."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax

# Quintic iteration X <- a X + b (X X^T) X + c (X X^T)^2 X.
JORDAN_COEFFS = (3.4445, -4.7750, 2.0315)  # Jordan et al. (2024)
TAYLOR_COEFFS = (15 / 8, -5 / 4, 3 / 8)  # degree-2 polynomial of Kim & Oh (2026)


def newton_schulz(x, coeffs, steps, eps=1e-7):
    """Approximate the polar factor of a matrix with `steps` Newton-Schulz iterations."""
    a, b, c = coeffs
    transpose = x.shape[0] > x.shape[1]
    if transpose:
        x = x.T
    x = x / (jnp.linalg.norm(x) + eps)
    for _ in range(steps):
        gram = x @ x.T
        x = a * x + (b * gram + c * gram @ gram) @ x
    return x.T if transpose else x


def polar_svd(x):
    """Exact polar factor U V^T from a reduced SVD."""
    u, _, vt = jnp.linalg.svd(x, full_matrices=False)
    return u @ vt


def make_orthogonalizer(method, ns_steps=5):
    if method == 'jordan':
        return lambda x: newton_schulz(x, JORDAN_COEFFS, ns_steps)
    if method == 'taylor':
        return lambda x: newton_schulz(x, TAYLOR_COEFFS, ns_steps)
    if method == 'svd':
        return polar_svd
    raise ValueError(f'Unknown orthogonalization method: {method}')


def orthogonalize(x, fn):
    """Apply `fn` to a matrix, or to every matrix of a stacked (ensemble, in, out) kernel."""
    if x.ndim == 2:
        return fn(x)
    if x.ndim == 3:
        return jax.vmap(fn)(x)
    raise ValueError(f'Muon expects 2D or 3D kernels, got shape {x.shape}')


class ScaleByMuonState(NamedTuple):
    momentum: optax.Updates


def scale_by_muon(orth_fn, beta=0.95, nesterov=True):
    """Momentum followed by orthogonalization, for kernel parameters only."""

    def init_fn(params):
        return ScaleByMuonState(momentum=jax.tree_util.tree_map(jnp.zeros_like, params))

    def update_fn(updates, state, params=None):
        del params
        momentum = jax.tree_util.tree_map(lambda m, g: beta * m + (1 - beta) * g, state.momentum, updates)
        if nesterov:
            updates = jax.tree_util.tree_map(lambda m, g: beta * m + (1 - beta) * g, momentum, updates)
        else:
            updates = momentum

        def direction(u):
            fan_in, fan_out = u.shape[-2], u.shape[-1]
            return orthogonalize(u, orth_fn) * jnp.sqrt(jnp.maximum(1.0, fan_out / fan_in))

        return jax.tree_util.tree_map(direction, updates), ScaleByMuonState(momentum=momentum)

    return optax.GradientTransformation(init_fn, update_fn)


def muon(lr, method='jordan', ns_steps=5, beta=0.95, nesterov=True):
    orth_fn = make_orthogonalizer(method, ns_steps)
    return optax.chain(scale_by_muon(orth_fn, beta=beta, nesterov=nesterov), optax.scale(-lr))
