import jax
import jax.numpy as jnp


def _hidden_kernels(tree):
    """Collect the square (hidden-to-hidden) kernels of a module."""
    kernels = []
    if isinstance(tree, dict):
        for key, value in tree.items():
            if key == 'kernel' and value.shape[-1] == value.shape[-2]:
                kernels.append(value.reshape(-1, *value.shape[-2:]))
            else:
                kernels.extend(_hidden_kernels(value))
    return kernels


def _spectrum_stats(matrices):
    """Singular value statistics averaged over a stack of matrices."""
    s = jnp.linalg.svd(matrices, compute_uv=False)
    s_max = s[:, :1] + 1e-12
    return dict(
        # Stable rank divided by the dimension: 1 for an orthogonal matrix, 1/r for a rank-one matrix.
        srank=((s**2).sum(axis=1) / (s_max[:, 0] ** 2 * s.shape[1])).mean(),
        # Fraction of singular values above 1e-3 of the largest one.
        rank=(s > 1e-3 * s_max).mean(),
        # Smallest over largest singular value.
        sigma_ratio=(s[:, -1] / s_max[:, 0]).mean(),
    )


@jax.jit
def critic_spectra(agent, batch):
    """Spectral statistics of the critic's hidden-layer gradients and of the updates the optimizer makes."""
    network = agent.network
    grads = jax.grad(lambda params: agent.total_loss(batch, params)[0])(network.params)
    updates, _ = network.tx.update(grads, network.opt_state, network.params)

    info = {}
    for name, tree in (('grad', grads), ('update', updates)):
        kernels = jnp.concatenate(_hidden_kernels(tree['modules_critic']), axis=0)
        for key, value in _spectrum_stats(kernels).items():
            info[f'spectrum/critic_{name}_{key}'] = value
        # The same stable rank for each hidden layer separately (averaged over the critics of the ensemble).
        for index, kernel in enumerate(_hidden_kernels(tree['modules_critic'])):
            info[f'spectrum/critic_{name}_srank_layer{index + 1}'] = _spectrum_stats(kernel)['srank']
    return info
