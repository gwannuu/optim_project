from collections import defaultdict

import jax
import numpy as np
from tqdm import trange


def supply_rng(f, rng=jax.random.PRNGKey(0)):
    """Helper function to split the random number generator key before each call to the function."""

    def wrapped(*args, **kwargs):
        nonlocal rng
        rng, key = jax.random.split(rng)
        return f(*args, seed=key, **kwargs)

    return wrapped


def flatten(d, parent_key='', sep='.'):
    """Flatten a dictionary."""
    items = []
    for k, v in d.items():
        new_key = parent_key + sep + k if parent_key else k
        if hasattr(v, 'items'):
            items.extend(flatten(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)


def add_to(dict_of_lists, single_dict):
    """Append values to the corresponding lists in the dictionary."""
    for k, v in single_dict.items():
        dict_of_lists[k].append(v)


def evaluate(agent, env, num_eval_episodes=50, eval_temperature=0):
    """Evaluate the agent in the environment.

    Args:
        agent: Agent.
        env: Environment.
        num_eval_episodes: Number of episodes to evaluate the agent.
        eval_temperature: Action sampling temperature.

    Returns:
        A dictionary of statistics averaged over the episodes.
    """
    actor_fn = supply_rng(agent.sample_actions, rng=jax.random.PRNGKey(np.random.randint(0, 2**32)))
    stats = defaultdict(list)

    for _ in trange(num_eval_episodes):
        observation, info = env.reset()
        done = False
        while not done:
            action = actor_fn(observations=observation, temperature=eval_temperature)
            action = np.clip(np.array(action), -1, 1)

            observation, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        add_to(stats, flatten(info))

    return {k: np.mean(v) for k, v in stats.items()}
