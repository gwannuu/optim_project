import os
import re
import time

import gymnasium
import numpy as np
import ogbench

from rl.utils.datasets import Dataset


class EpisodeMonitor(gymnasium.Wrapper):
    """Environment wrapper to monitor episode statistics."""

    def __init__(self, env, filter_regexes=None):
        super().__init__(env)
        self._reset_stats()
        self.total_timesteps = 0
        self.filter_regexes = filter_regexes if filter_regexes is not None else []

    def _reset_stats(self):
        self.reward_sum = 0.0
        self.episode_length = 0
        self.start_time = time.time()

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)

        # Remove keys that are not needed for logging.
        for filter_regex in self.filter_regexes:
            for key in list(info.keys()):
                if re.match(filter_regex, key) is not None:
                    del info[key]

        self.reward_sum += reward
        self.episode_length += 1
        self.total_timesteps += 1
        info['total'] = {'timesteps': self.total_timesteps}

        if terminated or truncated:
            info['episode'] = {}
            info['episode']['final_reward'] = reward
            info['episode']['return'] = self.reward_sum
            info['episode']['length'] = self.episode_length
            info['episode']['duration'] = time.time() - self.start_time

        return observation, reward, terminated, truncated, info

    def reset(self, *args, **kwargs):
        self._reset_stats()
        return self.env.reset(*args, **kwargs)


def make_env_and_datasets(env_name, dataset_dir=None, action_clip_eps=1e-5):
    """Make an OGBench single-task offline RL environment and its datasets.

    Args:
        env_name: Name of the environment (must be a `singletask` variant).
        dataset_dir: Directory containing the datasets. If None, the OGBench default is used.
        action_clip_eps: Epsilon for action clipping.

    Returns:
        A tuple of the environment, evaluation environment, training dataset, and validation dataset.
    """
    if 'singletask' not in env_name:
        raise ValueError(f'Unsupported environment: {env_name}')

    kwargs = {} if dataset_dir is None else {'dataset_dir': os.path.expanduser(dataset_dir)}
    env, train_dataset, val_dataset = ogbench.make_env_and_datasets(env_name, **kwargs)
    eval_env = ogbench.make_env_and_datasets(env_name, env_only=True)
    env = EpisodeMonitor(env, filter_regexes=['.*privileged.*', '.*proprio.*'])
    eval_env = EpisodeMonitor(eval_env, filter_regexes=['.*privileged.*', '.*proprio.*'])

    env.reset()
    eval_env.reset()

    # Clip dataset actions.
    def clip_actions(dataset):
        dataset['actions'] = np.clip(dataset['actions'], -1 + action_clip_eps, 1 - action_clip_eps)
        return Dataset.create(**dataset)

    return env, eval_env, clip_actions(train_dataset), clip_actions(val_dataset)
