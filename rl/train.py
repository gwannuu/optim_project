import json
import os
import random
import subprocess
import time

import numpy as np
import tqdm
import wandb
from absl import app, flags
from ml_collections import config_flags

from optim import group_specs
from rl.agents import agents
from rl.envs.env_utils import make_env_and_datasets
from rl.utils.diagnostics import critic_spectra
from rl.utils.evaluation import evaluate
from rl.utils.flax_utils import save_agent
from rl.utils.log_utils import CsvLogger, get_exp_name, get_flag_dict, setup_wandb

FLAGS = flags.FLAGS

flags.DEFINE_string('run_group', 'Debug', 'Run group.')
flags.DEFINE_string('exp_name', None, 'Run name (default: seed and timestamp).')
flags.DEFINE_integer('seed', 0, 'Random seed.')
flags.DEFINE_string('env_name', 'cube-single-play-singletask-v0', 'Environment (dataset) name.')
flags.DEFINE_string('save_dir', 'exp/', 'Save directory.')
flags.DEFINE_string('dataset_dir', None, 'OGBench dataset directory (default: ~/.ogbench/data, downloaded if missing).')
flags.DEFINE_string('wandb_mode', 'disabled', 'Weights & Biases mode (disabled, offline, or online).')

flags.DEFINE_integer('offline_steps', 1000000, 'Number of offline steps.')
flags.DEFINE_integer('log_interval', 5000, 'Logging interval.')
flags.DEFINE_integer('eval_interval', 100000, 'Evaluation interval.')
flags.DEFINE_integer('save_interval', 1000000, 'Saving interval (0 to disable).')
flags.DEFINE_integer('eval_episodes', 50, 'Number of evaluation episodes.')

config_flags.DEFINE_config_file('agent', 'rl/agents/iql.py', lock_config=False)


def get_git_commit():
    """Return the current git commit hash, or None if unavailable."""
    try:
        cwd = os.path.dirname(os.path.abspath(__file__))
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=cwd, text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def main(_):
    # Set up logger.
    exp_name = FLAGS.exp_name if FLAGS.exp_name is not None else get_exp_name(FLAGS.seed)
    setup_wandb(project='optim-offline-rl', group=FLAGS.run_group, name=exp_name, mode=FLAGS.wandb_mode)

    FLAGS.save_dir = os.path.join(FLAGS.save_dir, FLAGS.run_group, exp_name)
    os.makedirs(FLAGS.save_dir, exist_ok=True)
    flag_dict = get_flag_dict()
    flag_dict['git_commit'] = get_git_commit()
    flag_dict['optimizers'] = group_specs(FLAGS.agent)  # Fully resolved optimizer settings of each group.
    with open(os.path.join(FLAGS.save_dir, 'flags.json'), 'w') as f:
        json.dump(flag_dict, f, indent=2)

    # Make environment and datasets.
    config = FLAGS.agent
    _, eval_env, train_dataset, val_dataset = make_env_and_datasets(FLAGS.env_name, dataset_dir=FLAGS.dataset_dir)

    # Initialize agent.
    random.seed(FLAGS.seed)
    np.random.seed(FLAGS.seed)

    if config['agent_name'] == 'rebrac':
        for dataset in [train_dataset, val_dataset]:
            dataset.return_next_actions = True

    example_batch = train_dataset.sample(1)

    agent_class = agents[config['agent_name']]
    agent = agent_class.create(
        FLAGS.seed,
        example_batch['observations'],
        example_batch['actions'],
        config,
    )

    # Train agent.
    train_logger = CsvLogger(os.path.join(FLAGS.save_dir, 'train.csv'))
    eval_logger = CsvLogger(os.path.join(FLAGS.save_dir, 'eval.csv'))
    first_time = time.time()
    last_time = time.time()

    for i in tqdm.tqdm(range(1, FLAGS.offline_steps + 1), smoothing=0.1, dynamic_ncols=True):
        batch = train_dataset.sample(config['batch_size'])

        if config['agent_name'] == 'rebrac':
            agent, update_info = agent.update(batch, full_update=(i % config['actor_freq'] == 0))
        else:
            agent, update_info = agent.update(batch)

        # Log metrics.
        if i % FLAGS.log_interval == 0:
            train_metrics = {f'training/{k}': v for k, v in update_info.items()}
            val_batch = val_dataset.sample(config['batch_size'])
            _, val_info = agent.total_loss(val_batch, grad_params=None)
            train_metrics.update({f'validation/{k}': v for k, v in val_info.items()})
            train_metrics.update(critic_spectra(agent, batch))
            train_metrics['time/epoch_time'] = (time.time() - last_time) / FLAGS.log_interval
            train_metrics['time/total_time'] = time.time() - first_time
            last_time = time.time()
            wandb.log(train_metrics, step=i)
            train_logger.log(train_metrics, step=i)

        # Evaluate agent.
        if FLAGS.eval_interval != 0 and (i == 1 or i % FLAGS.eval_interval == 0):
            eval_info = evaluate(agent=agent, env=eval_env, num_eval_episodes=FLAGS.eval_episodes)
            eval_metrics = {f'evaluation/{k}': v for k, v in eval_info.items()}
            wandb.log(eval_metrics, step=i)
            eval_logger.log(eval_metrics, step=i)

        # Save agent.
        if FLAGS.save_interval != 0 and i % FLAGS.save_interval == 0:
            save_agent(agent, FLAGS.save_dir, i)

    train_logger.close()
    eval_logger.close()
    open(os.path.join(FLAGS.save_dir, 'done'), 'w').close()


if __name__ == '__main__':
    app.run(main)
