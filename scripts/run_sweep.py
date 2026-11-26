"""Run the experiments listed in studies/<study>/sweep.py, skipping the ones that already finished."""

import importlib.util
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from absl import app, flags

from configs.tasks import TASKS

FLAGS = flags.FLAGS
flags.DEFINE_string('study', None, 'Study directory name, e.g. 01_lr_search_rl.', required=True)
flags.DEFINE_string('save_dir', 'exp/', 'Save directory.')
flags.DEFINE_string('dataset_dir', None, 'OGBench dataset directory.')
flags.DEFINE_list('gpus', ['0'], 'GPU ids to use.')
flags.DEFINE_integer('jobs_per_gpu', 1, 'Number of concurrent runs per GPU.')
flags.DEFINE_integer('index', None, 'Run only this entry of the sweep (used by the Slurm job array).')
flags.DEFINE_bool('dry_run', False, 'Only print the commands.')


def load_runs(study):
    spec = importlib.util.spec_from_file_location('sweep', os.path.join('studies', study, 'sweep.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.runs()


def build_command(run):
    common = [
        f'--run_group={FLAGS.study}',
        f'--exp_name={run["name"]}',
        f'--save_dir={FLAGS.save_dir}',
        f'--seed={run["seed"]}',
    ]
    if run['kind'] == 'cifar':
        cmd = [sys.executable, '-m', 'cifar.train', *common]
        cmd += [f'--optimizer={run["optimizer"]}', f'--lr={run["lr"]}']
        cmd += [f'--epochs={run["epochs"]}', f'--width={run["width"]}']
        return cmd + [f'--{key}={value}' for key, value in run['overrides'].items()]

    task = TASKS[run['task']]
    hidden_dims = '(' + ','.join([str(run['width'])] * 4) + ')'
    cmd = [sys.executable, '-m', 'rl.train', *common]
    cmd += [
        f'--env_name={task["env_name"]}',
        f'--offline_steps={run["steps"]}',
        f'--eval_interval={run["eval_interval"]}',
        f'--log_interval={min(5000, run["steps"] // 3)}',
        '--save_interval=0',
        f'--agent=rl/agents/{run["agent"]}.py',
        f'--agent.optimizer={run["optimizer"]}',
        f'--agent.lr={run["lr"]}',
        f'--agent.actor_hidden_dims={hidden_dims}',
        f'--agent.value_hidden_dims={hidden_dims}',
    ]
    if FLAGS.dataset_dir is not None:
        cmd.append(f'--dataset_dir={FLAGS.dataset_dir}')
    return cmd + [f'--agent.{key}={value}' for key, value in {**task[run['agent']], **run['overrides']}.items()]


def execute(run, gpu):
    run_dir = os.path.join(FLAGS.save_dir, FLAGS.study, run['name'])
    if os.path.exists(os.path.join(run_dir, 'done')):
        return run['name'], 'skipped'
    os.makedirs(run_dir, exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, MUJOCO_GL='egl', XLA_PYTHON_CLIENT_PREALLOCATE='false')
    with open(os.path.join(run_dir, 'log.txt'), 'w') as log:
        code = subprocess.run(build_command(run), env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    return run['name'], 'ok' if code == 0 else f'failed ({code})'


def main(_):
    runs = load_runs(FLAGS.study)
    if FLAGS.dry_run:
        for run in runs:
            print(' '.join(build_command(run)))
        return
    if FLAGS.index is not None:
        # Under Slurm the allocated GPU is already exposed through CUDA_VISIBLE_DEVICES.
        name, status = execute(runs[FLAGS.index], os.environ.get('CUDA_VISIBLE_DEVICES', FLAGS.gpus[0]))
        print(f'{name}: {status}', flush=True)
        sys.exit(status.startswith('failed'))

    slots = [gpu for gpu in FLAGS.gpus for _ in range(FLAGS.jobs_per_gpu)]
    free = list(slots)

    def worker(run):
        gpu = free.pop()
        try:
            return execute(run, gpu)
        finally:
            free.append(gpu)

    with ThreadPoolExecutor(max_workers=len(slots)) as pool:
        for i, (name, status) in enumerate(pool.map(worker, runs), start=1):
            print(f'[{i}/{len(runs)}] {name}: {status}', flush=True)


if __name__ == '__main__':
    app.run(main)
