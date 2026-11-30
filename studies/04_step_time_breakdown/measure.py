"""Where does the time of one IQL training step go, and why is a faster GPU not faster?

Study 03 measured 4.3 ms per step for Adam at width 512 on server1 (Xeon Gold 6348, RTX 3090) against
1.9 ms on a desktop (i9-14900, RTX 3060), and hardly any gap between Adam and Muon on the server.

Hypotheses
  H1  Below width 1024 most of a step is spent on the host: sampling the batch, copying it to the GPU
      and dispatching the jitted update from Python.
  H2  The host part follows the single-core speed of the CPU, which makes the server the slower machine.
  H3  `time/epoch_time` of rl/train.py overstates the step time because each log interval also pays for
      the validation loss and the spectrum diagnostics.
  H4  The GPU part alone shows the cost of orthogonalization on every machine.
  H5  The Muon/Adam ratio of a full step therefore grows with CPU speed: a faster CPU shrinks the host
      part that both optimizers share and leaves the GPU part visible.

Timed quantities, in ms, for every optimizer and width:
  sample   train_dataset.sample(batch_size)                        host only
  loop     sample + agent.update, as in the loop of rl/train.py    what training pays per step
  update   agent.update on a new host batch, waiting for the GPU   copy + dispatch + GPU
  device   agent.update on a batch already on the GPU, waiting     dispatch + GPU
  scan     updates chained in one jitted lax.scan                  GPU only
  log      validation loss + spectrum diagnostics, once            paid every log interval

H1 compares scan with loop, H2 and H5 compare machines, H3 adds log / log_interval to loop and checks
it against study 03, H4 compares optimizers on scan.

Added later (--settings=iterations): the same quantities for Jordan's coefficients with q = 1 to 5 and for the
exact SVD, because studies 05 and 10 compare these variants by success rate only.
  H6  The GPU time grows linearly in q, and the exact SVD costs far more than five iterations.

Seen over the width (plot.py), a host-bound step predicts that `loop` stays flat at a floor common to all
optimizers while the width is small and leaves it once the GPU part exceeds the floor, Muon at a smaller
width than Adam, whereas `scan` grows with the width from the start. A slower CPU raises the floor and
moves the point where the curves separate to larger widths.
"""

import csv
import json
import os
import platform
import subprocess
import sys
import time

import jax
from absl import app, flags

from rl.agents import agents
from rl.agents.iql import get_config
from rl.envs.env_utils import make_env_and_datasets
from rl.utils.diagnostics import critic_spectra

FLAGS = flags.FLAGS
flags.DEFINE_string('machine', None, 'Label of the machine; names the output files.', required=True)
flags.DEFINE_string('env_name', 'cube-single-play-singletask-v0', 'Environment (dataset) name.')
flags.DEFINE_string('dataset_dir', None, 'OGBench dataset directory.')
flags.DEFINE_list('widths', ['128', '256', '512', '1024', '2048'], 'Hidden widths.')
flags.DEFINE_integer('steps', 300, 'Steps per timed block.')
flags.DEFINE_integer('repeats', 5, 'Timed blocks per quantity.')
flags.DEFINE_string('output_dir', 'studies/04_step_time_breakdown/results', 'Output directory.')

flags.DEFINE_enum('settings', 'optimizers', ['optimizers', 'iterations'], 'Which list of SETTINGS to time.')

# (label, optimizer name, config overrides)
SETTINGS = {
    'optimizers': [
        ('sgd', 'sgd', {}),
        ('adam', 'adam', {}),
        ('muon_taylor_q3', 'muon_taylor', {'ns_steps': 3}),
        ('muon_jordan_q5', 'muon', {'ns_steps': 5}),
    ],
    # Added for studies 05 and 10: what an iteration costs, and what the exact SVD costs.
    'iterations': [
        ('adam', 'adam', {}),
        *[(f'muon_jordan_q{q}', 'muon', {'ns_steps': q}) for q in range(1, 6)],
        ('muon_svd', 'muon_svd', {}),
    ],
}


def make_agent(optimizer, overrides, width, example_batch):
    config = get_config()
    config.update(optimizer=optimizer, lr=3e-4, alpha=1.0, **overrides)
    config.actor_hidden_dims = (width,) * 4
    config.value_hidden_dims = (width,) * 4
    agent = agents['iql'].create(0, example_batch['observations'], example_batch['actions'], config)
    return agent, config


def timed(fn, steps):
    """Milliseconds per step of `fn`, which runs `steps` steps and returns something to wait for."""
    start = time.perf_counter()
    jax.block_until_ready(fn())
    return (time.perf_counter() - start) / steps * 1e3


def measure(agent, config, train_dataset, val_dataset, steps):
    """Return a dict of functions, each running one timed block of a quantity."""
    batch_size = config['batch_size']
    device_batch = jax.device_put(train_dataset.sample(batch_size))

    @jax.jit
    def scan_updates(agent, batch):
        return jax.lax.scan(lambda a, _: (a.update(batch)[0], None), agent, None, length=steps)[0]

    def sample():
        for _ in range(steps):
            train_dataset.sample(batch_size)

    def loop():
        a = agent
        for _ in range(steps):
            a, info = a.update(train_dataset.sample(batch_size))
        return a, info

    def update():
        a = agent
        for _ in range(steps):
            a, info = a.update(train_dataset.sample(batch_size))
            jax.block_until_ready(info)
        return a

    def device():
        a = agent
        for _ in range(steps):
            a, info = a.update(device_batch)
            jax.block_until_ready(info)
        return a

    def log():
        batch = train_dataset.sample(batch_size)
        _, val_info = agent.total_loss(val_dataset.sample(batch_size), grad_params=None)
        return val_info, critic_spectra(agent, batch)

    return dict(
        sample=(sample, steps),
        loop=(loop, steps),
        update=(update, steps),
        device=(device, steps),
        scan=(lambda: scan_updates(agent, device_batch), steps),
        log=(log, 1),
    )


def environment():
    def run(cmd):
        try:
            return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
        except (subprocess.CalledProcessError, FileNotFoundError):
            return None

    cpu = [line.split(':', 1)[1].strip() for line in open('/proc/cpuinfo') if line.startswith('model name')]
    return dict(
        machine=FLAGS.machine,
        hostname=platform.node(),
        cpu=cpu[0] if cpu else None,
        usable_cpus=len(os.sched_getaffinity(0)),
        gpu=run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader']),
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        slurm_job_id=os.environ.get('SLURM_JOB_ID'),
        slurm_cpus_per_task=os.environ.get('SLURM_CPUS_PER_TASK'),
        jax=jax.__version__,
        git_commit=run(['git', 'rev-parse', 'HEAD']),
        command=' '.join(sys.argv),
        steps=FLAGS.steps,
        repeats=FLAGS.repeats,
    )


def main(_):
    os.makedirs(FLAGS.output_dir, exist_ok=True)
    with open(os.path.join(FLAGS.output_dir, f'{FLAGS.machine}_env.json'), 'w') as f:
        json.dump(environment(), f, indent=2)

    _, _, train_dataset, val_dataset = make_env_and_datasets(FLAGS.env_name, dataset_dir=FLAGS.dataset_dir)
    example_batch = train_dataset.sample(1)

    rows = []
    for width in map(int, FLAGS.widths):
        for label, optimizer, overrides in SETTINGS[FLAGS.settings]:
            agent, config = make_agent(optimizer, overrides, width, example_batch)
            for quantity, (fn, steps) in measure(agent, config, train_dataset, val_dataset, FLAGS.steps).items():
                jax.block_until_ready(fn())  # Compilation and warm-up.
                for repeat in range(FLAGS.repeats):
                    ms = timed(fn, steps)
                    rows.append(dict(optimizer=label, width=width, quantity=quantity, repeat=repeat, ms=ms))
                best = min(row['ms'] for row in rows[-FLAGS.repeats :])
                print(f'{label:16s} w={width:<5d} {quantity:7s} {best:9.3f} ms', flush=True)

    with open(os.path.join(FLAGS.output_dir, f'{FLAGS.machine}.csv'), 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    app.run(main)
