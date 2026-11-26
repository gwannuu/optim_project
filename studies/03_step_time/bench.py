"""Time one optimizer update on a single square weight matrix as a function of its width."""

import csv
import os
import time

import jax
import jax.numpy as jnp
from absl import app, flags

from optim import make_optimizer

FLAGS = flags.FLAGS
flags.DEFINE_list('widths', ['256', '512', '1024', '2048'], 'Matrix widths.')
flags.DEFINE_integer('repeats', 200, 'Timed updates per setting.')
flags.DEFINE_string('output', 'studies/03_step_time/results/bench_optimizer_step.csv', 'Output CSV.')

# (label, optimizer name, overrides)
SETTINGS = [
    ('sgd', 'sgd', {}),
    ('adam', 'adam', {}),
    ('muon_taylor_q1', 'muon_taylor', {'ns_steps': 1}),
    ('muon_taylor_q2', 'muon_taylor', {'ns_steps': 2}),
    ('muon_taylor_q3', 'muon_taylor', {'ns_steps': 3}),
    ('muon_jordan_q5', 'muon', {'ns_steps': 5}),
    ('muon_svd', 'muon_svd', {}),
]


def time_update(name, overrides, width, repeats):
    tx, _ = make_optimizer(name, 1e-3, **overrides)
    params = jnp.zeros((width, width))
    grads = jax.random.normal(jax.random.PRNGKey(0), (width, width))
    state = tx.init(params)

    @jax.jit
    def step(state):
        updates, state = tx.update(grads, state, params)
        return updates, state

    updates, state = step(state)  # Compile.
    updates.block_until_ready()
    start = time.perf_counter()
    for _ in range(repeats):
        updates, state = step(state)
    updates.block_until_ready()
    return (time.perf_counter() - start) / repeats * 1e3


def main(_):
    device = jax.devices()[0].device_kind
    os.makedirs(os.path.dirname(FLAGS.output), exist_ok=True)
    with open(FLAGS.output, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['optimizer', 'width', 'ms_per_update', 'device'])
        for width in map(int, FLAGS.widths):
            for label, name, overrides in SETTINGS:
                repeats = max(FLAGS.repeats // 10, 5) if name == 'muon_svd' else FLAGS.repeats
                ms = time_update(name, overrides, width, repeats)
                writer.writerow([label, width, f'{ms:.4f}', device])
                print(f'{label:16s} width={width:5d} {ms:9.3f} ms')


if __name__ == '__main__':
    app.run(main)
