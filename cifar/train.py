"""Train a small CNN on CIFAR-10 with a configurable optimizer (supervised reference for the RL experiments)."""

import json
import os
import subprocess
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
import tqdm
from absl import app, flags

from cifar.data import load_cifar10
from cifar.model import CNN
from optim import make_param_optimizer, resolve_hyperparams
from rl.utils.log_utils import CsvLogger

FLAGS = flags.FLAGS

flags.DEFINE_string('run_group', 'Debug', 'Run group.')
flags.DEFINE_string('exp_name', None, 'Run name.', required=True)
flags.DEFINE_integer('seed', 0, 'Random seed.')
flags.DEFINE_string('save_dir', 'exp/', 'Save directory.')
flags.DEFINE_string('data_dir', 'data/', 'Directory for the CIFAR-10 files (downloaded if missing).')

flags.DEFINE_string('optimizer', 'adam', 'Optimizer name (see optim.OPTIMIZER_DEFAULTS).')
flags.DEFINE_float('lr', 1e-3, 'Learning rate.')
flags.DEFINE_float('weight_decay', None, 'Weight decay (default: optimizer default).')
flags.DEFINE_integer('ns_steps', None, 'Newton-Schulz steps for Muon (default: optimizer default).')

flags.DEFINE_integer('epochs', 30, 'Number of epochs.')
flags.DEFINE_integer('batch_size', 512, 'Batch size.')
flags.DEFINE_integer('width', 64, 'Number of channels in the first stage.')
flags.DEFINE_integer('log_interval', 100, 'Logging interval in steps.')


def augment(rng, images):
    """Random horizontal flips and random crops from a 4-pixel reflection padding."""
    flip_rng, crop_rng = jax.random.split(rng)
    flip = jax.random.bernoulli(flip_rng, 0.5, (images.shape[0], 1, 1, 1))
    images = jnp.where(flip, images[:, :, ::-1], images)
    padded = jnp.pad(images, ((0, 0), (4, 4), (4, 4), (0, 0)), mode='reflect')
    offsets = jax.random.randint(crop_rng, (images.shape[0], 2), 0, 9)

    def crop(image, offset):
        return jax.lax.dynamic_slice(image, (offset[0], offset[1], 0), (32, 32, 3))

    return jax.vmap(crop)(padded, offsets)


def main(_):
    run_dir = os.path.join(FLAGS.save_dir, FLAGS.run_group, FLAGS.exp_name)
    os.makedirs(run_dir, exist_ok=True)

    overrides = dict(weight_decay=FLAGS.weight_decay, ns_steps=FLAGS.ns_steps)
    overrides = {k: v for k, v in overrides.items() if v is not None}
    flag_dict = {flag.name: flag.value for flag in FLAGS.get_key_flags_for_module(__name__)}
    flag_dict['optimizer_spec'] = dict(
        name=FLAGS.optimizer, lr=FLAGS.lr, **resolve_hyperparams(FLAGS.optimizer, **overrides)
    )
    try:
        flag_dict['git_commit'] = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        flag_dict['git_commit'] = None
    with open(os.path.join(run_dir, 'flags.json'), 'w') as f:
        json.dump(flag_dict, f, indent=2)

    train_images, train_labels, test_images, test_labels = map(jnp.asarray, load_cifar10(FLAGS.data_dir))

    model = CNN(width=FLAGS.width)
    rng = jax.random.PRNGKey(FLAGS.seed)
    rng, init_rng = jax.random.split(rng)
    params = model.init(init_rng, train_images[:1])['params']
    tx = make_param_optimizer(FLAGS.optimizer, FLAGS.lr, params, **overrides)
    opt_state = tx.init(params)

    def loss_fn(params, images, labels):
        logits = model.apply({'params': params}, images)
        return optax.softmax_cross_entropy_with_integer_labels(logits, labels).mean()

    @jax.jit
    def train_step(params, opt_state, rng, idxs):
        images = augment(rng, train_images[idxs])
        loss, grads = jax.value_and_grad(loss_fn)(params, images, train_labels[idxs])
        updates, opt_state = tx.update(grads, opt_state, params)
        return optax.apply_updates(params, updates), opt_state, loss

    @jax.jit
    def evaluate(params):
        def batch_stats(start):
            images = jax.lax.dynamic_slice_in_dim(test_images, start, 1000)
            labels = jax.lax.dynamic_slice_in_dim(test_labels, start, 1000)
            logits = model.apply({'params': params}, images)
            loss = optax.softmax_cross_entropy_with_integer_labels(logits, labels).mean()
            return loss, (logits.argmax(axis=-1) == labels).mean()

        losses, accuracies = jax.lax.map(batch_stats, jnp.arange(0, test_images.shape[0], 1000))
        return losses.mean(), accuracies.mean()

    train_logger = CsvLogger(os.path.join(run_dir, 'train.csv'))
    eval_logger = CsvLogger(os.path.join(run_dir, 'eval.csv'))
    steps_per_epoch = train_images.shape[0] // FLAGS.batch_size
    np_rng = np.random.default_rng(FLAGS.seed)
    step = 0
    last_time = time.time()

    for epoch in tqdm.trange(FLAGS.epochs):
        permutation = np_rng.permutation(train_images.shape[0])
        for i in range(steps_per_epoch):
            idxs = jnp.asarray(permutation[i * FLAGS.batch_size : (i + 1) * FLAGS.batch_size])
            rng, step_rng = jax.random.split(rng)
            params, opt_state, loss = train_step(params, opt_state, step_rng, idxs)
            step += 1
            if step % FLAGS.log_interval == 0:
                loss = float(loss)  # Also waits for the pending updates, so that the timing below is accurate.
                metrics = {'training/loss': loss, 'time/epoch_time': (time.time() - last_time) / FLAGS.log_interval}
                train_logger.log(metrics, step=step)
                last_time = time.time()

        test_loss, test_accuracy = evaluate(params)
        eval_logger.log({'evaluation/loss': float(test_loss), 'evaluation/accuracy': float(test_accuracy)}, step=step)
        last_time = time.time()

    train_logger.close()
    eval_logger.close()
    open(os.path.join(run_dir, 'done'), 'w').close()


if __name__ == '__main__':
    app.run(main)
