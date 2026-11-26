"""Collect the logs of a study into studies/<study>/results/{eval,train}.csv."""

import csv
import glob
import json
import os

from absl import app, flags

FLAGS = flags.FLAGS
flags.DEFINE_string('study', None, 'Study directory name.', required=True)
flags.DEFINE_string('save_dir', 'exp/', 'Save directory.')
flags.DEFINE_string('output_dir', None, 'Output directory (default: studies/<study>/results).')

TRAIN_COLUMNS = {
    'time/epoch_time': 'sec_per_step',
    'training/loss': 'loss',
    'training/critic/critic_loss': 'critic_loss',
    'validation/critic/critic_loss': 'val_critic_loss',
    'training/critic/q_mean': 'q_mean',
    'training/grad/critic_norm': 'critic_grad_norm',
    'training/update/critic_norm': 'critic_update_norm',
    'training/update/actor_norm': 'actor_update_norm',
    'training/param/critic_norm': 'critic_param_norm',
    'spectrum/critic_grad_srank': 'grad_srank',
    'spectrum/critic_grad_rank': 'grad_rank',
    'spectrum/critic_update_srank': 'update_srank',
    'spectrum/critic_update_rank': 'update_rank',
    'spectrum/critic_update_sigma_ratio': 'update_sigma_ratio',
}
EVAL_COLUMNS = {
    'evaluation/success': 'success',
    'evaluation/episode.return': 'return',
    'evaluation/accuracy': 'accuracy',
    'evaluation/loss': 'test_loss',
}


def run_info(run_dir):
    with open(os.path.join(run_dir, 'flags.json')) as f:
        flag_dict = json.load(f)
    if 'agent' in flag_dict:  # RL run.
        spec = flag_dict['optimizers']['critic']
        setting = dict(
            env=flag_dict['env_name'],
            agent=flag_dict['agent']['agent_name'],
            width=flag_dict['agent']['value_hidden_dims'][0],
        )
    else:  # CIFAR-10 run.
        spec = flag_dict['optimizer_spec']
        setting = dict(env='cifar10', agent='cnn', width=flag_dict['width'])
    return dict(
        run=os.path.basename(run_dir),
        **setting,
        optimizer=spec['name'],
        ns_steps=spec.get('ns_steps', ''),
        lr=spec['lr'],
        seed=flag_dict['seed'],
        finished=int(os.path.exists(os.path.join(run_dir, 'done'))),
        git_commit=flag_dict['git_commit'],
    )


def read_rows(path, columns, info):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [
            {**info, 'step': int(row['step']), **{new: row.get(old, '') for old, new in columns.items()}}
            for row in csv.DictReader(f)
        ]


def write_csv(path, rows):
    if not rows:
        return
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'{path}: {len(rows)} rows')


def main(_):
    eval_rows, train_rows = [], []
    for flags_path in sorted(glob.glob(os.path.join(FLAGS.save_dir, FLAGS.study, '*', 'flags.json'))):
        run_dir = os.path.dirname(flags_path)
        info = run_info(run_dir)
        eval_rows += read_rows(os.path.join(run_dir, 'eval.csv'), EVAL_COLUMNS, info)
        train_rows += read_rows(os.path.join(run_dir, 'train.csv'), TRAIN_COLUMNS, info)

    output_dir = FLAGS.output_dir or os.path.join('studies', FLAGS.study, 'results')
    os.makedirs(output_dir, exist_ok=True)
    write_csv(os.path.join(output_dir, 'eval.csv'), eval_rows)
    write_csv(os.path.join(output_dir, 'train.csv'), train_rows)


if __name__ == '__main__':
    app.run(main)
