"""Pick the learning rate of each optimizer from a learning-rate search.

The score of a learning rate is its metric averaged over the last two evaluations (and over seeds), which
is less sensitive to a single lucky evaluation than the final value alone. A choice at the edge of the
grid is marked.
"""

import os

import pandas as pd
from absl import app, flags

FLAGS = flags.FLAGS
flags.DEFINE_string('study', None, 'Study directory name.', required=True)
flags.DEFINE_string('machine', None, 'Machine whose results are read.', required=True)
flags.DEFINE_string('metric', 'success', 'Evaluation column (success or accuracy).')


def select(evals, metric):
    """Return {optimizer: (lr, score, at_edge)}."""
    steps = sorted(evals['step'].unique())[-2:]
    scores = evals[evals['step'].isin(steps)].groupby(['optimizer', 'lr'])[metric].mean()
    result = {}
    for optimizer, group in scores.groupby(level='optimizer'):
        group = group.droplevel('optimizer').sort_index()
        lr = group.idxmax()
        result[optimizer] = (lr, group[lr], lr in (group.index[0], group.index[-1]))
    return result


def main(_):
    evals = pd.read_csv(os.path.join('studies', FLAGS.study, 'results', FLAGS.machine, 'eval.csv'))
    for optimizer, (lr, score, at_edge) in select(evals, FLAGS.metric).items():
        print(f"'{optimizer}': {lr:g},  # {FLAGS.metric} {score:.3f}{' (edge of the grid)' if at_edge else ''}")


if __name__ == '__main__':
    app.run(main)
