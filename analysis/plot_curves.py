"""Plot learning curves of a study against gradient steps and against wall-clock time.

For every optimizer the learning rate with the best final score (mean over seeds) is selected. Wall-clock
time is steps times the time per step. With --breakdown it is the `loop` time of study 04 (one run alone on
the machine), with --timing the logged time of the step-time study, and otherwise the run's own log.
"""

import os

import matplotlib.pyplot as plt
import pandas as pd
from absl import app, flags

FLAGS = flags.FLAGS
flags.DEFINE_string('study', None, 'Study directory name.', required=True)
flags.DEFINE_string('metric', 'success', 'Evaluation column to plot (success or accuracy).')
flags.DEFINE_string('timing', None, 'Aggregated train CSV of the step-time study (optional).')
flags.DEFINE_string('breakdown', None, 'CSV written by studies/04_step_time_breakdown/measure.py (optional).')
flags.DEFINE_string('results_dir', None, 'Directory with eval.csv and train.csv (default: studies/<study>/results).')

SETTING = ['optimizer', 'ns_steps', 'width']


def read(path):
    df = pd.read_csv(path)
    df['ns_steps'] = df['ns_steps'].fillna(0).astype(int)  # 0: not a Newton-Schulz optimizer.
    return df


def label(optimizer, ns_steps):
    return f'{optimizer} (q={ns_steps})' if ns_steps else optimizer


def seconds_per_step(train, timing):
    """Median time per step of each setting, skipping the first log interval (it includes compilation)."""
    source = timing if timing is not None else train
    source = source[source['step'] > source.groupby('run')['step'].transform('min')]
    return source.groupby(SETTING)['sec_per_step'].median()


# Labels of study 04. AdamW was not measured there; its step differs from Adam's by one multiply-add per
# parameter, so Adam's time is used for it.
BREAKDOWN_LABEL = {('sgd', 0): 'sgd', ('adam', 0): 'adam', ('adamw', 0): 'adam', ('muon', 5): 'muon_jordan_q5'}


def breakdown_seconds_per_step(path, settings):
    """Median `loop` time of study 04 for every (optimizer, ns_steps, width) in settings."""
    df = pd.read_csv(path)
    loop = df[df['quantity'] == 'loop'].groupby(['optimizer', 'width'])['ms'].median() / 1000
    return pd.Series({s: loop[(BREAKDOWN_LABEL[s[:2]], s[2])] for s in settings})


def main(_):
    results_dir = FLAGS.results_dir or os.path.join('studies', FLAGS.study, 'results')
    evals = read(os.path.join(results_dir, 'eval.csv'))
    train = read(os.path.join(results_dir, 'train.csv'))
    timing = read(FLAGS.timing) if FLAGS.timing else None
    if FLAGS.breakdown:
        settings = evals[SETTING].drop_duplicates().itertuples(index=False, name=None)
        step_time = breakdown_seconds_per_step(FLAGS.breakdown, settings)
    else:
        step_time = seconds_per_step(train, timing)

    final = evals[evals['step'] == evals.groupby('run')['step'].transform('max')]
    final = final.groupby(SETTING + ['lr'])[FLAGS.metric].mean().reset_index()

    # A study that varies the width at one learning rate gets the width in the legend and on the third axis.
    by_width = final['width'].nunique() > 1 and final['lr'].nunique() == 1

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    for (optimizer, ns_steps, width), group in final.groupby(SETTING):
        name = label(optimizer, ns_steps)
        if final['width'].nunique() > 1:
            name = f'{name}, width {width}'
        best_lr = group.loc[group[FLAGS.metric].idxmax(), 'lr']
        setting = (evals['optimizer'] == optimizer) & (evals['ns_steps'] == ns_steps) & (evals['width'] == width)
        runs = evals[setting & (evals['lr'] == best_lr)]
        curve = runs.groupby('step')[FLAGS.metric].agg(['mean', 'std']).fillna(0.0)
        seconds = curve.index * step_time.get((optimizer, ns_steps, width), float('nan'))

        for ax, x in ((axes[0], curve.index), (axes[1], seconds / 60)):
            ax.plot(x, curve['mean'], marker='o', markersize=3, label=f'{name}, lr={best_lr:g}')
            ax.fill_between(x, curve['mean'] - curve['std'], curve['mean'] + curve['std'], alpha=0.2)
        if not by_width:
            axes[2].plot(group['lr'], group[FLAGS.metric], marker='o', label=name)

    if by_width:
        for (optimizer, ns_steps), group in final.groupby(['optimizer', 'ns_steps']):
            axes[2].plot(group['width'], group[FLAGS.metric], marker='o', color='gray', linestyle=':')
            for _, row in group.iterrows():
                axes[2].annotate(
                    optimizer, (row['width'], row[FLAGS.metric]), textcoords='offset points', xytext=(4, 4), fontsize=7
                )
        axes[2].set_xscale('log', base=2)
        axes[2].set_xticks(sorted(final['width'].unique()), [str(w) for w in sorted(final['width'].unique())])
    else:
        axes[2].set_xscale('log')
    axes[0].set_xlabel('gradient steps')
    axes[1].set_xlabel('wall-clock time (min)')
    axes[2].set_xlabel('hidden width' if by_width else 'learning rate')
    for ax in axes:
        ax.set_ylabel(FLAGS.metric)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    fig.tight_layout()

    output = os.path.join(results_dir, 'curves')
    for ext in ('.pdf', '.png'):
        fig.savefig(output + ext, dpi=150)
    print(output + '.pdf')


if __name__ == '__main__':
    app.run(main)
