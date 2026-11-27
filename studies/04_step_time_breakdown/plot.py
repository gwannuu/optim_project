"""Plot the step time of study 04 against the width: full training step (loop) and GPU part (scan).

A second figure and split.csv divide the step into the GPU part (scan) and the rest (loop - scan), which
is the time the step waits for the host. The two parts are not additive costs: the host prepares the next
batch while the GPU computes, so the rest shrinks once the GPU part exceeds the host floor.
"""

import glob
import os

import matplotlib.pyplot as plt
import pandas as pd
from absl import app, flags

FLAGS = flags.FLAGS
flags.DEFINE_string('results_dir', 'studies/04_step_time_breakdown/results', 'Directory with <machine>.csv files.')


def split(paths):
    """Per machine, optimizer and width: full step, GPU part, the rest, and the GPU share of the step."""
    tables = []
    for path in paths:
        table = pd.read_csv(path).groupby(['optimizer', 'width', 'quantity'])['ms'].median().unstack()
        table = table[['loop', 'scan']].rename(columns={'loop': 'step_ms', 'scan': 'gpu_ms'})
        table['host_ms'] = (table['step_ms'] - table['gpu_ms']).clip(lower=0)
        table['gpu_share'] = (table['gpu_ms'] / table['step_ms']).clip(upper=1)
        table.insert(0, 'machine', os.path.splitext(os.path.basename(path))[0])
        tables.append(table.reset_index())
    return pd.concat(tables)


def plot_split(table, output):
    machines = table['machine'].unique()
    fig, axes = plt.subplots(1, len(machines), figsize=(4.2 * len(machines), 3.4), sharey=True, squeeze=False)
    for ax, machine in zip(axes[0], machines):
        for optimizer, group in table[table['machine'] == machine].groupby('optimizer', sort=False):
            ax.plot(group['width'], group['gpu_share'], marker='o', markersize=3, label=optimizer)
        ax.set_xscale('log', base=2)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel('hidden width')
        ax.set_title(machine)
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel('GPU share of the step')
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    for ext in ('.pdf', '.png'):
        fig.savefig(output + ext, dpi=150)
    print(output + '.pdf')


def main(_):
    paths = sorted(glob.glob(os.path.join(FLAGS.results_dir, '*.csv')))
    paths = [path for path in paths if os.path.basename(path) != 'split.csv']
    fig, axes = plt.subplots(1, len(paths), figsize=(4.2 * len(paths), 3.4), sharey=True, squeeze=False)
    for ax, path in zip(axes[0], paths):
        # Median over the repeats of each (optimizer, width, quantity).
        table = pd.read_csv(path).groupby(['optimizer', 'quantity', 'width'])['ms'].median()
        for color, optimizer in enumerate(table.index.get_level_values('optimizer').unique()):
            for quantity, style in (('loop', '-'), ('scan', '--')):
                series = table[optimizer, quantity]
                label = optimizer if quantity == 'loop' else None
                ax.plot(series.index, series.values, style, marker='o', markersize=3, color=f'C{color}', label=label)
        ax.set_xscale('log', base=2)
        ax.set_yscale('log')
        ax.set_xlabel('hidden width')
        ax.set_title(os.path.splitext(os.path.basename(path))[0])
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel('ms per step (solid: full step, dashed: GPU only)')
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()

    output = os.path.join(FLAGS.results_dir, 'step_time_vs_width')
    for ext in ('.pdf', '.png'):
        fig.savefig(output + ext, dpi=150)
    print(output + '.pdf')

    table = split(paths)
    table.round(3).to_csv(os.path.join(FLAGS.results_dir, 'split.csv'), index=False)
    plot_split(table, os.path.join(FLAGS.results_dir, 'gpu_share_vs_width'))


if __name__ == '__main__':
    app.run(main)
