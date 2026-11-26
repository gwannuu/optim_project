"""Plot the step time of study 04 against the width: full training step (loop) and GPU part (scan)."""

import glob
import os

import matplotlib.pyplot as plt
import pandas as pd
from absl import app, flags

FLAGS = flags.FLAGS
flags.DEFINE_string('results_dir', 'studies/04_step_time_breakdown/results', 'Directory with <machine>.csv files.')


def main(_):
    paths = sorted(glob.glob(os.path.join(FLAGS.results_dir, '*.csv')))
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


if __name__ == '__main__':
    app.run(main)
