"""Plot the time of one optimizer update against the matrix width (results/bench_optimizer_step.csv of this study)."""

import os

import matplotlib.pyplot as plt
import pandas as pd
from absl import app, flags

FLAGS = flags.FLAGS
flags.DEFINE_string('input', 'studies/03_step_time/results/bench_optimizer_step.csv', 'Benchmark CSV.')
flags.DEFINE_string('output', 'studies/03_step_time/results/bench_optimizer_step.pdf', 'Output figure.')

LABELS = {
    'adam': 'Adam',
    'muon_taylor_q1': 'Muon, Kim & Oh (q=1)',
    'muon_taylor_q3': 'Muon, Kim & Oh (q=3)',
    'muon_jordan_q5': 'Muon, Jordan (q=5)',
    'muon_svd': 'Muon, SVD',
}


def main(_):
    df = pd.read_csv(FLAGS.input)
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    for name, label in LABELS.items():
        sub = df[df['optimizer'] == name].sort_values('width')
        ax.plot(sub['width'], sub['ms_per_update'], marker='o', label=label)
    ax.set_xscale('log', base=2)
    ax.set_yscale('log')
    ax.set_xticks(sorted(df['width'].unique()))
    ax.set_xticklabels(sorted(df['width'].unique()))
    ax.set_xlabel('matrix width $m$ ($m \\times m$ kernel)')
    ax.set_ylabel('time per update (ms)')
    ax.grid(alpha=0.3, which='both')
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FLAGS.output)
    fig.savefig(os.path.splitext(FLAGS.output)[0] + '.png', dpi=150)
    print(FLAGS.output)


if __name__ == '__main__':
    app.run(main)
