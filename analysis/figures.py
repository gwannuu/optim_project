"""Draw the figures of the report from the study results. Run from the repository root:

    uv run python -m analysis.figures            # writes figures/*.png and figures/*.pdf
    uv run python -m analysis.figures out_dir/

Every figure reads the aggregated CSV files in studies/*/results/<machine>/ (see the run.sh of each study).
"""

import os
import sys

import matplotlib.pyplot as plt
import pandas as pd

OUT = sys.argv[1] if len(sys.argv) > 1 else 'figures/'
os.makedirs(OUT, exist_ok=True)
COLOR = {'muon': '#D97706', 'adam': '#2F6DB0', 'adamw': '#7FB0DC', 'sgd': '#8A949E'}
NAME = {'muon': 'Muon', 'adam': 'Adam', 'adamw': 'AdamW', 'sgd': 'SGD-M'}
ORDER = ['muon', 'adam', 'adamw', 'sgd']
plt.rcParams.update(
    {
        'font.size': 13,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.grid': True,
        'grid.alpha': 0.25,
        'legend.frameon': False,
        'font.family': 'DejaVu Sans',
        'lines.linewidth': 2.2,
        'mathtext.fontset': 'cm',
    }
)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT + name + '.png', dpi=200)
    fig.savefig(OUT + name + '.pdf')
    plt.close(fig)
    print(OUT + name + '.png')


def band(ax, x, curve, **kwargs):
    ax.plot(x, curve['mean'], **kwargs)
    ax.fill_between(
        x, curve['mean'] - curve['std'], curve['mean'] + curve['std'], color=kwargs['color'], alpha=0.16, lw=0
    )


def loop_ms(machine):
    df = pd.read_csv(f'studies/04_step_time_breakdown/results/{machine}.csv')
    return df.groupby(['optimizer', 'quantity', 'width'])['ms'].median()


STEP04 = {'adam': 'adam', 'adamw': 'adam', 'sgd': 'sgd', 'muon': 'muon_jordan_q5'}

# CIFAR-10 (study 07)
ev = pd.read_csv('studies/07_main_cifar/results/desktop/eval.csv')
fig, ax = plt.subplots(figsize=(5.6, 3.7))
for opt in ORDER:
    curve = ev[ev.optimizer == opt].groupby('step')['accuracy'].agg(['mean', 'std'])
    band(ax, curve.index / 97, curve, color=COLOR[opt], label=NAME[opt])
ax.set_ylim(0.5, 0.93)
ax.set_xlabel('epoch')
ax.set_ylabel('test accuracy')
ax.legend(loc='lower right')
save(fig, 'cifar')

# IQL main comparison (study 06), against steps and against time
ev = pd.read_csv('studies/06_main_rl/results/server1/eval.csv')
loop = loop_ms('server1')
for name, per_time in (('rl_steps', False), ('rl_time', True)):
    fig, ax = plt.subplots(figsize=(5.6, 3.7))
    for opt in ORDER:
        curve = ev[ev.optimizer == opt].groupby('step')['success'].agg(['mean', 'std'])
        x = curve.index * loop[STEP04[opt], 'loop', 512] / 60000 if per_time else curve.index / 1e6
        band(ax, x, curve, color=COLOR[opt], label=NAME[opt], marker='o', markersize=4)
    ax.set_ylim(0, 1.03)
    ax.set_xlabel('wall-clock time (min)' if per_time else 'gradient steps (millions)')
    ax.set_ylabel('success rate')
    ax.legend(loc='lower right', ncol=2, fontsize=11)
    save(fig, name)

# Step time against the width on two machines (study 04)
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.7), sharey=True)
titles = {'desktop': 'desktop  (i9-14900, RTX 3060)', 'server1': 'server  (Xeon 6348, RTX 3090)'}
for ax, machine in zip(axes, ['desktop', 'server1']):
    table = loop_ms(machine)
    for opt in ['muon', 'adam']:
        full, gpu = table[STEP04[opt], 'loop'], table[STEP04[opt], 'scan']
        ax.plot(full.index, full.values, '-o', color=COLOR[opt], markersize=4, label=f'{NAME[opt]}, full step')
        ax.plot(gpu.index, gpu.values, '--', color=COLOR[opt], lw=1.6, label=f'{NAME[opt]}, GPU time')
    ax.set_xscale('log', base=2)
    ax.set_yscale('log')
    ax.set_xticks([128, 256, 512, 1024, 2048], ['128', '256', '512', '1024', '2048'])
    ax.set_xlabel('hidden width')
    ax.set_title(titles[machine], fontsize=12.5)
axes[0].set_ylabel('ms per step')
axes[0].legend(fontsize=10.5)
save(fig, 'cost')

# Width (study 08)
ev = pd.read_csv('studies/08_width/results/server1/eval.csv')
last = ev[ev.step >= 250000].groupby(['optimizer', 'width', 'seed'])['success'].mean()
stats = last.groupby(['optimizer', 'width']).agg(['mean', 'std'])
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.7))
for opt in ['muon', 'adam']:
    s = stats.loc[opt]
    axes[0].errorbar(range(3), s['mean'], yerr=s['std'], color=COLOR[opt], marker='o', capsize=4, label=NAME[opt])
    minutes = [300000 * loop[STEP04[opt], 'loop', w] / 60000 for w in (256, 512, 1024)]
    axes[1].plot(range(3), minutes, '-o', color=COLOR[opt], label=NAME[opt])
    for i, m in enumerate(minutes):
        offset = (0, 8) if opt == 'muon' else (0, -17)
        axes[1].annotate(
            f'{m:.0f}', (i, m), textcoords='offset points', xytext=offset, ha='center', fontsize=11, color=COLOR[opt]
        )
for ax in axes:
    ax.set_xticks(range(3), ['256', '512', '1024'])
    ax.set_xlabel('hidden width')
    ax.set_xlim(-0.3, 2.3)
axes[0].set_ylim(0.7, 1.03)
axes[0].set_ylabel('success rate (250k-300k steps)')
axes[0].legend(loc='lower left')
axes[1].set_ylim(-8, 108)
axes[1].set_ylabel('minutes for 300k steps')
save(fig, 'width')

# Orthogonalization variants (studies 05 and 10): which coefficients, how many iterations
frames = []
for study, machine in (('05_muon_variants', 'server1'), ('10_jordan_steps', 'desktop')):
    ev = pd.read_csv(f'studies/{study}/results/{machine}/eval.csv')
    tr = pd.read_csv(f'studies/{study}/results/{machine}/train.csv')
    for df in (ev, tr):
        df['variant'] = df['optimizer'] + df['ns_steps'].fillna(0).astype(int).astype(str)
    if study == '05_muon_variants':  # Jordan's coefficients with q = 5 were run again in study 10 with q = 1 to 4
        ev, tr = ev[ev.variant != 'muon5'], tr[tr.variant != 'muon5']
    frames.append((ev, tr[tr.step > tr.groupby('run').step.transform('min')]))
ev = pd.concat([e for e, _ in frames])
tr = pd.concat([t for _, t in frames])
rho = tr.groupby('variant')['update_srank'].median()
final = ev[ev.step >= 75000].groupby(['variant', 'seed'])['success'].mean().groupby('variant').agg(['mean', 'std'])
JORDAN = ['#F6D9A8', '#F2BE73', '#EBA23F', '#E28A17', '#D97706']
KIM_OH = '#0F766E'
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.7))
for q in range(1, 6):
    curve = ev[ev.variant == f'muon{q}'].groupby('step')['success'].agg(['mean', 'std'])
    axes[0].plot(curve.index / 1000, curve['mean'], color=JORDAN[q - 1], label=f'$q={q}$', marker='o', markersize=4)
curve = ev[ev.variant == 'muon_svd0'].groupby('step')['success'].agg(['mean', 'std'])
axes[0].plot(curve.index / 1000, curve['mean'], color='#141C26', label='exact (SVD)', marker='o', markersize=4)
axes[0].set_ylim(0, 1.03)
axes[0].set_xlabel('gradient steps (thousands)')
axes[0].set_ylabel('success rate')
axes[0].set_title("Jordan's coefficients", fontsize=12.5)
axes[0].legend(loc='upper left', fontsize=9.5, ncol=1, handlelength=1.4, labelspacing=0.25)
OFFSET = {
    'muon1': (-14, 26),
    'muon2': (-8, 28),
    'muon_taylor1': (-12, 34),
    'muon_taylor2': (-10, -28),
    'muon_taylor3': (-8, -40),
    'muon_taylor4': (-8, 30),
    'muon_taylor5': (8, -12),
}
groups = [
    ("Jordan's coefficients", [f'muon{q}' for q in range(1, 6)], JORDAN[-1], 'o'),
    ("Kim & Oh's coefficients", [f'muon_taylor{q}' for q in range(1, 6)], KIM_OH, 's'),
    ('exact (SVD)', ['muon_svd0'], '#141C26', 'D'),
]
for name, keys, color, marker in groups:
    axes[1].errorbar(
        [rho[k] for k in keys],
        [final.loc[k, 'mean'] for k in keys],
        yerr=[final.loc[k, 'std'] for k in keys],
        color=color,
        marker=marker,
        markersize=7,
        linestyle='',
        capsize=3,
        label=name,
    )
    for k in keys:
        if k != 'muon_svd0':
            axes[1].annotate(
                f'$q={k[-1]}$',
                (rho[k], final.loc[k, 'mean']),
                textcoords='offset points',
                xytext=OFFSET.get(k, (8, 4)),
                fontsize=10,
                color=color,
            )
axes[1].set_xscale('log')
axes[1].set_ylim(0, 1.03)
axes[1].set_xlabel(r'relative stable rank $\rho$ of the update')
axes[1].set_ylabel('success rate (75k-100k steps)')
axes[1].legend(loc='upper left', fontsize=10)
save(fig, 'variants')

# Adam with a smaller learning rate (study 09) against the Adam and Muon runs of study 06
ev6 = pd.read_csv('studies/06_main_rl/results/server1/eval.csv')
tr6 = pd.read_csv('studies/06_main_rl/results/server1/train.csv')
ev9 = pd.read_csv('studies/09_adam_lr_long/results/desktop/eval.csv')
tr9 = pd.read_csv('studies/09_adam_lr_long/results/desktop/train.csv')
lines = [
    (r'Muon, $10^{-4}$', COLOR['muon'], ev6[ev6.optimizer == 'muon'], tr6[tr6.optimizer == 'muon']),
    (r'Adam, $10^{-4}$', COLOR['adam'], ev6[ev6.optimizer == 'adam'], tr6[tr6.optimizer == 'adam']),
    (r'Adam, $3\times10^{-5}$', '#7B4FB5', ev9, tr9),
]
fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.6))
for label, color, ev, tr in lines:
    curve = ev.groupby('step')['success'].agg(['mean', 'std'])
    band(axes[0], curve.index / 1e6, curve, color=color, label=label, marker='o', markersize=4)
    for ax, column in ((axes[1], 'val_critic_loss'), (axes[2], 'critic_param_norm')):
        tr = tr.assign(bin=((tr.step - 1) // 50000 + 1) * 50000)
        curve = tr.groupby(['bin', 'seed'])[column].mean().groupby('bin').agg(['mean', 'std'])
        band(ax, curve.index / 1e6, curve, color=color, label=label)
axes[0].set_ylim(0, 1.03)
axes[0].set_ylabel('success rate')
axes[1].set_ylabel('critic loss on held-out data')
axes[2].set_ylabel('norm of the critic weights')
for ax in axes:
    ax.set_xlabel('gradient steps (millions)')
axes[0].legend(loc='lower right', fontsize=11)
save(fig, 'adam_lr')

# Second task (study 11): antmaze-large, Adam against Muon at the learning rate of cube-single
ev = pd.read_csv('studies/11_second_task/results/server1/eval.csv')
tr = pd.read_csv('studies/11_second_task/results/server1/train.csv')
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
for opt in ('muon', 'adam'):
    curve = ev[ev.optimizer == opt].groupby('step')['success'].agg(['mean', 'std'])
    band(axes[0], curve.index / 1e6, curve, color=COLOR[opt], label=NAME[opt], marker='o', markersize=4)
    t = tr[tr.optimizer == opt]
    t = t.assign(bin=((t.step - 1) // 50000 + 1) * 50000)
    curve = t.groupby(['bin', 'seed'])['val_critic_loss'].mean().groupby('bin').agg(['mean', 'std'])
    band(axes[1], curve.index / 1e6, curve, color=COLOR[opt], label=NAME[opt])
axes[0].set_ylim(0, 1.03)
axes[0].set_ylabel('success rate')
axes[1].set_ylabel('critic loss on held-out data')
for ax in axes:
    ax.set_xlabel('gradient steps (millions)')
axes[0].legend(loc='upper right')
save(fig, 'task2')

# The success-rate panel of the second task alone, in the format of the cube-single figure
fig, ax = plt.subplots(figsize=(5.6, 3.7))
for opt in ('muon', 'adam'):
    curve = ev[ev.optimizer == opt].groupby('step')['success'].agg(['mean', 'std'])
    band(ax, curve.index / 1e6, curve, color=COLOR[opt], label=NAME[opt], marker='o', markersize=4)
ax.set_ylim(0, 1.03)
ax.set_xlabel('gradient steps (millions)')
ax.set_ylabel('success rate')
ax.legend(loc='upper right', fontsize=11)
save(fig, 'task2_success')
