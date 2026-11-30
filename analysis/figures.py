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
    wide = ev[(ev.optimizer == opt) & (ev.width == 1024)].groupby('step')['success'].agg(['mean', 'std'])
    band(
        axes[1],
        wide.index * loop[STEP04[opt], 'loop', 1024] / 60000,
        wide,
        color=COLOR[opt],
        label=NAME[opt],
        marker='o',
        markersize=4,
    )
axes[0].set_xticks(range(3), ['256', '512', '1024'])
axes[0].set_xlabel('hidden width')
axes[0].set_xlim(-0.3, 2.3)
axes[0].set_ylim(0.7, 1.03)
axes[0].set_ylabel('success rate (250k-300k steps)')
axes[0].legend(loc='lower left')
axes[0].set_title('per step: all widths', fontsize=12.5)
axes[1].axvline(300000 * loop['adam', 'loop', 1024] / 60000, color='#8A949E', lw=1, ls=':')
axes[1].set_ylim(0, 1.03)
axes[1].set_xlabel('wall-clock time on the server (min)')
axes[1].set_ylabel('success rate')
axes[1].set_title('per unit of time: width 1024', fontsize=12.5)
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
ev_var = ev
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

# The second task with the learning rate of cube-single (study 11) and with a smaller one (study 12)
ev12 = pd.concat([ev, pd.read_csv('studies/12_second_task_lr/results/server1/eval.csv')])
fig, ax = plt.subplots(figsize=(5.6, 3.7))
for opt in ('muon', 'adam'):
    for lr, style, text in ((3e-5, '-', r'$3\times10^{-5}$'), (1e-4, '--', r'$10^{-4}$')):
        runs = ev12[(ev12.optimizer == opt) & (ev12.lr == lr)]
        curve = runs.groupby('step')['success'].agg(['mean', 'std'])
        ax.plot(
            curve.index / 1e6,
            curve['mean'],
            style,
            color=COLOR[opt],
            label=f'{NAME[opt]}, {text}',
            marker='o',
            markersize=4,
            lw=2.2 if style == '-' else 1.6,
        )
        if style == '-':
            ax.fill_between(
                curve.index / 1e6,
                curve['mean'] - curve['std'],
                curve['mean'] + curve['std'],
                color=COLOR[opt],
                alpha=0.16,
                lw=0,
            )
ax.set_ylim(0, 1.03)
ax.set_xlabel('gradient steps (millions)')
ax.set_ylabel('success rate')
ax.legend(loc='upper left', fontsize=9.5, ncol=2)
save(fig, 'task2_success')

# What q Newton-Schulz iterations do to one singular value, for the two sets of coefficients (no data)

JORDAN_C, KIM_OH_C = (3.4445, -4.7750, 2.0315), (15 / 8, -5 / 4, 3 / 8)
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
SETS = (
    (JORDAN_C, '#D97706', "Jordan's coefficients", 'muon'),
    (KIM_OH_C, '#0F766E', "Kim & Oh's coefficients", 'muon_taylor'),
)
for (c1, c3, c5), color, name, key in SETS:
    measured = [rho[f'{key}{q}'] for q in range(1, 6)]
    axes[0].plot(range(1, 6), measured, '-o', color=color, label=name, markersize=6)
    axes[0].annotate(
        f'{measured[-1]:.2g}',
        (5, measured[-1]),
        textcoords='offset points',
        xytext=(-2, 9),
        ha='right',
        fontsize=11,
        color=color,
    )
    values = [0.001]
    for _ in range(5):
        x = values[-1]
        values.append(c1 * x + c3 * x**3 + c5 * x**5)
    axes[1].plot(range(6), values, '-o', color=color, label=name, markersize=6)
    axes[1].annotate(
        f'{values[-1]:.2g}',
        (5, values[-1]),
        textcoords='offset points',
        xytext=(-2, 9),
        ha='right',
        fontsize=11,
        color=color,
    )
for ax in axes:
    ax.axhline(1, color='#141C26', lw=1, ls=':')
    ax.set_yscale('log')
    ax.set_xlabel('Newton-Schulz iterations $q$')
axes[0].text(1, 0.62, 'exact SVD: 1', fontsize=10, color='#141C26')
axes[0].set_ylim(0.004, 2)
axes[0].set_xticks(range(1, 6))
axes[0].set_ylabel(r'relative stable rank $\rho$ of the update')
axes[0].set_title('measured in IQL (width 256)', fontsize=12.5)
axes[0].legend(loc='lower right', fontsize=10)
axes[1].text(0, 0.62, 'orthogonal: 1', fontsize=10, color='#141C26')
axes[1].set_ylim(0.0005, 2)
axes[1].set_ylabel('singular value')
axes[1].set_title('formula: a singular value starting at 0.001', fontsize=12.5)
save(fig, 'ns_map')

# The success rate against the relative stable rank alone (right panel of the variants figure)
fig, ax = plt.subplots(figsize=(5.6, 3.7))
for name, keys, color, marker in groups:
    ax.errorbar(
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
            ax.annotate(
                f'$q={k[-1]}$',
                (rho[k], final.loc[k, 'mean']),
                textcoords='offset points',
                xytext=OFFSET.get(k, (8, 4)),
                fontsize=10,
                color=color,
            )
ax.set_xscale('log')
ax.set_ylim(0, 1.03)
ax.set_xlabel(r'relative stable rank $\rho$ of the update')
ax.set_ylabel('success rate (75k-100k steps)')
ax.legend(loc='upper left', fontsize=10)
save(fig, 'variants_rho')

# The orthogonalization variants against wall-clock time: steps times the full step measured alone on the
# desktop at width 256 (study 04, --settings=iterations)
it = pd.read_csv('studies/04_step_time_breakdown/results/iterations/desktop.csv')
step_ms = it[it.quantity == 'loop'].groupby('optimizer')['ms'].median()
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.7))
curves = [(f'muon{q}', f'muon_jordan_q{q}', JORDAN[q - 1], f'$q={q}$') for q in range(1, 6)]
curves.append(('muon_svd0', 'muon_svd', '#141C26', 'exact (SVD)'))
for key, label, color, name in curves:
    curve = ev_var[(ev_var.variant == key) & (ev_var.step > 1)].groupby('step')['success'].mean()
    minutes = curve.index * step_ms[label] / 60000
    axes[0].plot(minutes, curve.values, color=color, label=name, marker='o', markersize=4)
    if key in ('muon5', 'muon_svd0'):
        text = f'{minutes[-1]:.0f} min' if minutes[-1] >= 10 else f'{minutes[-1]:.1f} min'
        axes[0].annotate(
            text, (minutes[-1], curve.values[-1]), textcoords='offset points', xytext=(8, -4), fontsize=11, color=color
        )
axes[0].set_xscale('log')
axes[0].set_xlim(0.4, 900)
axes[0].set_ylim(0, 1.03)
axes[0].set_xlabel('wall-clock time on the desktop (min, log scale)')
axes[0].set_ylabel('success rate')
axes[0].set_title("Jordan's coefficients, 100k steps", fontsize=12.5)
axes[0].legend(loc='lower right', fontsize=9.5, handlelength=1.4, labelspacing=0.25)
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
save(fig, 'variants_time')

# Slide pair for claim 3. First figure: Jordan's coefficients and the SVD, per step and per unit of time.
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.7), sharey=True)
for key, label, color, name in curves:
    curve = ev_var[ev_var.variant == key].groupby('step')['success'].mean()
    axes[0].plot(curve.index / 1000, curve.values, color=color, label=name, marker='o', markersize=4)
    timed = curve[curve.index > 1]
    minutes = timed.index * step_ms[label] / 60000
    axes[1].plot(minutes, timed.values, color=color, label=name, marker='o', markersize=4)
    if key in ('muon5', 'muon_svd0'):
        text = f'{minutes[-1]:.0f} min' if minutes[-1] >= 10 else f'{minutes[-1]:.1f} min'
        axes[1].annotate(
            text, (minutes[-1], timed.values[-1]), textcoords='offset points', xytext=(8, -4), fontsize=11, color=color
        )
axes[0].set_ylim(0, 1.03)
axes[0].set_xlabel('gradient steps (thousands)')
axes[0].set_ylabel('success rate')
axes[0].set_title('per step', fontsize=12.5)
axes[0].legend(loc='upper left', fontsize=9.5, handlelength=1.4, labelspacing=0.25)
axes[1].set_xscale('log')
axes[1].set_xlim(0.4, 900)
axes[1].set_xlabel('wall-clock time on the desktop (min, log scale)')
axes[1].set_title('per unit of time', fontsize=12.5)
save(fig, 'variants_curves')

# Second figure: the success rate against the relative stable rank, and the relative stable rank against q.
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.7))
for name, keys, color, marker in groups:
    axes[0].errorbar(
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
            axes[0].annotate(
                f'$q={k[-1]}$',
                (rho[k], final.loc[k, 'mean']),
                textcoords='offset points',
                xytext=OFFSET.get(k, (8, 4)),
                fontsize=10,
                color=color,
            )
axes[0].set_xscale('log')
axes[0].set_ylim(0, 1.03)
axes[0].set_xlabel(r'relative stable rank $\rho$ of the update')
axes[0].set_ylabel('success rate (75k-100k steps)')
axes[0].legend(loc='upper left', fontsize=10)
for (c1, c3, c5), color, name, key in SETS:
    measured = [rho[f'{key}{q}'] for q in range(1, 6)]
    axes[1].plot(range(1, 6), measured, '-o', color=color, label=name, markersize=6)
    axes[1].annotate(
        f'{measured[-1]:.2g}',
        (5, measured[-1]),
        textcoords='offset points',
        xytext=(-2, 9),
        ha='right',
        fontsize=11,
        color=color,
    )
axes[1].axhline(1, color='#141C26', lw=1, ls=':')
axes[1].text(1, 0.62, 'exact SVD: 1', fontsize=10, color='#141C26')
axes[1].set_yscale('log')
axes[1].set_ylim(0.004, 2)
axes[1].set_xticks(range(1, 6))
axes[1].set_xlabel('Newton-Schulz iterations $q$')
axes[1].set_ylabel(r'relative stable rank $\rho$ of the update')
save(fig, 'variants_why')
