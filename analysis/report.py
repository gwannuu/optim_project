"""Write studies/<study>/results/index.html: the question, the commands, result tables and figures.

Serve the studies directory to read the reports in a browser:
    python -m http.server 8000 --directory studies
"""

import base64
import glob
import html
import os

import pandas as pd
from absl import app, flags

FLAGS = flags.FLAGS
flags.DEFINE_string('study', None, 'Study directory name (default: all studies).')

STYLE = """
body { font-family: sans-serif; margin: 1rem; line-height: 1.4; max-width: 60rem; }
pre { background: #f4f4f4; padding: .6rem; overflow-x: auto; font-size: .8rem; }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; font-size: .85rem; }
th, td { border: 1px solid #ccc; padding: .2rem .5rem; text-align: right; white-space: nowrap; }
th { background: #f4f4f4; }
img { max-width: 100%; }
"""


def page(title, body):
    head = '<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
    return f'<!doctype html><html><head>{head}<title>{title}</title><style>{STYLE}</style></head><body>{body}</body></html>'


def docstring(path):
    """Module docstring of a script, read without importing it."""
    text = open(path).read()
    if not text.startswith('"""'):
        return ''
    return text[3 : text.index('"""', 3)].strip()


def summarize(df):
    """Reduce a result CSV to the table worth reading. Returns (caption, table)."""
    if 'quantity' in df:
        table = df.pivot_table(index=['width', 'optimizer'], columns='quantity', values='ms', aggfunc='median')
        return 'median ms per step', table.round(3)
    setting = [c for c in ['optimizer', 'ns_steps', 'lr'] if c in df]
    if 'width' in df and df['width'].nunique() > 1:
        setting = ['width'] + setting
    for metric in ['success', 'accuracy']:
        if metric in df and df[metric].notna().any():
            df = df.assign(ns_steps=df['ns_steps'].fillna(0).astype(int))
            return f'{metric} by step (mean over seeds)', df.pivot_table(
                index=setting, columns='step', values=metric
            ).round(3)
    if 'sec_per_step' in df and df['sec_per_step'].notna().any():
        df = df.assign(ns_steps=df['ns_steps'].fillna(0).astype(int), ms=df['sec_per_step'] * 1e3)
        # The first log interval of a run includes compilation.
        df = df[df['step'] > df.groupby('run')['step'].transform('min')]
        table = df.pivot_table(index=['optimizer', 'ns_steps'], columns='width', values='ms', aggfunc='median')
        return 'median ms per step by width (from time/epoch_time)', table.round(2)
    return 'first rows', df.head(30)


def findings():
    """Status and finding of every study, from the table in studies/README.md."""
    rows = [line.strip().strip('|').split('|') for line in open('studies/README.md') if line.startswith('| `')]
    return {name.strip().strip('`'): (status.strip(), finding.strip()) for name, _, status, finding in rows}


def study_report(study):
    root = os.path.join('studies', study)
    results = os.path.join(root, 'results')
    if not os.path.isdir(results):
        return None
    parts = [f'<p><a href="../../index.html">all studies</a></p><h1>{study}</h1>']

    for script in ['sweep.py', 'measure.py']:
        path = os.path.join(root, script)
        if os.path.exists(path):
            parts.append(f'<h2>Question ({script})</h2><pre>{html.escape(docstring(path))}</pre>')
    status, finding = findings().get(study, ('', ''))
    if finding:
        parts.append(f'<h2>Finding ({html.escape(status)})</h2><p>{html.escape(finding)}</p>')
    run_sh = os.path.join(root, 'run.sh')
    if os.path.exists(run_sh):
        parts.append(f'<h2>Commands (run.sh)</h2><pre>{html.escape(open(run_sh).read())}</pre>')

    parts.append('<h2>Results</h2>')
    for path in sorted(glob.glob(os.path.join(results, '**', '*.png'), recursive=True)):
        data = base64.b64encode(open(path, 'rb').read()).decode()
        parts.append(f'<h3>{os.path.relpath(path, results)}</h3><img src="data:image/png;base64,{data}">')
    for path in sorted(glob.glob(os.path.join(results, '**', '*.csv'), recursive=True)):
        caption, table = summarize(pd.read_csv(path))
        parts.append(f'<h3>{os.path.relpath(path, results)}</h3><p>{caption}</p>')
        parts.append(f'<div class="scroll">{table.to_html(na_rep="")}</div>')
    for path in sorted(glob.glob(os.path.join(results, '**', '*_env.json'), recursive=True)):
        parts.append(f'<h3>{os.path.relpath(path, results)}</h3><pre>{html.escape(open(path).read())}</pre>')

    output = os.path.join(results, 'index.html')
    with open(output, 'w') as f:
        f.write(page(study, '\n'.join(parts)))
    return output


def main(_):
    studies = [FLAGS.study] if FLAGS.study else sorted(d for d in os.listdir('studies') if d[:2].isdigit())
    for study in studies:
        output = study_report(study)
        if output:
            print(output)

    # Index of all studies, from the table in studies/README.md.
    rows = [line.strip().strip('|').split('|') for line in open('studies/README.md') if line.startswith('| `')]
    body = [
        '<h1>Studies</h1><div class="scroll"><table><tr><th>study</th><th>question</th><th>status</th><th>finding</th></tr>'
    ]
    for name, question, status, finding in rows:
        name = name.strip().strip('`')
        link = f'<a href="{name}/results/index.html">{name}</a>'
        if not os.path.exists(os.path.join('studies', name, 'results', 'index.html')):
            link = name
        cells = ''.join(
            f'<td style="text-align:left;white-space:normal">{html.escape(c.strip())}</td>'
            for c in (question, status, finding)
        )
        body.append(f'<tr><td style="text-align:left">{link}</td>{cells}</tr>')
    body.append('</table></div>')
    with open('studies/index.html', 'w') as f:
        f.write(page('Studies', '\n'.join(body)))
    print('studies/index.html')


if __name__ == '__main__':
    app.run(main)
