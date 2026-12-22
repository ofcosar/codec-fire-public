"""LaTeX tables for the report, written from notebook 06's result CSVs.

Each function returns a complete `table` environment (booktabs). Notebook 06 writes them to
results/<profile>/tex/*.tex; the report includes them with \\input{tables/<name>}.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import pandas as pd

ENC_LABEL = {'libx265': 'x265 (HEVC)', 'libvpx-vp9': 'libvpx (VP9)', 'libaom-av1': 'libaom (AV1)',
             'libsvtav1': 'SVT-AV1 (AV1)', 'libvvenc': 'VVenC (VVC)'}
MODEL_LABEL = {'gauss_bayes': 'Gaussian Bayes', 'svm_linear': 'Linear SVM', 'svm_rbf': 'RBF SVM', 'mlp': 'MLP',
               'fusion_vote': 'Fusion (vote)', 'fusion_mean': 'Fusion (mean posterior)',
               'svm_rbf+encnorm': 'RBF SVM + enc. norm.', 'markov': 'Markov model', 'tcnn': 'Temporal CNN',
               'tcnn+encnorm': 'Temporal CNN + enc. norm.', 'fusion_all_vote': 'Fusion of all six (vote)',
               'fusion_all_mean': 'Fusion of all six (mean posterior)', 'cnn_pixel': 'Pixel CNN (decoded pictures)',
               'resnet50_pixel': 'Pretrained ResNet-50 (decoded pictures)'}


def _esc(s: str) -> str:
    return str(s).replace('_', r'\_').replace('%', r'\%').replace('&', r'\&')


def _table(df: pd.DataFrame, caption: str, label: str, fmt: str = '{:.2f}', bold_max_cols: bool = False) -> str:
    cols = list(df.columns)
    lines = [r'\begin{table}[t]', r'\centering', r'\small', r'\begin{tabular}{l' + 'c' * len(cols) + '}', r'\toprule',
             ' & '.join([_esc(df.index.name or '')] + [_esc(c) for c in cols]) + r' \\', r'\midrule']
    best = df.max(axis=0) if bold_max_cols else None
    for idx, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if pd.isna(v):
                cells.append('--')
                continue
            s = fmt.format(v) if isinstance(v, (int, float)) else _esc(v)
            if bold_max_cols and isinstance(v, (int, float)) and v == best[c]:
                s = r'\textbf{' + s + '}'
            cells.append(s)
        lines.append(' & '.join([_esc(idx)] + cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\caption{' + caption + '}', r'\label{' + label + '}', r'\end{table}']
    return '\n'.join(lines) + '\n'


def within_table(m: pd.DataFrame, task: str, level: str, metric: str = 'clip_bal_acc') -> str:
    d = m[(m['task'] == task) & (m['level'] == level) & (m['train_encoder'] == m['test_encoder'])]
    t = d.pivot(index='model', columns='test_encoder', values=metric)
    t = t.rename(index=MODEL_LABEL, columns=ENC_LABEL)
    t.index.name = 'Classifier'
    return _table(t, f'Within-encoder {task} detection, level {level}: clip-level balanced accuracy '
                     '(grouped cross-validation, same folds for every encoder).',
                  f'tab:within_{task}_{level}', bold_max_cols=True)


def cross_table(m: pd.DataFrame, task: str, level: str, model: str = 'svm_rbf', metric: str = 'clip_bal_acc') -> str:
    d = m[(m['task'] == task) & (m['level'] == level) & (m['model'] == model)]
    t = d.pivot(index='train_encoder', columns='test_encoder', values=metric).rename(index=ENC_LABEL, columns=ENC_LABEL)
    t.index.name = r'Train $\downarrow$ / test $\rightarrow$'
    return _table(t, f'Cross-encoder {task} detection, level {level}, {MODEL_LABEL.get(model, model)}: '
                     'clip-level balanced accuracy. Diagonal = within-encoder.',
                  f'tab:cross_{task}_{level}_{_esc(model).replace(chr(92), "")}')


def separability_table(sep: pd.DataFrame, task: str) -> str:
    d = sep[sep['task'] == task].copy()
    d['encoder'] = d['encoder'].map(lambda e: ENC_LABEL.get(e, e))
    t = d.pivot(index='encoder', columns='level', values='bhattacharyya_mv')
    t.index.name = 'Encoder'
    return _table(t, f'Multivariate Bhattacharyya distance between {task} and non-{task} windows per encoder and level '
                     '(standardised features, covariance ridge 0.1).', f'tab:sep_{task}')


def cost_table(cost: pd.DataFrame) -> str:
    c = cost.reset_index()
    c = c.groupby('encoder')['mean'].mean().rename(index=ENC_LABEL).to_frame('CPU ms / picture')
    c.index.name = 'Encoder'
    return _table(c, 'Mean parse cost per picture (CPU time of dump tool, grid and window statistics). The dump tools also decode the pictures fully, so this is an upper bound on parsing alone.',
                  'tab:cost', fmt='{:.0f}')


def write_all(res_dir, tasks, levels, within: str = 'within_metrics.csv') -> Dict[str, str]:
    """within: metrics file for the within-encoder tables ('all_metrics.csv' after notebook 07)."""
    res = Path(res_dir)
    out = res / 'tex'
    out.mkdir(parents=True, exist_ok=True)
    written = {}
    mw = pd.read_csv(res / within)
    cross = [pd.read_csv(res / n) for n in ('cross_metrics.csv', 'seq_cross_metrics.csv') if (res / n).exists()]
    mc = pd.concat(cross, ignore_index=True) if cross else None
    sep = pd.read_csv(res / 'separability.csv') if (res / 'separability.csv').exists() else None
    for task in tasks:
        for lvl in levels:
            written[f'within_{task}_{lvl}'] = within_table(mw, task, lvl)
            if mc is not None:
                for model in sorted(mc['model'].unique()):
                    written[f'cross_{task}_{lvl}_{model.replace("+", "_")}'] = cross_table(mc, task, lvl, model)
        if sep is not None:
            written[f'sep_{task}'] = separability_table(sep, task)
    if (res / 'parse_cost.csv').exists():
        cost = pd.read_csv(res / 'parse_cost.csv', index_col=[0, 1, 2])
        written['cost'] = cost_table(cost)
    for name, tex in written.items():
        (out / f'{name}.tex').write_text(tex)
    return written
