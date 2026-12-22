"""Leave-one-dataset-out test (notebook 09, docs/leave_one_dataset_out.md).

The grouped folds of notebook 05 keep scenes apart, but clips of one dataset still share cameras, resolution and
source codec between training and test. Here a whole dataset is held out: the models are trained on all other
datasets and tested on it. Within the held-out dataset the dataset's identity says nothing about the class, so 0.5
is the right chance level.
"""

from __future__ import annotations

from typing import Dict, Iterable, Optional, Sequence, Tuple

import pandas as pd

from . import experiments as X
from .report import ENC_LABEL, MODEL_LABEL, _table

DATASET_LABEL = {'firesense': 'FIRESENSE', 'mivia_fire': 'MIVIA Fire', 'mivia_smoke': 'MIVIA Smoke', 'kmu': 'KMU',
                 'flame2_clips': 'FLAME 2'}


def run(tables: Dict[Tuple[str, str], pd.DataFrame], feature_cols: Sequence[str], tasks=('fire', 'smoke'),
        models: Optional[Iterable[str]] = None, inner_k: int = 3, log=print) -> pd.DataFrame:
    """Same models, inner tuning and output columns as experiments.run (within-encoder); `fold` is the held-out dataset.

    Training windows whose group also has clips in the held-out dataset (near-duplicates across datasets) are left out.
    Tasks that fewer than two datasets label (densesmoke) are skipped."""
    zoo = X.model_zoo()
    out = []
    for (enc, lvl), table in sorted(tables.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        for task in tasks:
            w = table.dropna(subset=[task])
            sets = sorted(w['dataset'].unique())
            if len(sets) < 2:
                continue
            for held in sets:
                te = w[w['dataset'] == held]
                tr = w[(w['dataset'] != held) & ~w['group'].isin(te['group'])]
                if tr[task].nunique() < 2:
                    continue
                Xtr, ytr = X._xy(tr, feature_cols, task)
                Xte, yte = X._xy(te, feature_cols, task)
                for name in (models or zoo):
                    model, params = X._fit(*zoo[name], Xtr, ytr, tr['group'].to_numpy(), inner_k)
                    p = model.predict_proba(Xte)[:, 1]
                    if not getattr(model, 'equal_prior', False):
                        p = X.equal_prior(p, ytr.mean())
                    out.append(pd.DataFrame({
                        'level': lvl, 'task': task, 'model': name, 'train_encoder': enc, 'test_encoder': enc, 'fold': held,
                        'window_id': te['window_id'].to_numpy(), 'dataset': held, 'rel_path': te['rel_path'].to_numpy(),
                        'group': te['group'].to_numpy(), 'y': yte, 'p': p, 'pred': (p >= 0.5).astype(int),
                        'n_train_clips': tr['rel_path'].nunique(), 'params': str(params)}))
            log(f'{lvl} {task:5s} {enc}: held out {", ".join(sets)}')
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def compare(lodo: pd.DataFrame, grouped: pd.DataFrame) -> pd.DataFrame:
    """Per dataset: the score when the dataset is held out next to its score in the grouped folds of notebook 06
    (both from experiments.by_dataset)."""
    keys = ['task', 'level', 'model', 'encoder', 'dataset']
    return lodo.merge(grouped[keys + ['bal_acc']].rename(columns={'bal_acc': 'grouped_bal_acc'}), on=keys, how='left')


def table(cmp: pd.DataFrame, task: str, level: str, model: str = 'svm_rbf') -> str:
    """Rows: held-out dataset (clips with/without the class); cells: held out (grouped folds)."""
    d = cmp[(cmp['task'] == task) & (cmp['level'] == level) & (cmp['model'] == model)].copy()
    mean = d.groupby('encoder', as_index=False)[['bal_acc', 'grouped_bal_acc']].mean().assign(row='Mean')
    d['row'] = [f'{DATASET_LABEL.get(r.dataset, r.dataset)} ({r.pos}/{r.neg})' for r in d.itertuples()]
    order = sorted(d['row'].unique()) + ['Mean']
    d = pd.concat([d, mean], ignore_index=True)
    d['cell'] = [f'{a:.2f}' + ('' if pd.isna(b) else f' ({b:.2f})') for a, b in zip(d['bal_acc'], d['grouped_bal_acc'])]
    t = d.pivot(index='row', columns='encoder', values='cell').loc[order].rename(columns=ENC_LABEL)
    t.index.name = 'Held-out dataset'
    return _table(t, f'Leave-one-dataset-out {task} detection, level {level}, {MODEL_LABEL.get(model, model)}: clip-level balanced '
                     'accuracy on the dataset left out of training. In brackets next to the scores: the same clips in the grouped folds. '
                     'Next to the dataset: clips with/without the class.', f'tab:lodo_{task}_{level}')
