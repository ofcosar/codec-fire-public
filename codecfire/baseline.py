"""Baseline classifier on the window features: RBF SVM, nested grouped cross-validation.

Outer loop: the fixed folds of codecfire.dataset (one per group, same for every encoder and level).
Inner loop: StratifiedGroupKFold on the training groups only, to choose C and gamma. Scaling is part of the pipeline,
so it is fitted on the training part of each split, never on test data.

Predictions are kept per window (window_id is the same for every encoder and level), so later experiments
can run McNemar tests on paired predictions and compute clip-level scores.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

DEFAULT_GRID = {'svc__C': [0.1, 1, 10, 100], 'svc__gamma': ['scale', 0.01, 0.001]}


def svm_pipeline():
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    return Pipeline([('scale', StandardScaler()), ('svc', SVC(kernel='rbf', class_weight='balanced'))])


def nested_cv(windows: pd.DataFrame, feature_cols: Sequence[str], task: str, make_model=svm_pipeline,
              grid: Optional[dict] = None, inner_k: int = 3, scoring: str = 'balanced_accuracy') -> pd.DataFrame:
    """Window-level predictions of one task for one feature table (one encoder, one level)."""
    from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

    fc = f'fold_{task}'
    w = windows.dropna(subset=[fc, task]).reset_index(drop=True)
    X = w[list(feature_cols)].to_numpy(dtype=np.float64)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    y = w[task].astype(int).to_numpy()
    groups = w['group'].to_numpy()
    folds = w[fc].astype(int).to_numpy()
    out = []
    for f in sorted(set(folds)):
        tr, te = folds != f, folds == f
        n_inner = min(inner_k, *(len(set(groups[tr][y[tr] == v])) for v in (0, 1)))
        if len(set(y[tr])) < 2:
            continue                    # nothing to learn from; these windows get no prediction
        model = make_model()
        if grid is not False and n_inner >= 2:
            search = GridSearchCV(model, grid or DEFAULT_GRID, cv=StratifiedGroupKFold(n_splits=n_inner), scoring=scoring,
                                  n_jobs=-1)
            search.fit(X[tr], y[tr], groups=groups[tr])
            model, params = search.best_estimator_, search.best_params_
        else:
            model.fit(X[tr], y[tr])
            params = {}
        score = model.decision_function(X[te])
        out.append(pd.DataFrame({'window_id': w.loc[te, 'window_id'].to_numpy(),
                                 'dataset': w.loc[te, 'dataset'].to_numpy(), 'rel_path': w.loc[te, 'rel_path'].to_numpy(),
                                 'group': groups[te], 'fold': f, 'y': y[te], 'score': score,
                                 'pred': (score > 0).astype(int), 'params': str(params)}))
    return pd.concat(out, ignore_index=True)


def metrics(pred: pd.DataFrame) -> Dict[str, float]:
    """Window-level and clip-level (mean score over the clip's windows) metrics."""
    from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

    def m(y, s, p, prefix):
        r = {f'{prefix}_n': len(y), f'{prefix}_bal_acc': balanced_accuracy_score(y, p),
             f'{prefix}_f1': f1_score(y, p, zero_division=0)}
        r[f'{prefix}_auc'] = roc_auc_score(y, s) if len(set(y)) == 2 else np.nan
        return r

    r = m(pred['y'], pred['score'], pred['pred'], 'win')
    clip = pred.groupby(['dataset', 'rel_path']).agg(y=('y', 'first'), score=('score', 'mean')).reset_index()
    r.update(m(clip['y'], clip['score'], (clip['score'] > 0).astype(int), 'clip'))
    return r


def run_all(tables: Dict[tuple, pd.DataFrame], feature_cols: Sequence[str], tasks=('fire', 'smoke', 'densesmoke'),
            log=print, **kw) -> tuple:
    """tables: {(encoder, level): labelled windows}. Returns (metrics table, all predictions)."""
    rows: List[dict] = []
    preds = []
    for (enc, lvl), w in sorted(tables.items()):
        for task in tasks:
            if f'fold_{task}' not in w or w[f'fold_{task}'].notna().sum() == 0:
                continue
            p = nested_cv(w, feature_cols, task, **kw)
            p.insert(0, 'task', task)
            p.insert(0, 'level', lvl)
            p.insert(0, 'encoder', enc)
            preds.append(p)
            r = {'encoder': enc, 'level': lvl, 'task': task, **metrics(p)}
            rows.append(r)
            log(f'{enc:11s} {lvl} {task:5s} window bal.acc {r["win_bal_acc"]:.3f}  clip bal.acc {r["clip_bal_acc"]:.3f}'
                f'  (windows {r["win_n"]}, clips {r["clip_n"]})')
    return pd.DataFrame(rows), (pd.concat(preds, ignore_index=True) if preds else pd.DataFrame())
