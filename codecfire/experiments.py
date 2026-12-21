"""Classifiers, fusion and the study's experiments on the window features of notebook 05.

Everything runs on the saved folds (codecfire.dataset): one fold per group, the same for every encoder, level
and classifier, so all predictions are paired by window_id. Each model is tuned by a grouped, stratified inner
cross-validation on the training groups only, and its scaling is fitted inside the pipeline (nested CV).

Experiments (docs/experiments.md):
  within_encoder   train and test on the same encoder and level
  cross_encoder    train on encoder A, test on encoder B (same level, same folds): the test windows show the same
                   pictures as the held-out training windows would, only coded differently
  fuse             majority vote and posterior averaging over the classifiers of one encoder
  separability     Fisher ratio and Bhattacharyya distance per feature and for the whole feature vector
  mcnemar_table    paired tests between encoders (same classifier) or between classifiers (same encoder)
"""

from __future__ import annotations

from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


# ---------------------------------------------------------------- models

def _pipe(step):
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    return Pipeline([('scale', StandardScaler()), ('clf', step)])


def _platt(svc):
    from sklearn.calibration import CalibratedClassifierCV
    return CalibratedClassifierCV(svc, method='sigmoid', cv=3, ensemble=False)


def model_zoo() -> Dict[str, Tuple[Callable, dict]]:
    """name -> (factory, hyper-parameter grid). Every model gives predict_proba, which fusion needs."""
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neural_network import MLPClassifier
    from sklearn.svm import SVC

    return {
        'gauss_bayes': (lambda: _pipe(GaussianNB()), {'clf__var_smoothing': [1e-9, 1e-6, 1e-3]}),
        # SVM posteriors: Platt scaling fitted by internal 3-fold CV on the training part only
        'svm_linear': (lambda: _pipe(_platt(SVC(kernel='linear', class_weight='balanced'))),
                       {'clf__estimator__C': [0.01, 0.1, 1, 10]}),
        'svm_rbf': (lambda: _pipe(_platt(SVC(kernel='rbf', class_weight='balanced'))),
                    {'clf__estimator__C': [0.1, 1, 10, 100], 'clf__estimator__gamma': ['scale', 0.01, 0.001]}),
        'mlp': (lambda: _pipe(MLPClassifier(hidden_layer_sizes=(64, 32), early_stopping=True, max_iter=500,
                                            random_state=0)),
                {'clf__alpha': [1e-4, 1e-2, 1.0]}),
    }


def _xy(w: pd.DataFrame, feature_cols, task):
    X = np.nan_to_num(w[list(feature_cols)].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    return X, w[task].astype(int).to_numpy()


def _znorm(X, ref):
    mu, sd = ref.mean(0), ref.std(0)
    return (X - mu) / np.where(sd > 0, sd, 1.0)


def _fit(factory, grid, X, y, groups, inner_k=3, scoring='balanced_accuracy'):
    from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
    n_inner = min(inner_k, *(len(set(groups[y == v])) for v in (0, 1)))
    model = factory()
    if grid and n_inner >= 2:
        s = GridSearchCV(model, grid, cv=StratifiedGroupKFold(n_splits=n_inner), scoring=scoring, n_jobs=-1)
        s.fit(X, y, groups=groups)
        return s.best_estimator_, s.best_params_
    model.fit(X, y)
    return model, {}


# ---------------------------------------------------------------- train / test runs

def run(tables: Dict[Tuple[str, str], pd.DataFrame], feature_cols: Sequence[str], tasks=('fire', 'smoke'),
        models: Optional[Iterable[str]] = None, cross: bool = False, encoder_norm: bool = False, inner_k: int = 3,
        log=print) -> pd.DataFrame:
    """Predictions for every (train encoder, test encoder, level, task, model, outer fold).

    tables: {(encoder, level): labelled windows (codecfire.dataset.label_windows)}.
    cross=False: test encoder = train encoder (within-encoder). cross=True: every train encoder is also tested
    on every other encoder of the same level; the model is fitted once per (train encoder, fold).
    encoder_norm=True: before training and testing, each encoder's features are z-scored with the mean and
    standard deviation of that encoder's own windows in the training folds (labels are not used). This removes
    differences of scale between encoders (bits, block sizes) without looking at the test fold; it is the
    'per-encoder normalisation' variant of the cross-encoder experiment.
    Returns one row per test window with p = P(class 1), pred, y, fold, model, train/test encoder.
    """
    zoo = model_zoo()
    names = list(models or zoo)
    out = []
    levels = sorted({l for _, l in tables})
    for lvl in levels:
        encs = sorted(e for e, l in tables if l == lvl)
        for task in tasks:
            fc = f'fold_{task}'
            for a in encs:
                wa = tables[(a, lvl)]
                if fc not in wa:
                    continue
                wa = wa.dropna(subset=[fc, task])
                if wa.empty:
                    continue
                Xa, ya = _xy(wa, feature_cols, task)
                ga, fa = wa['group'].to_numpy(), wa[fc].astype(int).to_numpy()
                tests = encs if cross else [a]
                for name in names:
                    factory, grid = zoo[name]
                    for f in sorted(set(fa)):
                        tr = fa != f
                        if len(set(ya[tr])) < 2:
                            continue
                        Xtr = _znorm(Xa[tr], Xa[tr]) if encoder_norm else Xa[tr]
                        model, params = _fit(factory, grid, Xtr, ya[tr], ga[tr], inner_k)
                        for b in tests:
                            wball = tables[(b, lvl)].dropna(subset=[fc, task])
                            wb = wball[wball[fc].astype(int) == f]
                            if wb.empty:
                                continue
                            Xb, yb = _xy(wb, feature_cols, task)
                            if encoder_norm:
                                ref, _ = _xy(wball[wball[fc].astype(int) != f], feature_cols, task)
                                Xb = _znorm(Xb, ref)
                            p = model.predict_proba(Xb)[:, 1]
                            out.append(pd.DataFrame({
                                'level': lvl, 'task': task, 'model': name, 'train_encoder': a, 'test_encoder': b,
                                'fold': f, 'window_id': wb['window_id'].to_numpy(), 'dataset': wb['dataset'].to_numpy(),
                                'rel_path': wb['rel_path'].to_numpy(), 'y': yb, 'p': p, 'pred': (p >= 0.5).astype(int),
                                'encoder_norm': encoder_norm, 'params': str(params)}))
                    log(f'{lvl} {task:5s} {name:11s} trained on {a}' + (f', tested on {len(tests)} encoders' if cross else ''))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def fuse(preds: pd.DataFrame, models: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """Majority vote ('fusion_vote', ties -> positive) and posterior averaging ('fusion_mean') over the models,
    for windows that every listed model predicted (within or cross, per train/test encoder pair)."""
    p = preds if models is None else preds[preds['model'].isin(models)]
    keys = ['level', 'task', 'train_encoder', 'test_encoder', 'fold', 'window_id', 'dataset', 'rel_path', 'y']
    n_models = p['model'].nunique()
    g = p.groupby(keys).agg(p=('p', 'mean'), votes=('pred', 'mean'), n=('model', 'nunique')).reset_index()
    g = g[g['n'] == n_models]
    vote = g.assign(model='fusion_vote', p=g['votes'], pred=(g['votes'] >= 0.5).astype(int))
    mean = g.assign(model='fusion_mean', pred=(g['p'] >= 0.5).astype(int))
    cols = keys + ['model', 'p', 'pred']
    return pd.concat([vote[cols], mean[cols]], ignore_index=True)


# ---------------------------------------------------------------- metrics

def _m(y, p, pred, prefix):
    from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
    r = {f'{prefix}_n': len(y), f'{prefix}_bal_acc': balanced_accuracy_score(y, pred),
         f'{prefix}_f1': f1_score(y, pred, zero_division=0)}
    r[f'{prefix}_auc'] = roc_auc_score(y, p) if len(set(y)) == 2 else np.nan
    return r


def clip_level(preds: pd.DataFrame) -> pd.DataFrame:
    """One row per clip: mean posterior over its windows, predicted positive if >= 0.5."""
    keys = ['level', 'task', 'model', 'train_encoder', 'test_encoder', 'dataset', 'rel_path']
    c = preds.groupby(keys).agg(y=('y', 'first'), p=('p', 'mean')).reset_index()
    c['pred'] = (c['p'] >= 0.5).astype(int)
    c['window_id'] = c['dataset'] + '/' + c['rel_path']
    return c


def metrics_table(preds: pd.DataFrame) -> pd.DataFrame:
    keys = ['level', 'task', 'model', 'train_encoder', 'test_encoder']
    clips = clip_level(preds)
    rows = []
    for k, g in preds.groupby(keys):
        r = dict(zip(keys, k))
        r.update(_m(g['y'], g['p'], g['pred'], 'win'))
        c = clips
        for kk, vv in zip(keys, k):
            c = c[c[kk] == vv]
        r.update(_m(c['y'], c['p'], c['pred'], 'clip'))
        rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- McNemar

def mcnemar(y, pred_a, pred_b) -> Dict[str, float]:
    """Exact McNemar test on paired predictions: b = A right & B wrong, c = A wrong & B right,
    p = two-sided binomial test of b vs c (exact, so it is valid for small counts too)."""
    from scipy.stats import binomtest
    ca, cb = np.asarray(pred_a) == np.asarray(y), np.asarray(pred_b) == np.asarray(y)
    b, c = int((ca & ~cb).sum()), int((~ca & cb).sum())
    p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    return {'n': len(ca), 'acc_a': float(ca.mean()), 'acc_b': float(cb.mean()), 'b_a_only': b, 'c_b_only': c,
            'p_value': float(p)}


def mcnemar_table(preds: pd.DataFrame, compare: str = 'test_encoder', unit: str = 'clip') -> pd.DataFrame:
    """Pairwise McNemar tests between the values of `compare` ('test_encoder' within-encoder: encoders compared
    for the same model; 'model': models compared for the same encoder), everything else held fixed.

    unit='clip' (default) tests clip-level decisions: windows of one clip are not independent, which the test
    assumes. unit='window' is also available, but read its p-values as optimistic.
    Holm correction is applied within each (level, task, fixed value) family.
    """
    p = preds[preds['train_encoder'] == preds['test_encoder']]
    if unit == 'clip':
        p = clip_level(p)
    fixed = 'model' if compare == 'test_encoder' else 'test_encoder'
    rows = []
    for (lvl, task, fx), g in p.groupby(['level', 'task', fixed]):
        piv_pred = g.pivot_table(index='window_id', columns=compare, values='pred')
        piv_y = g.groupby('window_id')['y'].first()
        piv_pred = piv_pred.dropna()
        names = list(piv_pred.columns)
        fam = []
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = names[i], names[j]
                r = mcnemar(piv_y.loc[piv_pred.index], piv_pred[a], piv_pred[b])
                fam.append({'level': lvl, 'task': task, fixed: fx, 'a': a, 'b': b, 'unit': unit, **r})
        if fam:
            ps = np.array([f['p_value'] for f in fam])
            order = np.argsort(ps)
            m = len(ps)
            adj = np.empty(m)
            running = 0.0
            for rank, idx in enumerate(order):
                running = max(running, min(1.0, (m - rank) * ps[idx]))
                adj[idx] = running
            for f, h in zip(fam, adj):
                f['p_holm'] = float(h)
            rows += fam
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- separability

def separability(w: pd.DataFrame, feature_cols: Sequence[str], task: str, ridge: float = 0.1) -> Tuple[pd.DataFrame, dict]:
    """Class separability of the features for one encoder/level table (descriptive; no classifier is trained).

    Per feature: Fisher ratio (m1 - m0)^2 / (v1 + v0) and the Bhattacharyya distance of two 1-D Gaussians.
    Whole vector (after standardising each feature on all windows): Bhattacharyya distance of two multivariate
    Gaussians, with `ridge` (default 0.1, on standardised features) added to the covariance diagonals, since
    72 features and correlated windows make the sample covariances ill-conditioned; and the Fisher criterion
    of the LDA direction.
    """
    d = w.dropna(subset=[task])
    X, y = _xy(d, feature_cols, task)
    x0, x1 = X[y == 0], X[y == 1]
    m0, m1, v0, v1 = x0.mean(0), x1.mean(0), x0.var(0), x1.var(0)
    with np.errstate(divide='ignore', invalid='ignore'):
        fisher = (m1 - m0) ** 2 / (v1 + v0)
        vs = (v0 + v1) / 2
        bhat = 0.25 * (m1 - m0) ** 2 / (v0 + v1) + 0.5 * np.log(vs / np.sqrt(v0 * v1))
    per = pd.DataFrame({'feature': list(feature_cols), 'fisher': fisher, 'bhattacharyya': bhat}).replace(
        [np.inf, -np.inf], np.nan).sort_values('fisher', ascending=False)

    sd = X.std(0)
    keep = sd > 0
    Z = (X[:, keep] - X[:, keep].mean(0)) / sd[keep]
    z0, z1 = Z[y == 0], Z[y == 1]
    k = Z.shape[1]
    S0 = np.cov(z0, rowvar=False) + ridge * np.eye(k)
    S1 = np.cov(z1, rowvar=False) + ridge * np.eye(k)
    S = (S0 + S1) / 2
    dm = z1.mean(0) - z0.mean(0)
    _, ld = np.linalg.slogdet(S)
    _, ld0 = np.linalg.slogdet(S0)
    _, ld1 = np.linalg.slogdet(S1)
    db = float(0.125 * dm @ np.linalg.solve(S, dm) + 0.5 * (ld - 0.5 * (ld0 + ld1)))
    wlda = np.linalg.solve(S0 + S1, dm)
    p0, p1 = z0 @ wlda, z1 @ wlda
    j = float((p1.mean() - p0.mean()) ** 2 / (p1.var() + p0.var()))
    summary = {'task': task, 'n0': len(z0), 'n1': len(z1), 'features': int(k), 'bhattacharyya_mv': db,
               'bayes_error_bound': float(np.sqrt(len(z0) * len(z1)) / len(Z) * np.exp(-db)),
               'fisher_lda': j}
    return per, summary
