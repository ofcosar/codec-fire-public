"""Classifiers, fusion, cross-encoder runs, McNemar and separability on the synthetic dataset of
test_dataset_features.py (same fixture). Nothing here touches real data.

    python -m pytest tests/test_experiments.py -q
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from test_dataset_features import ENCODERS, _labelled, synth  # noqa: E402,F401  (synth is a fixture)
from codecfire import experiments as X  # noqa: E402
from codecfire import features as F  # noqa: E402


def test_mcnemar_exact():
    y = np.ones(20, int)
    a = np.ones(20, int)
    b = a.copy()
    b[:6] = 0                                   # A right / B wrong on 6, never the other way
    r = X.mcnemar(y, a, b)
    assert (r['b_a_only'], r['c_b_only']) == (6, 0)
    assert abs(r['p_value'] - 2 * 0.5 ** 6) < 1e-12
    assert X.mcnemar(y, a, a)['p_value'] == 1.0


@pytest.fixture(scope='module')
def tables(synth):
    d, log, _ = synth
    clips, pairs, folds, w = _labelled(d, log)
    return {(e, 'L2'): w[w['encoder'] == e] for e in ENCODERS}


@pytest.fixture(scope='module')
def preds(tables):
    return X.run(tables, F.feature_names(), tasks=('fire',), cross=True, log=lambda *a: None)


def test_all_models_and_pairs(preds, tables):
    assert set(preds['model']) == set(X.model_zoo())
    pairs = set(zip(preds['train_encoder'], preds['test_encoder']))
    assert pairs == {(a, b) for a in ENCODERS for b in ENCODERS}
    # every test window is predicted exactly once per model and encoder pair
    n = preds.groupby(['model', 'train_encoder', 'test_encoder'])['window_id'].agg(['size', 'nunique'])
    assert (n['size'] == n['nunique']).all()
    assert (n['size'] == len(tables[(ENCODERS[0], 'L2')])).all()
    assert preds['p'].between(0, 1).all()


def test_fold_never_seen_in_training(preds, tables):
    # the fold a window is tested in is the fold of its group, i.e. it was held out of training
    w = tables[(ENCODERS[0], 'L2')].set_index('window_id')['fold_fire']
    assert (preds['fold'].to_numpy() == w.loc[preds['window_id']].to_numpy()).all()


def test_metrics_fusion_mcnemar(preds):
    within = preds[preds['train_encoder'] == preds['test_encoder']]
    fused = X.fuse(within)
    assert set(fused['model']) == {'fusion_vote', 'fusion_mean'}
    allp = pd.concat([within, fused], ignore_index=True)
    m = X.metrics_table(allp)
    rbf = m[m['model'] == 'svm_rbf']
    assert (rbf['clip_bal_acc'] >= 0.8).all(), rbf
    t = X.mcnemar_table(allp, compare='test_encoder', unit='clip')
    assert len(t) and t['p_holm'].between(0, 1).all() and (t['p_holm'] >= t['p_value'] - 1e-12).all()
    t2 = X.mcnemar_table(allp, compare='model', unit='window')
    assert {'a', 'b', 'p_value'} <= set(t2.columns)


def test_separability(tables):
    per, s = X.separability(tables[(ENCODERS[0], 'L2')], F.feature_names(), 'fire')
    assert s['n0'] > 0 and s['n1'] > 0 and s['bhattacharyya_mv'] > 0
    assert 0 <= s['bayes_error_bound'] <= 0.5
    # the planted flicker should show up among the most separating features
    assert per['fisher'].iloc[0] > 1.0


def test_report_tables(preds, tables, tmp_path):
    from codecfire import report as R
    within = preds[preds['train_encoder'] == preds['test_encoder']]
    X.metrics_table(pd.concat([within, X.fuse(within)])).to_csv(tmp_path / 'within_metrics.csv', index=False)
    X.metrics_table(preds).to_csv(tmp_path / 'cross_metrics.csv', index=False)
    sep = pd.DataFrame([{'encoder': e, 'level': 'L2', **X.separability(tables[(e, 'L2')], F.feature_names(), 'fire')[1]}
                        for e in ENCODERS])
    sep.to_csv(tmp_path / 'separability.csv', index=False)
    w = R.write_all(tmp_path, ['fire'], ['L2'])
    assert {'within_fire_L2', 'sep_fire'} <= set(w) and any(k.startswith('cross_fire_L2') for k in w)
    for tex in w.values():
        assert tex.count(r'\begin{table}') == 1 and r'\bottomrule' in tex and '_' not in tex.split(r'\label')[0].replace(r'\_', '')
