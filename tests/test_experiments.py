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


def test_group_test():
    y = np.ones(12, int)
    a, b = np.ones(12, int), np.zeros(12, int)
    # A wins all 12 clips, but they come from 3 scenes: McNemar p is tiny, the group test cannot go below 2/2^3
    g = np.repeat(['s1', 's2', 's3'], 4)
    assert X.mcnemar(y, a, b)['p_value'] < 0.001
    r = X.group_test(y, a, b, g)
    assert (r['n_groups'], r['groups_differ'], r['p_group']) == (3, 3, 0.25)
    assert X.group_test(y, a, a, g)['p_group'] == 1.0
    many = X.group_test(np.ones(40, int), np.ones(40, int), np.zeros(40, int), np.arange(40))
    assert many['p_group'] < 0.001


def test_equal_prior():
    assert abs(X.equal_prior(np.array([0.2]), 0.2)[0] - 0.5) < 1e-12
    assert np.allclose(X.equal_prior(np.array([0.1, 0.9]), 0.5), [0.1, 0.9])


def test_platt_svm_uses_groups():
    """Scenes differ by a large offset in a nuisance feature; the posterior must still separate the classes of new
    scenes, and calibration without usable splits must fall back to the SVM's own threshold."""
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(24), 20)
    y = (g % 2).astype(int)
    A = np.column_stack([y * 2.0 + rng.normal(0, 1, len(g)), rng.normal(0, 3, 24)[g], rng.normal(0, 3, 24)[g]])
    tr = g < 16
    factory, grid = X.model_zoo()['svm_linear']
    m, _ = X._fit(factory, grid, A[tr], y[tr], g[tr])
    p = m.predict_proba(A[~tr])[:, 1]
    assert ((p >= 0.5) == y[~tr]).mean() > 0.7 and p.max() - p.min() > 0.3
    two = np.isin(g, (0, 1))                                     # one group per class: no inner split possible
    m, params = X._fit(factory, grid, A[two], y[two], g[two])
    assert params == {} and (m.a, m.b) == (1.0, 0.0)


def test_common_windows():
    w = pd.DataFrame({'window_id': ['a', 'b', 'c'], 'dataset': 'd', 'rel_path': ['x', 'x', 'y']})
    t, cov = X.common_windows({('e1', 'L2'): w, ('e2', 'L2'): w.iloc[[1, 0]]})
    assert t[('e1', 'L2')]['window_id'].tolist() == t[('e2', 'L2')]['window_id'].tolist() == ['a', 'b']
    assert cov['windows_used'].tolist() == [2, 2]


def test_dataset_only():
    clips = pd.DataFrame({'dataset': ['p'] * 4 + ['n'] * 4, 'fire': [1.] * 4 + [0.] * 4, 'group': list('abcdefgh')})
    r = X.dataset_only(clips, {'fire': dict(zip('abcdefgh', [0, 1] * 4))})
    assert r['dataset_only_bal_acc'][0] == 1.0          # the label is fully given by the dataset
    one = X.dataset_only(clips.assign(dataset='p'), {'fire': dict(zip('abcdefgh', [0, 1] * 4))})
    assert one['dataset_only_bal_acc'][0] == 0.5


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
    assert (t['p_group_holm'] >= t['p_group'] - 1e-12).all()
    assert set(X.by_dataset(allp)['dataset']) == {'synth'}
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
