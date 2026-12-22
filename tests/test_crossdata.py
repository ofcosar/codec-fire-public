import numpy as np
import pandas as pd

from codecfire import crossdata as L, experiments as X


def _table():
    rng = np.random.default_rng(0)
    rows = []
    for d in ('kmu', 'firesense', 'mivia_fire'):
        for c in range(10):
            y = c % 2
            for win in range(3):
                rows.append({'dataset': d, 'rel_path': f'{d}{c}.avi', 'window_id': f'{d}/{d}{c}.avi#{win}', 'group': f'{d}/{c}',
                             'fire': y, 'densesmoke': y if d == 'kmu' else np.nan, 'f0': 8 * y + rng.normal(), 'f1': rng.normal()})
    t = pd.DataFrame(rows)
    t.loc[t['rel_path'] == 'kmu0.avi', 'group'] = 'firesense/0'      # a near-duplicate in another dataset
    return t


def test_leave_one_dataset_out(monkeypatch):
    t = _table()
    seen = []
    fit = X._fit
    monkeypatch.setattr(X, '_fit', lambda f, g, A, y, groups, k: seen.append(set(groups)) or fit(f, g, A, y, groups, k))
    p = L.run({('libx265', 'L2'): t}, ['f0', 'f1'], tasks=('fire', 'densesmoke'), models=['gauss_bayes', 'mlp'], log=lambda *a: None)
    assert set(p['task']) == {'fire'}                                 # one dataset only: skipped
    assert (p['fold'] == p['dataset']).all() and len(p) == 2 * len(t)
    order = sorted(t['dataset'].unique())
    for i, groups in enumerate(seen):                                 # no group of the held-out dataset in training
        assert not groups & set(t.loc[t['dataset'] == order[i // 2], 'group'])
    r = X.by_dataset(pd.concat([p, X.fuse(p)], ignore_index=True))
    assert (r.loc[r['model'] == 'gauss_bayes', 'bal_acc'] > 0.9).all(), r
    tex = L.table(L.compare(r, r[r['dataset'] != 'kmu']), 'fire', 'L2', 'gauss_bayes')
    assert 'Mean' in tex and 'KMU (5/5)' in tex and tex.count(r'\begin{table}') == 1
