"""Markov model, temporal CNN and pixel CNN (notebook 07). Nothing here touches real data.

    python -m pytest tests/test_seqmodels.py -q
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from test_dataset_features import ENCODERS, FPS, _labelled, synth  # noqa: E402,F401  (synth is a fixture)
from codecfire import encode as E  # noqa: E402
from codecfire import experiments as X  # noqa: E402
from codecfire import seqmodels as Q  # noqa: E402
from codecfire import sequences as S  # noqa: E402

needs_torch = pytest.mark.skipif(__import__('importlib').util.find_spec('torch') is None, reason='no torch')
quiet = dict(log=lambda *a: None)


def _maps(size, skip, intra=0.0):
    ch = {'blk_log2': size, 'frac_skip': skip, 'frac_intra': intra}
    return np.stack([S._quantise(c, np.full((1, 1), ch.get(c, 0.0))) for c in S.MAP_CHANNELS])[None]


def test_symbols():
    names = [Q.SYMBOL_NAMES[int(Q.partition_symbols(m)[0, 0])] for m in
             (_maps(3, 0), _maps(3, 1), _maps(4, 0.9), _maps(5, 0.1), _maps(6, 1), _maps(7, 1), _maps(5, 0, 1))]
    assert names == ['<=8_coded', '<=8_skip', '16_skip', '32_coded', '>=64_skip', '>=64_skip', 'intra']


def test_transition_codes_break_at_intra():
    n = Q.N_SYM
    sym = np.array([[8], [1], [2], [3], [8], [4], [5]])
    c = Q.transition_codes(sym, np.arange(7), np.array([1, 0, 0, 0, 1, 0, 0]))[:, 0].tolist()
    assert c == [n * n + 1, 1 * n + 2, 2 * n + 3, n * n + 4, 4 * n + 5]


def _chain(rng, stay, T=20, regions=30):
    s = [rng.integers(0, 2, regions)]
    for _ in range(T - 1):
        s.append(np.where(rng.random(regions) < stay, s[-1], 1 - s[-1]))
    return Q.transition_codes(np.stack(s), np.arange(T), np.zeros(T))


def test_markov_uses_the_order():
    """Both classes have the same symbol histogram; only how often the symbol changes differs."""
    rng = np.random.default_rng(0)
    y = np.tile([0, 1], 30)
    X_ = np.empty(60, dtype=object)
    for i in range(60):
        X_[i] = _chain(rng, 0.5 if y[i] else 0.8)
    m = Q.Markov().fit(X_[:40], y[:40], np.arange(40) // 2 * 2 + y[:40])
    assert ((m.predict(X_[40:]) >= 0.5) == y[40:]).mean() >= 0.95
    A = np.arange(Q.N_SYM ** 2).reshape(Q.N_SYM, -1)
    assert m.llr[A[0, 1]] > 0 > m.llr[A[0, 0]]                       # class 1 changes more often


def test_picture_sequences_fit_any_frame_rate():
    for n in (5, 30):
        stats = np.repeat(np.linspace(0, 1, n)[:, None], len(S.STAT_NAMES), 1).astype(np.float32)
        q = Q.picture_sequences(stats, np.arange(n), (np.arange(n) == 0).astype(int))
        assert q.shape == (len(S.STAT_NAMES), Q.STEPS)
        i = S.STAT_NAMES.index('frac_skip__mean')
        assert np.allclose(q[i], np.linspace(1 / (n - 1), 1, Q.STEPS), atol=1e-6)


@pytest.fixture(scope='module')
def data(synth):  # noqa: F811
    d, log, _ = synth
    clips, pairs, folds, w = _labelled(d, log)
    tables, _ = X.common_windows({(e, 'L2'): w[w['encoder'] == e] for e in ENCODERS})
    return d, tables, Q.load_inputs(tables, d / 'features', 'p')


def _check(p, tables, encs):
    for (a, b), g in p.groupby(['train_encoder', 'test_encoder']):
        t = tables[(b, 'L2')].set_index('window_id').sort_index()
        g = g.set_index('window_id').sort_index()
        assert g.index.tolist() == t.index.tolist()                              # every window exactly once
        assert (g['fold'] == t['fold_fire']).all()                                 # in the fold it was held out of
        assert (g['y'] == t['fire']).all()
    assert p.groupby(['train_encoder', 'test_encoder']).ngroups == encs


def test_markov_on_bitstreams(data):
    _, tables, (codes, _) = data
    p = Q.run(tables, codes, Q.Markov, ['fire'], cross=True, **quiet)
    _check(p, tables, len(ENCODERS) ** 2)
    m = X.metrics_table(p[p['train_encoder'] == p['test_encoder']])
    assert (m['clip_bal_acc'] >= 0.8).all(), m


@needs_torch
def test_tcnn_on_bitstreams(data):
    _, tables, (codes, seqs) = data
    make = lambda: Q.TemporalCNN(max_epochs=15, seeds=1, batch=8)      # noqa: E731
    p = Q.run(tables, seqs, make, ['fire'], cross=True, encoder_norm=True, **quiet)
    _check(p, tables, len(ENCODERS) ** 2)
    m = X.metrics_table(p[p['train_encoder'] == p['test_encoder']])
    assert (m['clip_bal_acc'] >= 0.8).all(), m
    # the rest of the pipeline accepts the new predictions
    both = pd.concat([p, Q.run(tables, codes, Q.Markov, ['fire'], **quiet)])
    within = both[both['train_encoder'] == both['test_encoder']]
    assert set(X.fuse(within)['model']) == {'fusion_vote', 'fusion_mean'}
    vs = Q.versus(within, p[(p['train_encoder'] == ENCODERS[0]) & (p['test_encoder'] == ENCODERS[0])])
    assert len(vs) == 2 * len(ENCODERS) and vs['p_group_holm'].between(0, 1).all()


@needs_torch
def test_test_fold_does_not_influence_the_model(data):
    """Changing the held-out windows' inputs and labels must not change the other predictions of that fold's model."""
    _, tables, (codes, seqs) = data
    k = (ENCODERS[0], 'L2')
    t = tables[k].reset_index(drop=True)
    held = np.flatnonzero(t['fold_fire'] == 0)
    probe, rest = held[0], held[1:]
    t2 = t.copy()
    t2.loc[rest, 'fire'] = 1 - t2.loc[rest, 'fire']
    z = seqs[k].copy()
    z[rest] += 100
    c = codes[k].copy()
    c[rest] = [np.zeros_like(x) for x in c[rest]]
    for make, a, b in ((Q.Markov, codes[k], c), (lambda: Q.TemporalCNN(max_epochs=3, seeds=1), seqs[k], z)):
        p1, p2 = (Q.run({k: tt}, {k: x}, make, ['fire'], **quiet).query('fold == 0').set_index('window_id')['p']
                  for tt, x in ((t, a), (t2, b)))
        wid = t.loc[probe, 'window_id']
        assert p1[wid] == pytest.approx(p2[wid], abs=1e-6)


@needs_torch
def test_pixel_cnn(data, tmp_path):
    d, tables, _ = data
    k = (ENCODERS[0], 'L2')
    x, cost = Q.decoded_pictures(tables[k], d / 'encoded', 'p', tmp_path, E.FFMPEG, size=32)
    assert x.shape == (len(tables[k]), 3, 32, 32, 3) and (cost['frames'] == 4 * FPS).all()
    again, cost2 = Q.decoded_pictures(tables[k], d / 'encoded', 'p', tmp_path, 'no-ffmpeg-needed', size=32)
    assert (x == again).all() and len(cost2) == len(cost)
    # the right pictures: window 1 of clip00 shows display pictures 11, 15 and 18
    i = tables[k].index[(tables[k]['rel_path'] == 'clip00.mkv') & (tables[k]['win'] == 1)][0]
    r = tables[k].loc[i]
    import subprocess
    out = subprocess.run([E.FFMPEG, '-loglevel', 'error', '-i', str(d / 'encoded' / 'p' / r['out_rel_path']), '-vf',
                          r'select=eq(n\,11)+eq(n\,15)+eq(n\,18),scale=32:32:flags=area', '-fps_mode', 'passthrough',
                          '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], capture_output=True).stdout
    assert (np.frombuffer(out, np.uint8).reshape(3, 32, 32, 3) == x[i]).all()
    keep = {}
    p = Q.run({k: tables[k]}, {k: x}, lambda: Q.PixelCNN(fixed_epochs=2), ['fire'], keep=keep, **quiet)
    _check(p, tables, 1)
    assert Q.inference_ms(keep['model'], x, n=4) > 0
