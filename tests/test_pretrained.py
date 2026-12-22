"""Pretrained pixel reference (notebook 08), with random weights: nothing is downloaded.

    python -m pytest tests/test_pretrained.py -q
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
pytest.importorskip('torchvision')

from codecfire import pretrained as P  # noqa: E402
from codecfire import seqmodels as Q  # noqa: E402


def test_features_match_torchvision_preprocessing():
    import torch
    from torchvision.models import ResNet50_Weights
    torch.manual_seed(0)
    net = P.resnet50(weights=None)
    x = np.random.default_rng(0).integers(0, 255, (3, 2, P.SIZE, P.SIZE, 3), dtype=np.uint8)
    f = P.window_features(x, net, batch=2)
    assert f.shape == (3, 2048)
    prep = ResNet50_Weights.IMAGENET1K_V1.transforms(resize_size=P.SIZE, crop_size=P.SIZE)
    with torch.no_grad():
        ref = net(prep(torch.from_numpy(x[1]).permute(0, 3, 1, 2)).to(next(net.parameters()).device)).mean(0).cpu().numpy()
    assert np.allclose(f[1], ref, atol=1e-4)


def _table(n=60):
    y = np.tile([0., 1.], n // 2)
    g = np.arange(n) // 4 * 2 + y.astype(int)
    return pd.DataFrame({'window_id': [f'd/c{i}#0' for i in range(n)], 'run_id': 'r', 'dataset': 'd',
                         'rel_path': [f'c{i}' for i in range(n)], 'group': [f'g{v}' for v in g], 'fire': y,
                         'fold_fire': (g // 2 % 5).astype(float)})


def test_linear_probe_on_the_saved_folds():
    t = _table()
    X = np.random.default_rng(0).normal(size=(len(t), 50)).astype(np.float32)
    X[:, :10] += 3 * t[['fire']].to_numpy(dtype=np.float32)
    p = Q.run({('e', 'L2'): t}, {('e', 'L2'): X}, P.LinearProbe, ['fire'], log=lambda *a: None).set_index('window_id')
    assert sorted(p.index) == sorted(t['window_id']) and set(p['model']) == {P.NAME}
    assert (p.loc[t['window_id'], 'fold'].to_numpy() == t['fold_fire']).all()
    assert (p['pred'] == p['y']).mean() > 0.8


def test_cache_is_dropped_when_the_windows_change(tmp_path):
    t, calls = _table(), []

    def make():
        calls.append(1)
        return np.zeros((len(t), 3), np.float32)
    for _ in range(2):
        P.cached_features(t, tmp_path / 'f.npz', make)
    assert len(calls) == 1
    P.cached_features(t.assign(run_id='new'), tmp_path / 'f.npz', make)
    assert len(calls) == 2
