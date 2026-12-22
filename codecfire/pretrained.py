"""A second, stronger pixel reference (notebook 08): an ImageNet-pretrained ResNet-50, frozen, with a logistic
regression on its features. Same windows, folds and tests as the other models. docs/pretrained_reference.md
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

NAME = 'resnet50_pixel'
SIZE = 224                                   # pixels per side of the decoded pictures
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)         # what the ImageNet weights expect


def resnet50(weights: str | None = 'IMAGENET1K_V1'):
    """The network without its last layer. weights=None: random weights, for tests only."""
    import torch
    from torchvision.models import resnet50 as make
    net = make(weights=weights)
    net.fc = torch.nn.Identity()
    return net.eval()


def window_features(pictures: np.ndarray, net, batch: int = 32) -> np.ndarray:
    """(n, pictures, h, w, 3) uint8 -> (n, 2048): the network's features, averaged over the pictures of a window.
    Nothing is fitted here, so it can run once for all folds."""
    import torch
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    net = net.to(dev).eval()
    mean, std = (torch.tensor(v, device=dev).view(1, 3, 1, 1) for v in (MEAN, STD))
    n, t = pictures.shape[:2]
    out = []
    with torch.no_grad():
        for i in range(0, n, batch):
            x = torch.from_numpy(pictures[i:i + batch]).to(dev).flatten(0, 1).permute(0, 3, 1, 2).float() / 255
            out.append(net((x - mean) / std).view(-1, t, 2048).mean(1).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def cached_features(table, path, make) -> np.ndarray:
    """make() -> features of the table's rows, stored in `path` and reused as long as the windows are the same."""
    key = (table['window_id'] + ' ' + table['run_id'].astype(str)).to_numpy(dtype=str)
    path = Path(path)
    if path.exists():
        with np.load(path) as z:
            if np.array_equal(z['key'], key):
                return z['x']
    x = make()
    assert len(x) == len(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.part')
    with open(tmp, 'wb') as fh:
        np.savez_compressed(fh, x=x, key=key)
    os.replace(tmp, path)
    return x


class LinearProbe:
    """Logistic regression with balanced classes (= equal priors); C from a grouped inner cross-validation on the training
    windows, scaling inside the pipeline. For seqmodels.run."""

    name = NAME
    grid = {'clf__C': [1e-4, 1e-3, 1e-2, 1e-1, 1]}

    def fit(self, X, y, groups):
        from sklearn.linear_model import LogisticRegression

        from . import experiments
        self.model, self.params = experiments._fit(
            lambda: experiments._pipe(LogisticRegression(class_weight='balanced', max_iter=2000)), self.grid, X, y, groups)
        return self

    def predict(self, X):
        return self.model.predict_proba(X)[:, 1]

    def info(self):
        return {k.replace('clf__', ''): v for k, v in self.params.items()}
