"""Sequence models on the compressed-domain summaries, and the pixel-domain reference (notebook 07).

  markov      class-conditional Markov chains over block-partition symbols of 32x32 regions
  tcnn        small 1-D CNN over the per-picture numbers of a window
  cnn_pixel   small 2-D CNN on decoded pictures (the reference the compressed-domain models are compared with)

They use the windows, targets, groups and saved folds of notebook 05, and `run` returns the same table as
codecfire.experiments.run, so metrics, fusion and the paired tests work on them unchanged. Everything that is
fitted (transition tables, calibration, scaling, number of epochs) is fitted on the training folds only.
All posteriors are for equal class priors, like experiments.equal_prior. Details: docs/sequence_models.md
"""

from __future__ import annotations

import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import sequences as S

Tables = Dict[Tuple[str, str], pd.DataFrame]

# ---------------------------------------------------------------- Markov model

SIZE_EDGES = [3.5, 4.5, 5.5]        # region-mean log2 block side: about 8 or less | 16 | 32 | 64 and more
N_SYM = 2 * (len(SIZE_EDGES) + 1) + 1         # size class x (skipped, coded), and one symbol for intra
SYMBOL_NAMES = [f'{s}_{m}' for s in ('<=8', '16', '32', '>=64') for m in ('coded', 'skip')] + ['intra']


def partition_symbols(maps: np.ndarray) -> np.ndarray:
    """uint8 maps (T, C, R, K) -> symbols (T, regions): the block-size class of the region, split by whether most of
    it is skipped. A region that is mostly intra coded in an inter picture has its own symbol."""
    x = S.decode_maps(maps)
    i = {c: j for j, c in enumerate(S.MAP_CHANNELS)}
    sym = 2 * np.digitize(x[:, i['blk_log2']], SIZE_EDGES) + (x[:, i['frac_skip']] >= 0.5)
    sym[x[:, i['frac_intra']] >= 0.5] = N_SYM - 1
    return sym.reshape(len(sym), -1).astype(np.uint8)


def transition_codes(sym: np.ndarray, frame: np.ndarray, intra: np.ndarray) -> np.ndarray:
    """(pictures, regions) codes: a*N_SYM + b for a transition a -> b from the previous picture, N_SYM^2 + b for the
    first picture of a run. Intra pictures are left out and end the run."""
    keep = np.flatnonzero(intra == 0)
    s, f = sym[keep].astype(np.int64), frame[keep]
    codes = N_SYM * N_SYM + s
    follows = np.flatnonzero(np.diff(f) == 1) + 1
    codes[follows] = s[follows - 1] * N_SYM + s[follows]
    return codes.astype(np.uint8)


class Markov:
    """First-order Markov chain per class; every 32x32 region of a window is one realisation of the chain.

    A window's evidence is the log-likelihood ratio per region (mean over time), summarised as its mean over all regions
    and over the 10 % highest regions (fire and smoke are local). Regions are far from independent, so the sum of the
    ratios would give absurdly certain posteriors. A logistic regression on the two numbers, fitted on
    out-of-fold scores of the training groups, turns them into a posterior instead.
    """

    name = 'markov'

    def __init__(self, alpha: float = 0.01, top: float = 0.1, inner_k: int = 3):
        self.alpha, self.top, self.inner_k = alpha, top, inner_k

    def _tables(self, X, y):
        n = N_SYM * N_SYM + N_SYM
        llr = 0.0
        for c, sign in ((1, 1), (0, -1)):
            # every window has weight 1, whatever its resolution and frame rate
            cnt = sum(np.bincount(x.ravel(), minlength=n) / x.size for x in X[y == c]) + self.alpha
            A, p0 = cnt[:N_SYM ** 2].reshape(N_SYM, N_SYM), cnt[N_SYM ** 2:]
            llr = llr + sign * np.log(np.concatenate([(A / A.sum(1, keepdims=True)).ravel(), p0 / p0.sum()]))
        return llr

    def _scores(self, llr, X):
        out = np.empty((len(X), 2))
        for i, x in enumerate(X):
            r = llr[x].mean(0)
            k = max(1, int(round(self.top * r.size)))
            out[i] = r.mean(), np.partition(r, r.size - k)[-k:].mean()
        return out

    def fit(self, X, y, groups):
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        oof, seen = np.zeros((len(X), 2)), np.zeros(len(X), bool)
        for tr, te in inner_splits(y, groups, self.inner_k):
            oof[te], seen[te] = self._scores(self._tables(X[tr], y[tr]), X[te]), True
        self.llr = self._tables(X, y)
        if len(set(y[seen])) < 2:           # too few groups for out-of-fold scores
            oof, seen = self._scores(self.llr, X), np.ones(len(X), bool)
        self.cal = make_pipeline(StandardScaler(), LogisticRegression(class_weight='balanced')).fit(oof[seen], y[seen])
        return self

    def predict(self, X):
        return self.cal.predict_proba(self._scores(self.llr, X))[:, 1]

    def info(self):
        return {'coef': self.cal[-1].coef_[0].round(2).tolist()}


def inner_splits(y, groups, k):
    """Grouped, stratified inner splits whose training part has both classes ([] when a class has one group)."""
    from sklearn.model_selection import StratifiedGroupKFold
    n = min(k, *(len(set(groups[y == v])) for v in (0, 1)))
    if n < 2:
        return []
    return [(tr, te) for tr, te in StratifiedGroupKFold(n_splits=n).split(np.zeros(len(y)), y, groups)
            if len(set(y[tr])) == 2]


# ---------------------------------------------------------------- CNNs

def _torch():
    import torch
    return torch


def device() -> str:
    return 'cuda' if _torch().cuda.is_available() else 'cpu'


class _CNN:
    """Shared training: class-balanced cross-entropy (= equal priors), AdamW. The number of epochs is the minimum of the
    validation loss over grouped inner splits of the training windows; then the network is trained again on
    all training windows, once per seed, and the posteriors of the seeds are averaged."""

    max_epochs, batch, lr, weight_decay, seeds, inner_k = 40, 64, 1e-3, 1e-2, 3, 3
    fixed_epochs = None         # a number: train that long, no inner validation

    def __init__(self, **kw):
        for k, v in kw.items():
            if not hasattr(type(self), k):
                raise TypeError(k)
            setattr(self, k, v)

    # subclasses: net(shape), scale(X) -> state, prepare(batch tensor on the device, state), augment(batch)
    def _epochs(self, X, y, epochs, seed, val=None):
        torch = _torch()
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        dev = device()
        state = self.scale(X)
        net = self.net(X.shape).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        w = len(y) / (2.0 * np.bincount(y, minlength=2))
        curve = []
        for _ in range(epochs):
            net.train()
            order = rng.permutation(len(X))
            for i in range(0, len(X), self.batch):
                j = order[i:i + self.batch]
                if len(j) < 2:
                    continue                                          # batch norm needs two samples
                xb = self.augment(self.prepare(torch.from_numpy(X[j]).to(dev), state))
                yb, wb = (torch.as_tensor(a, dtype=torch.float32, device=dev) for a in (y[j], w[y[j]]))
                loss = (wb * torch.nn.functional.binary_cross_entropy_with_logits(net(xb), yb, reduction='none')).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            if val is not None:
                p = np.clip(self._posterior(net, state, val[0]), 1e-6, 1 - 1e-6)
                ll = np.where(val[1] == 1, -np.log(p), -np.log(1 - p))
                curve.append(np.mean([ll[val[1] == c].mean() for c in set(val[1])]))
        return net, state, curve

    def _posterior(self, net, state, X):
        torch = _torch()
        net.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(X), 256):
                xb = self.prepare(torch.from_numpy(X[i:i + 256]).to(device()), state)
                out.append(torch.sigmoid(net(xb)).cpu().numpy())
        return np.concatenate(out).astype(np.float64)

    def fit(self, X, y, groups):
        curves = [self._epochs(X[tr], y[tr], self.max_epochs, 100, (X[te], y[te]))[2]
                  for tr, te in ([] if self.fixed_epochs else inner_splits(y, groups, self.inner_k))]
        self.epochs = self.fixed_epochs or (int(np.argmin(np.mean(curves, axis=0))) + 1 if curves else self.max_epochs // 2)
        self.nets = [self._epochs(X, y, self.epochs, s)[:2] for s in range(self.seeds)]
        return self

    def predict(self, X):
        return np.mean([self._posterior(n, s, X) for n, s in self.nets], axis=0)

    def info(self):
        return {'epochs': self.epochs}


class TemporalCNN(_CNN):
    """X: (n, channels, steps) float32, from `picture_sequences`."""

    name = 'tcnn'

    def net(self, shape):
        nn = _torch().nn

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.body = nn.Sequential(nn.Dropout(0.1), nn.Conv1d(shape[1], 32, 3, padding=1), nn.BatchNorm1d(32), nn.ReLU(),
                                          nn.Conv1d(32, 32, 3, padding=1), nn.BatchNorm1d(32), nn.ReLU())
                self.head = nn.Sequential(nn.Dropout(0.5), nn.Linear(64, 1))

            def forward(self, x):
                h = self.body(x)
                return self.head(_torch().cat([h.mean(2), h.amax(2)], 1))[:, 0]
        return Net()

    def scale(self, X):
        m, s = X.mean((0, 2), keepdims=True), X.std((0, 2), keepdims=True)
        return m, np.where(s > 1e-6, s, 1.0).astype(np.float32)

    def prepare(self, x, state):
        torch = _torch()
        m, s = (torch.from_numpy(a).to(x.device) for a in state)
        return ((x - m) / s).clamp(-10, 10)

    def augment(self, x):
        return x + 0.1 * _torch().randn_like(x)


class PixelCNN(_CNN):
    """X: (n, pictures, height, width, 3) uint8, from `decoded_pictures`. Each picture goes through the same
    2-D CNN and the window's logit is the mean over its pictures. The number of epochs is fixed (docs/sequence_models.md)."""

    name = 'cnn_pixel'
    fixed_epochs, seeds, batch = 24, 1, 32

    def net(self, shape):
        nn = _torch().nn

        def block(a, b):
            return [nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(), nn.MaxPool2d(2)]

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.body = nn.Sequential(*block(3, 16), *block(16, 32), *block(32, 64), *block(64, 64))
                self.head = nn.Sequential(nn.Dropout(0.5), nn.Linear(128, 1))

            def forward(self, x):                       # (n, pictures, 3, h, w)
                n, t = x.shape[:2]
                h = self.body(x.flatten(0, 1))
                z = self.head(_torch().cat([h.mean((2, 3)), h.amax((2, 3))], 1))
                return z.view(n, t).mean(1)
        return Net()

    def scale(self, X):
        return None                                     # fixed scaling, nothing fitted

    def prepare(self, x, state):
        return (x.permute(0, 1, 4, 2, 3).float() / 255 - 0.5) / 0.25

    def augment(self, x):
        """One flip, shift, contrast and brightness per window."""
        torch = _torch()
        n, h, w = len(x), x.shape[-2], x.shape[-1]
        flip = torch.rand(n, device=x.device) < 0.5
        x = torch.where(flip.view(-1, 1, 1, 1, 1), x.flip(-1), x)
        dy, dx = (int(torch.randint(-(s // 10), s // 10 + 1, (1,))) for s in (h, w))
        x = torch.roll(x, (dy, dx), (-2, -1))
        gain = 1 + 0.4 * (torch.rand(n, 1, 1, 1, 1, device=x.device) - 0.5)
        return x * gain + 0.6 * (torch.rand(n, 1, 1, 1, 1, device=x.device) - 0.5)


# ---------------------------------------------------------------- model inputs, one item per row of the window table

def _per_stream(table: pd.DataFrame, make: Callable, workers: int = 8) -> list:
    """make(out_rel_path, its window rows) -> one item per row; reads several files at once (Drive is slow)."""
    t = table.reset_index(drop=True)
    out = [None] * len(t)
    parts = list(t.groupby('out_rel_path'))
    with ThreadPoolExecutor(workers) as ex:
        for (_, g), items in zip(parts, ex.map(lambda p: make(*p), parts)):
            for i, item in zip(g.index, items):
                out[i] = item
    return out


def _slices(features_root, profile, rel, g):
    q = S.load(features_root, profile, rel, g['run_id'].iloc[0])
    for a, b in zip(g['frame_start'], g['frame_end']):
        m = (q['frame'] >= a) & (q['frame'] < b)
        if m.sum() != b - a:
            raise ValueError(f'{rel}: the summary lacks pictures of window {a}-{b}')
        yield q, m


LOG_STATS = ('cu_bits', 'res_bits', 'n_coeff', 'sum_abs', 'bpp')        # heavy-tailed: log(1 + x)
STEPS = 24


def picture_sequences(q_stats, frame, intra, steps: int = STEPS) -> np.ndarray:
    """(channels, steps): the inter pictures' numbers, interpolated to a fixed number of steps over the window, so
    clips of any frame rate fit one network."""
    keep = intra == 0
    x, t = q_stats[keep].astype(np.float64), frame[keep].astype(np.float64)
    heavy = [n.split('__')[0] in LOG_STATS for n in S.STAT_NAMES]
    x[:, heavy] = np.log1p(np.maximum(x[:, heavy], 0) * np.where(np.asarray(S.STAT_NAMES)[heavy] == 'bpp', 1000, 1))
    at = np.linspace(t[0], t[-1], steps)
    return np.stack([np.interp(at, t, c) for c in x.T]).astype(np.float32)


def load_inputs(tables: Tables, features_root, profile: str) -> Tuple[dict, dict]:
    """Inputs of the Markov model and of the temporal CNN for every (encoder, level) table."""
    codes, seqs = {}, {}
    for key, table in tables.items():
        def make(rel, g):
            return [(transition_codes(partition_symbols(q['maps'][m]), q['frame'][m], q['intra'][m]),
                     picture_sequences(q['stats'][m], q['frame'][m], q['intra'][m]))
                    for q, m in _slices(features_root, profile, rel, g)]
        items = _per_stream(table, make)
        a = np.empty(len(items), dtype=object)
        for i, it in enumerate(items):
            a[i] = it[0]
        codes[key], seqs[key] = a, np.stack([it[1] for it in items])
    return codes, seqs


def decoded_pictures(table: pd.DataFrame, encoded_root, profile: str, cache_root, ffmpeg: str = 'ffmpeg',
                     size: int = 128, per_window: int = 3, workers: int = 2, log=print) -> Tuple[np.ndarray, pd.DataFrame]:
    """`per_window` evenly spaced pictures of every window, decoded from the bitstream and scaled to size x size RGB.
    Returns (n, per_window, size, size, 3) uint8 and the decoding cost per bitstream (CPU time of full
    decoding plus scaling). Results are cached in <cache_root>/<out_rel_path>.npz."""
    cost = []

    def make(rel, g):
        run_id = str(g['run_id'].iloc[0])
        n = g['frame_end'] - g['frame_start']
        want = np.stack([g['frame_start'] + ((j + 0.5) * n / per_window).astype(int) for j in range(per_window)], 1)
        cache = Path(cache_root) / f'{rel}.npz'
        key = f'{run_id} {size}'
        if cache.exists():
            with np.load(cache) as z:
                if str(z['key']) == key and np.array_equal(z['want'], want):
                    cost.append((rel, int(z['frames']), float(z['cpu_s'])))
                    return z['x']
        src = Path(encoded_root) / profile / rel
        cmd = [ffmpeg, '-hide_banner', '-loglevel', 'error', '-i', str(src), '-an', '-fps_mode', 'passthrough',
               '-vf', f'scale={size}:{size}:flags=area', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-']
        need, got, k, nbytes = set(want.ravel().tolist()), {}, 0, size * size * 3
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
        while True:
            buf = p.stdout.read(nbytes)
            if len(buf) < nbytes:
                break
            if k in need:
                got[k] = np.frombuffer(buf, np.uint8).reshape(size, size, 3)
            k += 1
        p.stdout.close()
        _, status, ru = os.wait4(p.pid, 0)
        p.returncode = os.waitstatus_to_exitcode(status)
        if p.returncode or need - set(got):
            raise RuntimeError(f'decoding {rel} failed (exit code {p.returncode}, {k} pictures)')
        x = np.stack([np.stack([got[i] for i in row]) for row in want.tolist()])
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_name(cache.name + '.part')
        with open(tmp, 'wb') as fh:
            np.savez_compressed(fh, x=x, want=want, key=key, frames=k, cpu_s=ru.ru_utime + ru.ru_stime)
        os.replace(tmp, cache)
        cost.append((rel, k, ru.ru_utime + ru.ru_stime))
        return x

    x = np.stack(_per_stream(table, make, workers))
    return x, pd.DataFrame(cost, columns=['out_rel_path', 'frames', 'decode_cpu_s'])


def inference_ms(model, X, n: int = 32) -> float:
    """CPU milliseconds per window of one network on one thread (for the cost comparison)."""
    torch = _torch()
    threads = torch.get_num_threads()
    net, state = model.nets[0]
    here = next(net.parameters()).device
    torch.set_num_threads(1)
    try:
        net.to('cpu').eval()
        x = X[:n]
        with torch.no_grad():
            net(model.prepare(torch.from_numpy(x[:2]), state))
            t = time.process_time()
            for i in range(len(x)):
                net(model.prepare(torch.from_numpy(x[i:i + 1]), state))
            return 1000 * (time.process_time() - t) / len(x)
    finally:
        net.to(here)
        torch.set_num_threads(threads)


# ---------------------------------------------------------------- outer cross-validation

def _encoder_norm(X, ref):
    m, s = ref.mean((0, 2), keepdims=True), ref.std((0, 2), keepdims=True)
    return ((X - m) / np.where(s > 1e-6, s, 1.0)).astype(np.float32)


def run(tables: Tables, inputs: dict, make_model: Callable, tasks: Sequence[str], cross: bool = False,
        encoder_norm: bool = False, keep: Optional[dict] = None, log=print) -> pd.DataFrame:
    """Predictions on the saved outer folds, in the format of experiments.run.

    inputs[(encoder, level)]: one item per row of tables[(encoder, level)], same order. Encoders without inputs are
    left out. cross, encoder_norm: as in experiments.run (encoder_norm is for the temporal CNN only).
    keep: dict that receives the last fitted model, for the cost measurement.
    """
    out = []
    for (a, lvl) in sorted(inputs):
        for task in tasks:
            fc = f'fold_{task}'
            if fc not in tables[(a, lvl)]:
                continue
            sel = {}
            for b in (sorted(e for e, l in inputs if l == lvl) if cross else [a]):
                t = tables[(b, lvl)].reset_index(drop=True)
                assert len(t) == len(inputs[(b, lvl)])
                i = np.flatnonzero(t[fc].notna() & t[task].notna())
                sel[b] = t.loc[i].reset_index(drop=True), inputs[(b, lvl)][i]
            wa, Xa = sel[a]
            if wa.empty:
                continue
            ya, ga, fa = wa[task].astype(int).to_numpy(), wa['group'].to_numpy(), wa[fc].astype(int).to_numpy()
            t0, infos = time.time(), []
            for f in sorted(set(fa)):
                tr = fa != f
                if len(set(ya[tr])) < 2:
                    continue
                Xtr = _encoder_norm(Xa[tr], Xa[tr]) if encoder_norm else Xa[tr]
                model = make_model().fit(Xtr, ya[tr], ga[tr])
                infos.append(model.info())
                if keep is not None:
                    keep['model'] = model
                for b, (wb, Xb) in sel.items():
                    te = (wb[fc].astype(int) == f).to_numpy()
                    if not te.any():
                        continue
                    Xte = _encoder_norm(Xb[te], Xb[~te]) if encoder_norm else Xb[te]
                    p, w = model.predict(Xte), wb[te]
                    out.append(pd.DataFrame({
                        'level': lvl, 'task': task, 'model': model.name + ('+encnorm' if encoder_norm else ''),
                        'train_encoder': a, 'test_encoder': b, 'fold': f,
                        **{c: w[c].to_numpy() for c in ('window_id', 'dataset', 'rel_path', 'group')},
                        'y': w[task].astype(int).to_numpy(), 'p': p, 'pred': (p >= 0.5).astype(int),
                        'encoder_norm': encoder_norm, 'params': str(infos[-1])}))
            if infos:
                log(f'{lvl} {task:10s} {model.name:9s} trained on {a}: {time.time() - t0:.0f} s, {infos}')
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def versus(preds: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """Clip-level paired tests of every within-encoder result against one reference model (the pixel CNN), on the
    clips both predicted. Holm correction within each (level, task, encoder), as in experiments.mcnemar_table."""
    from . import experiments as X
    ref = X.clip_level(reference)
    rows = []
    within = X.clip_level(preds[preds['train_encoder'] == preds['test_encoder']])
    for (lvl, task, enc), g in within.groupby(['level', 'task', 'test_encoder']):
        r = ref[(ref['level'] == lvl) & (ref['task'] == task)].set_index('window_id')
        fam = []
        for model, m in g.groupby('model'):
            m = m.set_index('window_id')
            ids = m.index.intersection(r.index)
            if not len(ids):
                continue
            y, pa, pb = m.loc[ids, 'y'], m.loc[ids, 'pred'], r.loc[ids, 'pred']
            fam.append({'level': lvl, 'task': task, 'model': model, 'encoder': enc, 'reference': r['model'].iloc[0],
                        'reference_encoder': r['test_encoder'].iloc[0], **X.mcnemar(y, pa, pb),
                        **X.group_test(y, pa, pb, m.loc[ids, 'group'])})
        for f, h, hg in zip(fam, X._holm([f['p_value'] for f in fam]), X._holm([f['p_group'] for f in fam])):
            f['p_holm'], f['p_group_holm'] = float(h), float(hg)
        rows += fam
    return pd.DataFrame(rows)
