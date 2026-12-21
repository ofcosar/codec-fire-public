"""Compact per-picture summary of a bitstream, for the sequence models (Markov model, temporal CNN).

The window table (codecfire.features) keeps one row of statistics per second, which has lost the order of the
pictures. This module keeps, for every picture that lies in a window, intra pictures included:

  stats   (T, F) float32   numbers about the whole picture: mean, std and 95th percentile over the 8x8 cells of every
                           channel of the window features, the share of the picture covered by each coding-block area, motion, bits
  maps    (T, C, R, K) uint8   a coarse map: 8 channels averaged over 32x32-pixel regions (quantised, see `decode_maps`)

plus `frame` (display index), `intra` (1 for an intra picture) and `run_id`, which links the file to the
last successful row of feature_log.csv, the same way as for the window rows. One .npz per bitstream:
features/<profile>/sequences/<out_rel_path>.npz (docs/features.md).

Motion here is the motion of the content (+x right, +y down), i.e. minus the parsers' vectors, as in the window features.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

REGION = 32                         # luma samples per side of a map region
STAT_CHANNELS = ['blk_log2', 'frac_intra', 'frac_inter', 'frac_skip', 'mv_frac', 'mv_mag', 'coded_frac',
                 'cu_bits', 'res_bits', 'n_coeff', 'sum_abs']
AREA_LOG2 = list(range(4, 15))      # log2 of the coding-block area: 4 = 4x4 ... 14 = 128x128
MAP_CHANNELS = ['blk_log2', 'frac_intra', 'frac_skip', 'mv_frac', 'mv_x', 'mv_y', 'coded_frac', 'cu_bits']
STAT_NAMES = ([f'{c}__{s}' for c in STAT_CHANNELS for s in ('mean', 'std', 'p95')]
              + [f'area_{a}' for a in AREA_LOG2]
              + ['mv_vx_mean', 'mv_vy_mean', 'mv_coherence', 'mv_moving_frac', 'mv_up_frac', 'bpp'])


def _quantise(name: str, x: np.ndarray) -> np.ndarray:
    if name == 'blk_log2':                       # 2 (4x4) ... 7 (128x128), steps of 1/32
        q = x * 32
    elif name in ('mv_x', 'mv_y'):               # signed log scale: fine near 0, up to about 15 px/frame
        q = 128 + np.sign(x) * 32 * np.log2(1 + np.abs(x))
    elif name == 'cu_bits':                      # bits per region, log scale
        q = 16 * np.log2(1 + np.maximum(x, 0))
    else:                                        # fractions
        q = x * 255
    return np.clip(np.rint(q), 0, 255).astype(np.uint8)


def decode_maps(maps: np.ndarray) -> np.ndarray:
    """uint8 maps (T, C, R, K) -> float32 in the units of the grid channels (mv in px/frame, cu_bits in bits per region)."""
    q = maps.astype(np.float32)
    out = q / 255.0
    for i, name in enumerate(MAP_CHANNELS):
        if name == 'blk_log2':
            out[:, i] = q[:, i] / 32
        elif name in ('mv_x', 'mv_y'):
            d = q[:, i] - 128
            out[:, i] = np.sign(d) * (2 ** (np.abs(d) / 32) - 1)
        elif name == 'cu_bits':
            out[:, i] = 2 ** (q[:, i] / 16) - 1
    return out


def _pool(x: np.ndarray, k: int, w: Optional[np.ndarray] = None, total: bool = False) -> np.ndarray:
    """k x k block mean of a cell map (mean over the cells inside the picture; weighted by w; or the sum)."""
    w = np.ones_like(x) if w is None else w
    ph, pw = -x.shape[0] % k, -x.shape[1] % k

    def s(a):
        a = np.pad(a, ((0, ph), (0, pw)))
        return a.reshape(a.shape[0] // k, k, a.shape[1] // k, k).sum(axis=(1, 3))

    num = s(x * w)
    return num if total else num / np.maximum(s(w), 1e-9)


class Summary:
    """Collects the per-picture summary of one bitstream."""

    def __init__(self, cell: int = 8):
        if REGION % cell:
            raise ValueError(f'cell must divide {REGION}')
        self.k = REGION // cell
        self.frame: List[int] = []
        self.intra: List[int] = []
        self.stats: List[np.ndarray] = []
        self.maps: List[np.ndarray] = []

    def add(self, fr, arr: Dict[str, np.ndarray], intra: bool):
        """fr: codec_features Frame; arr: its rasterized grid (extra=True)."""
        has = np.isfinite(arr['mv_x']) & np.isfinite(arr['mv_y'])
        vx, vy = -np.where(has, arr['mv_x'], 0.0), -np.where(has, arr['mv_y'], 0.0)
        mag = np.hypot(vx, vy)
        s = []
        for c in STAT_CHANNELS:
            v = mag[has] if c == 'mv_mag' else arr[c].ravel()
            s += [v.mean(), v.std(), np.percentile(v, 95)] if v.size else [0.0, 0.0, 0.0]
        cu = fr.tables['cu']
        x, y = np.asarray(cu['x'], np.int64), np.asarray(cu['y'], np.int64)
        w, h = np.asarray(cu['w'], np.int64), np.asarray(cu['h'], np.int64)
        inside = (np.minimum(x + w, fr.width) - np.maximum(x, 0)).clip(0) * (np.minimum(y + h, fr.height) - np.maximum(y, 0)).clip(0)
        b = np.clip(np.rint(np.log2(w * h)).astype(int), AREA_LOG2[0], AREA_LOG2[-1]) - AREA_LOG2[0]
        s += list(np.bincount(b, weights=inside, minlength=len(AREA_LOG2)) / (fr.width * fr.height))
        if has.any():
            mx, my, mm = vx[has].mean(), vy[has].mean(), mag[has].mean()
            s += [mx, my, np.hypot(mx, my) / mm if mm > 0 else 0.0, (mag > 0.5).mean(), (vy < -0.25).mean()]
        else:
            s += [0.0] * 5
        s.append(fr.coded_bytes * 8.0 / (fr.width * fr.height))

        maps = []
        for c in MAP_CHANNELS:
            if c in ('mv_x', 'mv_y'):
                m = _pool(vx if c == 'mv_x' else vy, self.k, np.where(has, arr['mv_frac'], 0.0))
            else:
                m = _pool(arr[c], self.k, total=c == 'cu_bits')
            maps.append(_quantise(c, m))
        self.frame.append(fr.display_index)
        self.intra.append(int(intra))
        self.stats.append(np.asarray(s, np.float32))
        self.maps.append(np.stack(maps))

    def save(self, path, run_id: str):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f'{path.name}.{run_id}.part')
        with open(tmp, 'wb') as fh:
            np.savez_compressed(fh, run_id=run_id, frame=np.asarray(self.frame, np.int32),
                                intra=np.asarray(self.intra, np.uint8), stats=np.stack(self.stats),
                                maps=np.stack(self.maps), stat_names=np.asarray(STAT_NAMES),
                                map_channels=np.asarray(MAP_CHANNELS), region=REGION)
        os.replace(tmp, path)               # a stopped run never leaves half a file under the final name


def path_of(features_root, profile: str, out_rel_path: str) -> Path:
    return Path(features_root) / profile / 'sequences' / f'{out_rel_path}.npz'


def load(features_root, profile: str, out_rel_path: str, run_id: Optional[str] = None) -> Dict[str, np.ndarray]:
    """The summary of one bitstream. run_id (from the window rows): refuse a file of another extraction."""
    p = path_of(features_root, profile, out_rel_path)
    if not p.exists():
        raise FileNotFoundError(f'{p} is missing; run notebook 05 part A again')
    with np.load(p) as z:
        d = {k: z[k] for k in z.files}
    if run_id is not None and str(d['run_id']) != str(run_id):
        raise ValueError(f'{p} is from another extraction than the window table; run notebook 05 part A again')
    if list(d['stat_names']) != STAT_NAMES or list(d['map_channels']) != MAP_CHANNELS:
        raise ValueError(f'{p} was written by another version of the code; extract it again')
    return d
