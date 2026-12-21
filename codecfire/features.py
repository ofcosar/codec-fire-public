"""Window features from encoded bitstreams (compressed domain only).

A bitstream written by codecfire.encode is parsed with codec_features (patched reference decoder), each
displayed picture is put on the shared 8x8 grid, and the pictures are grouped into fixed-length windows
(default 1 s, non-overlapping). Every window becomes one row of hand-made statistics that the classical
classifiers (Bayes, SVM, MLP) take as input.

Design choices (see docs/features.md):
  * Only channels that all four codecs provide are used, so every encoder gets the same feature columns.
  * `qp` is left out by default: in fixed-QP mode it is almost constant inside a bitstream and between
    encoders it is on different scales, so it mostly tells the classifier which level or codec it sees.
  * Intra pictures (one per second) are left out of the statistics: every cell is intra there, so they
    carry no motion information and would dilute the inter-picture statistics.
  * Windows are defined on display frame numbers of the normalised clip, which are the same for every
    encoder and level, so the same window id refers to the same pictures everywhere (needed for paired
    tests such as McNemar).
  * Fire and smoke are local, so besides frame-wide means the statistics include the 95th percentile
    over cells, which reacts to a small region that behaves differently.

The frames are processed one at a time (streaming), so memory does not grow with clip length.
"""

from __future__ import annotations

import csv
import resource
import time
import uuid
from fractions import Fraction
from pathlib import Path
from typing import Callable, Dict, Iterable, Iterator, List, Optional

import numpy as np

from . import sequences as S

# grid channels used for the window features; all four parsers provide them
CHANNELS = ['blk_log2', 'frac_intra', 'frac_inter', 'frac_skip', 'mv_frac', 'mv_mag', 'coded_frac',
            'cu_bits', 'res_bits', 'n_coeff', 'sum_abs']
OPTIONAL_CHANNELS = ['qp']

# per channel: frame-wide mean and 95th percentile (over cells) of the per-cell temporal mean,
# the same two of the per-cell temporal std, and of the mean absolute frame-to-frame change
CHANNEL_STATS = ['mean', 'p95', 'tstd_mean', 'tstd_p95', 'tdiff_mean', 'tdiff_p95']

# motion and rate statistics of the whole window
WINDOW_STATS = [
    'mv_vy_mean',        # mean vertical motion of the content, cells that carry a vector (px/frame, + = down in the picture)
    'mv_coherence',      # |mean motion vector| / mean |motion vector| (1 = everything moves the same way)
    'mv_moving_frac',    # fraction of cells with |motion| > 0.5 px/frame (temporal mean)
    'mv_up_frac',        # fraction of cells moving upwards (temporal mean of vy < -0.25 px/frame)
    'bpp_mean',          # coded bits per luma sample of the inter pictures
    'bpp_cv',            # their coefficient of variation inside the window
]

ID_FIELDS = ['profile', 'dataset', 'clip_id', 'rel_path', 'encoder', 'codec', 'level', 'out_rel_path',
             'win', 'frame_start', 'frame_end', 'n_frames', 'n_inter', 'run_id']


def feature_names(channels=CHANNELS) -> List[str]:
    return [f'{c}__{s}' for c in channels for s in CHANNEL_STATS] + WINDOW_STATS


def is_intra(frame_type: str) -> bool:
    return 'P' not in frame_type and 'B' not in frame_type


def _frame_channels(arr: Dict[str, np.ndarray], channels) -> Dict[str, np.ndarray]:
    out = {'mv_x': arr['mv_x'], 'mv_y': arr['mv_y']}
    for c in channels:
        if c == 'mv_mag':
            out[c] = np.hypot(arr['mv_x'], arr['mv_y'])           # NaN where no vector
        else:
            out[c] = arr[c]
    return out


def window_features(frames: List[Dict[str, np.ndarray]], bpp: List[float], channels=CHANNELS) -> Dict[str, float]:
    """Statistics of one window. `frames`: rasterized inter pictures (dict channel -> (rows, cols)), in display
    order; `bpp`: coded bits per luma sample of the same pictures."""
    f: Dict[str, float] = {}
    for c in channels:
        x = np.stack([fr[c] for fr in frames]).astype(np.float64)      # (T, rows, cols)
        with np.errstate(invalid='ignore'), _quiet():
            m = np.nanmean(x, axis=0)
            s = np.nanstd(x, axis=0)
            d = np.nanmean(np.abs(np.diff(x, axis=0)), axis=0) if len(x) > 1 else np.zeros_like(m)
        for name, v in (('mean', m), ('tstd', s), ('tdiff', d)):
            v = v[np.isfinite(v)]
            mean = float(v.mean()) if v.size else 0.0
            p95 = float(np.percentile(v, 95)) if v.size else 0.0
            if name == 'mean':
                f[f'{c}__mean'], f[f'{c}__p95'] = mean, p95
            else:
                f[f'{c}__{name}_mean'], f[f'{c}__{name}_p95'] = mean, p95

    # the parsers' vectors point from a block back to its match in the past, i.e. minus the motion of the content
    vx = -np.stack([fr['mv_x'] for fr in frames]).astype(np.float64)
    vy = -np.stack([fr['mv_y'] for fr in frames]).astype(np.float64)
    with np.errstate(invalid='ignore'), _quiet():
        mvx, mvy = np.nanmean(vx, axis=0), np.nanmean(vy, axis=0)       # per-cell temporal mean
    ok = np.isfinite(mvx) & np.isfinite(mvy)
    n_cells = mvx.size
    if ok.any():
        ax, ay = mvx[ok], mvy[ok]
        mag = np.hypot(ax, ay)
        f['mv_vy_mean'] = float(ay.mean())
        f['mv_coherence'] = float(np.hypot(ax.mean(), ay.mean()) / mag.mean()) if mag.mean() > 0 else 0.0
        f['mv_moving_frac'] = float((mag > 0.5).sum() / n_cells)
        f['mv_up_frac'] = float((ay < -0.25).sum() / n_cells)
    else:
        f.update(mv_vy_mean=0.0, mv_coherence=0.0, mv_moving_frac=0.0, mv_up_frac=0.0)
    b = np.asarray(bpp, dtype=np.float64)
    f['bpp_mean'] = float(b.mean())
    f['bpp_cv'] = float(b.std() / b.mean()) if b.mean() > 0 else 0.0
    return f


class _quiet:
    """Silence numpy's 'mean of empty slice' warnings (all-NaN cells are expected: no motion vector)."""

    def __enter__(self):
        import warnings
        self._w = warnings.catch_warnings()
        self._w.__enter__()
        warnings.simplefilter('ignore', category=RuntimeWarning)

    def __exit__(self, *a):
        return self._w.__exit__(*a)


def windows_of_stream(frames: Iterable, fps, window_s: float = 1.0, hop_s: Optional[float] = None,
                      channels=CHANNELS, cell: int = 8,
                      min_inter: int = 2, on_frame: Optional[Callable] = None) -> Iterator[Dict[str, float]]:
    """Yield one feature dict per window from an iterator of codec_features Frame objects (display order).

    Frames outside every window are parsed (the decoder has to) but not rasterized, so a hop larger than
    the window makes extraction cheaper. Windows with fewer than `min_inter` inter pictures are skipped.
    on_frame(frame, grid, intra) is called for every picture that lies in a window, intra pictures included.
    """
    from codec_features.grid import rasterize

    fps = float(Fraction(str(fps)))
    win = max(2, int(round(window_s * fps)))
    hop = max(1, int(round((hop_s or window_s) * fps)))
    if hop < win:
        raise ValueError('overlapping windows (hop < window) are not supported')
    need = [c for c in channels if c != 'mv_mag'] + ['mv_x', 'mv_y']
    k, cur, cur_bpp, last = None, [], [], -1

    def finish():
        # a window counts only if all its pictures were seen (the clip did not end inside it)
        if k is not None and len(cur) >= min_inter and last == k * hop + win - 1:
            return _row(k, k * hop, win, len(cur), cur, cur_bpp, channels)
        return None

    for fr in frames:
        i = fr.display_index
        k_i, off = divmod(i, hop)
        if off >= win:                      # between windows: parsed, not rasterized
            continue
        if k_i != k:
            row = finish()
            if row is not None:
                yield row
            k, cur, cur_bpp = k_i, [], []
        last = i
        intra = is_intra(fr.frame_type)
        if intra and on_frame is None:
            continue
        arr = rasterize(fr, cell=cell, extra=True)
        if on_frame is not None:
            on_frame(fr, arr, intra)
        if intra:
            continue
        cur.append(_frame_channels({c: arr[c] for c in need}, channels))
        cur_bpp.append(fr.coded_bytes * 8.0 / (fr.width * fr.height))
    row = finish()
    if row is not None:
        yield row


def _row(k, start, win, n_inter, frames, bpp, channels):
    r = {'win': k, 'frame_start': start, 'frame_end': start + win, 'n_frames': win, 'n_inter': n_inter}
    r.update(window_features(frames, bpp, channels))
    return r


# ---------------------------------------------------------------- batch driver (used by notebook 05)

# cpu_s leaves out summary_s, the CPU time of the per-picture summary (codecfire.sequences).
# encoded_utc: finished_utc of the encode log row that was parsed. run_id: links a log row to its window rows.
LOG_FIELDS = ['profile', 'dataset', 'encoder', 'level', 'out_rel_path', 'frames', 'windows', 'parse_s', 'cpu_s',
              'summary_s', 'window_s', 'hop_s', 'encoded_utc', 'run_id', 'error', 'finished_utc']


def _append(path: Path, fields, rows: List[dict]):
    new = not path.exists() or path.stat().st_size == 0
    if not new:
        with open(path, newline='') as fh:
            fields = next(csv.reader(fh), None) or fields
    with open(path, 'a', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction='ignore')
        if new:
            w.writeheader()
        w.writerows(rows)


def windows_path(features_root, profile, encoder, level) -> Path:
    return Path(features_root) / profile / f'windows__{encoder}__{level}.csv'


def read_feature_log(features_root, profile) -> Dict[str, dict]:
    """{out_rel_path: its last successful row of feature_log.csv}."""
    flog = Path(features_root) / profile / 'feature_log.csv'
    if not flog.exists():
        return {}
    with open(flog, newline='') as fh:
        return {x['out_rel_path']: x for x in csv.DictReader(fh) if not x.get('error')}


def _up_to_date(done: Optional[dict], r: dict, window_s: float, hop_s: float) -> bool:
    """Were the logged windows made from this very encode, with the same window length and hop?"""
    return (done is not None and float(done['window_s']) == float(window_s) and float(done['hop_s']) == float(hop_s)
            and done.get('encoded_utc', '') == _text(r.get('finished_utc')))


def _text(v) -> str:
    return '' if v is None or v != v else str(v)          # v != v: NaN from pandas


def load_windows(features_root, profile, encode_log_rows: Optional[List[dict]] = None):
    """Window rows of all encoders and levels as one table, without leftovers.

    The window files are only appended to, so they can also hold rows of an interrupted run, of an older encode or
    of another hop. Only the rows written by the last successful extraction of each bitstream are returned.
    encode_log_rows: if given, only bitstreams listed there.
    """
    import pandas as pd

    done = read_feature_log(features_root, profile)
    if encode_log_rows is not None:
        wanted = {r['out_rel_path'] for r in encode_log_rows}
        done = {k: v for k, v in done.items() if k in wanted}
    settings = {(float(v['window_s']), float(v['hop_s'])) for v in done.values()}
    if len(settings) > 1:
        raise ValueError(f'windows were made with different (window_s, hop_s): {sorted(settings)}; run notebook 05 '
                         'part A for all bitstreams with one setting')
    files = sorted((Path(features_root) / profile).glob('windows__*.csv'))
    if not files:
        raise FileNotFoundError(f'no window files in {Path(features_root) / profile}; run notebook 05 part A')
    w = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    run = w['out_rel_path'].map({k: v['run_id'] for k, v in done.items()})
    return w[run.notna() & (w['run_id'] == run)].reset_index(drop=True)


def _cpu_s() -> float:
    """CPU seconds of this process and its finished child processes (the dump tools)."""
    a, b = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    return a.ru_utime + a.ru_stime + b.ru_utime + b.ru_stime


def _extract_one(r: dict, encoded_root, window_s, hop_s, channels, cell, features_root=None, run_id=''):
    """Windows of one bitstream: (rows, error, wall seconds, CPU seconds, CPU seconds of the summary).
    With features_root, the per-picture summary is written there too. Runs in a worker process when
    workers > 1. Wall time then includes waiting for a shared core and for Drive; CPU time does not."""
    from codec_features import get_parser

    path = Path(encoded_root) / r['profile'] / r['out_rel_path']
    t0, c0 = time.time(), _cpu_s()
    rows, err, seen, extra_cpu = [], '', 0, 0.0
    summary = S.Summary(cell) if features_root is not None else None

    def on_frame(*a):
        nonlocal extra_cpu
        c = time.process_time()
        summary.add(*a)
        extra_cpu += time.process_time() - c

    def counted(frames):
        nonlocal seen
        for fr in frames:
            seen += 1
            yield fr

    try:
        parser = get_parser(r['encoder'])
        for w in windows_of_stream(counted(parser.frames(str(path))), r['fps'], window_s, hop_s, channels, cell,
                                   on_frame=on_frame if summary else None):
            rows.append({**{k: r[k] for k in ID_FIELDS if k in r}, **w})
        if _text(r.get('frames')) and seen != int(r['frames']):
            raise RuntimeError(f'parsed {seen} pictures, the encode log says {int(r["frames"])}')
        if summary and rows:
            c = time.process_time()
            summary.save(S.path_of(features_root, r['profile'], r['out_rel_path']), run_id)
            extra_cpu += time.process_time() - c
    except Exception as ex:      # keep going; the bitstream is retried on the next run
        err = f'{type(ex).__name__}: {ex}'[:500]
        rows = []
    return rows, err, round(time.time() - t0, 2), round(_cpu_s() - c0 - extra_cpu, 2), round(extra_cpu, 2)


def extract_all(encode_log_rows: List[dict], encoded_root, features_root, window_s: float = 1.0,
                hop_s: Optional[float] = None, channels=CHANNELS, cell: int = 8, workers: int = 1,
                log=print, sequences: bool = True) -> dict:
    """Extract window features for every bitstream in the encode log rows. Resumable: bitstreams already in
    features/<profile>/feature_log.csv (without error) are skipped, unless they were encoded again since or were
    parsed with another window length or hop; those are extracted again (read the result with `load_windows`). `workers` > 1 parses that many bitstreams
    at once (the dump tools are single-threaded; Colab has 2 cores).

    Output: features/<profile>/windows__<encoder>__<level>.csv (one row per window) and feature_log.csv
    (one row per bitstream, with the parse time for the parse-cost experiment).
    sequences=True also writes the per-picture summary of every bitstream (codecfire.sequences), from the same
    parse; a bitstream with windows whose summary is missing is parsed again.
    """
    stats = {'done': 0, 'skipped': 0, 'failed': 0, 'windows': 0}
    done: Dict[str, dict] = {}
    names = feature_names(channels)
    todo = []
    for r in encode_log_rows:
        prof = r['profile']
        if prof not in done:
            done[prof] = read_feature_log(features_root, prof)
        d = done[prof].get(r['out_rel_path'])
        if _up_to_date(d, r, window_s, hop_s or window_s) and not (
                sequences and int(d['windows']) and not S.path_of(features_root, prof, r['out_rel_path']).exists()):
            stats['skipped'] += 1
        else:
            todo.append(r)

    def args(r, run_id):
        return (r, str(encoded_root), window_s, hop_s, channels, cell, str(features_root) if sequences else None, run_id)

    def record(r, run_id, rows, err, dt, cpu, summary_s):
        prof = r['profile']
        rows = [{**w, 'run_id': run_id} for w in rows]
        flog = Path(features_root) / prof / 'feature_log.csv'
        flog.parent.mkdir(parents=True, exist_ok=True)
        if rows:
            _append(windows_path(features_root, prof, r['encoder'], r['level']), ID_FIELDS + names, rows)
        _append(flog, LOG_FIELDS, [{'profile': prof, 'dataset': r['dataset'], 'encoder': r['encoder'],
                                    'level': r['level'], 'out_rel_path': r['out_rel_path'],
                                    'frames': r.get('frames', ''), 'windows': len(rows), 'parse_s': dt, 'cpu_s': cpu,
                                    'summary_s': summary_s,
                                    'window_s': window_s, 'hop_s': hop_s or window_s,
                                    'encoded_utc': _text(r.get('finished_utc')), 'run_id': run_id, 'error': err,
                                    'finished_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}])
        if err:
            stats['failed'] += 1
            log(f'  FAILED {r["out_rel_path"]}: {err}')
        else:
            stats['done'] += 1
            stats['windows'] += len(rows)
            log(f'  {r["out_rel_path"]}: {len(rows)} windows, {dt} s')

    ids = [uuid.uuid4().hex[:12] for _ in todo]
    if workers <= 1:
        for r, run_id in zip(todo, ids):
            record(r, run_id, *_extract_one(*args(r, run_id)))
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_extract_one, *args(r, run_id)): (r, run_id) for r, run_id in zip(todo, ids)}
            for fu in as_completed(futs):      # tables are written by this process only, so no file races
                record(*futs[fu], *fu.result())
    return stats
