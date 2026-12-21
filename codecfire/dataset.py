"""Labelled window dataset, leakage-free grouped folds and leakage checks.

The rules (docs/dataset_split.md):

1. **Targets.** Two binary tasks, `fire` (visible flame) and `smoke`. A clip gets 1, 0 or "unknown" for each task
   from its dataset's own labels (LABEL_RULES). Unknown clips are left out of that task instead of guessing.
2. **Groups.** Every source video is one group, and videos known to show the same place are one group (`source_group`). FLAME 2 clips are cut from 7 long drone videos, so all clips of one
   video share a group. All encodes and levels of a source share its group automatically (the group is a property
   of the source, not of the bitstream).
3. **Near-duplicates.** Clips whose thumbnails nearly match (`near_duplicates`) are merged into one group, also
   across datasets (MIVIA Fire includes web videos that may also be in other sets).
4. **Folds.** Assigned once per task to groups (StratifiedGroupKFold on the clip table), then reused for every
   encoder, level and classifier, so predictions are paired. Hyper-parameters and feature scaling are fitted
   inside the training folds only (see codecfire.baseline).
5. **Checks.** `check_folds` fails if any group, source clip or near-duplicate pair falls in two folds, or if the
   fold of a window differs between encoders.
"""

from __future__ import annotations

import json
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

TASKS = ('fire', 'smoke', 'densesmoke')
NA = np.nan


def _yn(v):
    return {'Y': 1.0, 'N': 0.0}.get(str(v).strip().upper(), NA)


def targets(dataset: str, label: str, subset: str = '') -> Dict[str, float]:
    """fire / smoke / densesmoke target of one clip (1, 0 or NaN = unknown) from its dataset's own labels.

    The datasets label different things, so only what a label actually says is used:
      firesense    flame/positive: fire 1        flame/negative: fire 0      (smoke not labelled)
                   smoke/positive: smoke 1       smoke/negative: smoke 0     (fire not labelled)
      kmu          flame: fire 1                 smoke, wildfire_smoke: smoke 1
                   fire_like (negatives): fire 0 and smoke 0 ("smoke or flame-like moving objects")
      mivia_fire   positive: fire 1, negative: fire 0 (smoke not used: some negatives contain smoke)
      mivia_smoke  positive: smoke 1, negative: smoke 0 (fire not labelled)
      flame2_clips label 'FS' with F, S in Y/N (YY, YN, NN); pre-burn clips are NN.
                   FLAME 2 marks S = Y only when smoke fills at least half of the frame (docs/flame2_labels.md, V1),
                   so YN can still show smoke. `smoke` (any visible smoke, as in the other datasets) is therefore
                   1 for YY, 0 for NN and unknown for YN. The FLAME 2 definition itself is the separate task
                   `densesmoke` (Y against N), which no other dataset labels.
    """
    ds, lab, sub = dataset.lower(), str(label).strip(), str(subset).strip().lower()
    pos = lab.lower() == 'positive'
    neg = lab.lower() == 'negative'
    t = {'fire': NA, 'smoke': NA, 'densesmoke': NA}
    if ds == 'firesense':
        key = 'fire' if sub in ('flame', 'fire') else 'smoke' if sub == 'smoke' else None
        if key and (pos or neg):
            t[key] = 1.0 if pos else 0.0
    elif ds == 'kmu':
        if sub == 'flame':
            t['fire'] = 1.0
        elif sub in ('smoke', 'wildfire_smoke'):
            t['smoke'] = 1.0
        elif sub == 'fire_like':
            t['fire'] = t['smoke'] = 0.0
    elif ds == 'mivia_fire':
        if pos or neg:
            t['fire'] = 1.0 if pos else 0.0
    elif ds == 'mivia_smoke':
        if pos or neg:
            t['smoke'] = 1.0 if pos else 0.0
    elif ds.startswith('flame2'):
        if len(lab) == 2:
            t['fire'], t['densesmoke'] = _yn(lab[0]), _yn(lab[1])
            t['smoke'] = NA if lab.upper() == 'YN' else t['densesmoke']
    return t


# KMU clips that show the same place (looked at on 2026-12-21): name prefix -> scene
KMU_SCENES = [('flame/outdoor_', 'outdoor_yard'),               # 15 clips, one yard, all filmed on 2011-12-28
              ('flame/indoor_night_20m_', 'indoor_hall'),
              ('flame/flame3.', 'indoor_lab'), ('flame/flame5.', 'indoor_lab'),
              ('smoke/indoor_', 'indoor_office')]
MIVIA_SMOKE_GROUPS = 'camera'       # 'camera': one group; 'day': one group per recording day (see source_group)


def source_group(dataset: str, rel_path: str, manifest_row: Optional[dict] = None,
                 mivia_smoke: Optional[str] = None) -> str:
    """Group id of a source clip before near-duplicate merging: one group per recorded video or known scene.

    MIVIA Smoke is 149 consecutive segments (mostly 15 min) recorded on 5 days in July 2012; every file name starts with '3_',
    so they are taken to come from one camera. By default they are one group. mivia_smoke='day' makes 5 groups
    instead: the same camera view is then in training and test, which must be said with the results.
    """
    m = manifest_row or {}
    name = str(rel_path).rsplit('/', 1)[-1]
    if dataset == 'mivia_smoke':
        by = mivia_smoke or MIVIA_SMOKE_GROUPS
        if by not in ('camera', 'day'):
            raise ValueError(f"mivia_smoke groups must be 'camera' or 'day', not {by!r}")
        parts = name.split('_')                     # 3_2012-07-24_12-31-18.avi
        return f'mivia_smoke/camera{parts[0]}' + (f'/{parts[1]}' if by == 'day' else '')
    if dataset == 'kmu':
        for prefix, scene in KMU_SCENES:
            if str(rel_path).startswith(prefix):
                return f'kmu/{scene}'
    if dataset.startswith('flame2') and str(m.get('video', '')).strip():
        return f'flame2/video{m["video"]}'          # clips cut from one drone video share it
    return f'{dataset}/{rel_path}'


# ---------------------------------------------------------------- clip table

def clip_table(encode_log: pd.DataFrame, manifests: Dict[str, pd.DataFrame],
               mivia_smoke: Optional[str] = None) -> pd.DataFrame:
    """One row per source clip (dataset, rel_path) that has at least one bitstream, with targets and group."""
    clips = encode_log[['dataset', 'clip_id', 'rel_path', 'label', 'subset']].drop_duplicates(['dataset', 'rel_path'])
    rows = []
    for r in clips.to_dict('records'):
        man = manifests.get(r['dataset'])
        mrow = None
        if man is not None:
            hit = man[man['rel_path'] == r['rel_path']]
            mrow = hit.iloc[0].to_dict() if len(hit) else None
        t = targets(r['dataset'], r['label'], r.get('subset', '') or '')
        rows.append({**r, **t, 'source_group': source_group(r['dataset'], r['rel_path'], mrow, mivia_smoke),
                     **_source_ref(r, mrow)})
    df = pd.DataFrame(rows)
    df['group'] = df['source_group']
    return df


def _source_ref(r, mrow):
    """Where the source pictures are (for the near-duplicate check): video path and frame range."""
    m = mrow or {}
    return {'src_dataset': m.get('src_dataset') or r['dataset'],
            'src_rel_path': m.get('src_rel_path') or r['rel_path'],
            'start_frame': m.get('start_frame', ''), 'end_frame': m.get('end_frame', ''),
            'src_fps': m.get('fps', ''), 'duration_s': m.get('duration_s', '')}


# ---------------------------------------------------------------- near-duplicate check

def thumbnails(path, ffmpeg='ffmpeg', n: int = 16, size=(32, 18), start_s: float = 0.0,
               duration_s: Optional[float] = None, ffprobe: str = 'ffprobe') -> np.ndarray:
    """n grey thumbnails (n, h*w) spread evenly over the clip, each z-normalised (zero mean, unit norm)."""
    w, h = size
    if not duration_s:
        r = subprocess.run([str(ffprobe), '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0',
                            str(path)], capture_output=True, text=True)
        try:
            duration_s = float(r.stdout.strip())
        except ValueError:
            duration_s = 10.0
    rate = max(n / float(duration_s), 1e-3)
    cmd = [str(ffmpeg), '-nostdin', '-v', 'error', '-ss', f'{start_s:.3f}', '-t', f'{float(duration_s):.3f}',
           '-i', str(path), '-vf', f'fps={rate:.6f},scale={w}:{h}:flags=area,format=gray',
           '-frames:v', str(n), '-f', 'rawvideo', '-']
    out = subprocess.run(cmd, capture_output=True).stdout
    a = np.frombuffer(out, dtype=np.uint8)
    k = a.size // (w * h)
    if k == 0:
        raise RuntimeError(f'no thumbnails from {path}')
    a = a[: k * w * h].reshape(k, w * h).astype(np.float64)
    a -= a.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(a, axis=1, keepdims=True)
    return a / np.where(norm > 0, norm, 1.0)


def clip_thumbnails(clips: pd.DataFrame, raw_root, ffmpeg='ffmpeg', ffprobe='ffprobe', n: int = 16, log=print,
                    cache_path=None) -> Dict[str, np.ndarray]:
    """Thumbnails of every source clip, over its whole length (not only the encoded part).
    cache_path: .npz file that keeps them, since decoding all sources takes long and every re-run needs them."""
    out, cache = {}, {}
    if cache_path and Path(cache_path).exists():
        with np.load(cache_path) as z:
            cache = {k: z[k] for k in z.files if len(z[k]) <= n}
    for r in clips.to_dict('records'):
        key = f'{r["dataset"]}/{r["rel_path"]}'
        if key in cache:
            out[key] = cache[key]
            continue
        src = Path(raw_root) / r['src_dataset'] / r['src_rel_path']
        start, dur = 0.0, (float(r['duration_s']) if str(r.get('duration_s', '')).strip() else None)
        if str(r.get('start_frame', '')).strip() not in ('', 'nan', 'None'):
            fps = float(Fraction(str(r['src_fps']))) if str(r.get('src_fps', '')).strip() else 30.0
            start = int(float(r['start_frame'])) / fps
            dur = (int(float(r['end_frame'])) - int(float(r['start_frame']))) / fps
        try:
            out[key] = thumbnails(src, ffmpeg, n, start_s=start, duration_s=dur, ffprobe=ffprobe)
        except Exception as ex:
            log(f'  thumbnails failed for {key}: {ex}')
    if cache_path and set(out) - set(cache):
        with open(cache_path, 'wb') as fh:
            np.savez(fh, **{**cache, **out})
    return out


def near_duplicates(thumbs: Dict[str, np.ndarray], threshold: float = 0.95) -> pd.DataFrame:
    """Pairs of clips whose most similar thumbnails correlate at >= threshold (max over thumbnail pairs).

    Correlation of z-normalised 32x18 grey thumbnails: 1 = the same picture up to brightness and contrast.
    Static cameras filming the same place give values close to 1 even on different days, which is exactly
    the kind of overlap that must not straddle train and test.
    """
    keys = list(thumbs)
    if len(keys) < 2:
        return pd.DataFrame(columns=['a', 'b', 'similarity'])
    T = max(len(v) for v in thumbs.values())
    # every clip gets T thumbnails (short clips repeat theirs), so the max over pairs is one reshape
    X = np.stack([np.resize(thumbs[k], (T, thumbs[k].shape[1])) for k in keys])       # (n, T, d)
    n = len(keys)
    S = X.reshape(n * T, -1) @ X.reshape(n * T, -1).T
    best = S.reshape(n, T, n, T).max(axis=(1, 3))
    out = [{'a': keys[i], 'b': keys[j], 'similarity': round(float(best[i, j]), 4)}
           for i in range(n) for j in range(i + 1, n) if best[i, j] >= threshold]
    return pd.DataFrame(out, columns=['a', 'b', 'similarity']).sort_values('similarity', ascending=False)


def mivia_day_pairs(pairs: pd.DataFrame) -> pd.Series:
    """True for near-duplicate pairs inside MIVIA Smoke. With mivia_smoke='day' they are expected (one camera)
    and must be dropped before merge_groups, otherwise they would join the days again."""
    return pairs['a'].str.startswith('mivia_smoke/') & pairs['b'].str.startswith('mivia_smoke/')


def merge_groups(clips: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """Union-find: clips of a near-duplicate pair end up in one group (named after its first member)."""
    parent = {g: g for g in clips['source_group']}

    def find(g):
        while parent[g] != g:
            parent[g] = parent[parent[g]]
            g = parent[g]
        return g

    key_to_group = dict(zip(clips['dataset'] + '/' + clips['rel_path'], clips['source_group']))
    for a, b in zip(pairs.get('a', []), pairs.get('b', [])):
        if a in key_to_group and b in key_to_group:
            ga, gb = find(key_to_group[a]), find(key_to_group[b])
            if ga != gb:
                parent[max(ga, gb)] = min(ga, gb)
    clips = clips.copy()
    clips['group'] = [find(g) for g in clips['source_group']]
    return clips


# ---------------------------------------------------------------- folds

def make_folds(clips: pd.DataFrame, task: str, k: int = 5, seed: int = 0) -> Dict[str, int]:
    """{group: fold} for one task, stratified by label and grouped (no group in two folds).

    Only clips with a known target take part. A group with clips of both labels (a FLAME 2 video) counts with
    its clips' labels, so the folds stay roughly balanced. k is lowered to the number of groups of the rarer
    class when there are fewer.
    """
    from sklearn.model_selection import StratifiedGroupKFold

    c = clips[clips[task].notna()].reset_index(drop=True)
    y = c[task].astype(int).to_numpy()
    groups = c['group'].to_numpy()
    n_min = min(c[c[task] == v]['group'].nunique() for v in (0, 1)) if len(set(y)) == 2 else 0
    k = min(k, n_min) if n_min else 0
    if k < 2:
        raise ValueError(f'task {task}: need at least 2 groups of each class, have {n_min}')
    folds = {}
    for f, (_, te) in enumerate(StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
                                .split(np.zeros(len(y)), y, groups)):
        for g in set(groups[te]):
            folds[g] = f
    return folds


def save_folds(path, folds_by_task: Dict[str, Dict[str, int]], clips: pd.DataFrame, meta: dict):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps({'meta': meta, 'folds': folds_by_task,
                                      'clip_group': dict(zip(clips['dataset'] + '/' + clips['rel_path'],
                                                             clips['group']))}, indent=1))


def load_folds(path) -> dict:
    return json.loads(Path(path).read_text())


# ---------------------------------------------------------------- windows

def label_windows(windows: pd.DataFrame, clips: pd.DataFrame, folds_by_task: Dict[str, Dict[str, int]]) -> pd.DataFrame:
    """Attach targets, group and per-task fold to window rows (from codecfire.features)."""
    cols = ['dataset', 'rel_path', *[t for t in TASKS if t in clips], 'group', 'source_group']
    w = windows.merge(clips[cols], on=['dataset', 'rel_path'], how='left', validate='many_to_one')
    if w['group'].isna().any():
        missing = w[w['group'].isna()][['dataset', 'rel_path']].drop_duplicates()
        raise ValueError(f'{len(missing)} clips with windows are not in the clip table, e.g. {missing.iloc[0].tolist()}')
    for task, folds in folds_by_task.items():
        w[f'fold_{task}'] = w['group'].map(folds).astype('float')       # NaN: not in this task
        w.loc[w[task].isna(), f'fold_{task}'] = np.nan
    w['window_id'] = w['dataset'] + '/' + w['rel_path'] + '#' + w['win'].astype(int).astype(str)
    return w


def check_folds(windows: pd.DataFrame, clips: pd.DataFrame, folds_by_task: Dict[str, Dict[str, int]],
                pairs: Optional[pd.DataFrame] = None) -> List[str]:
    """Leakage checks. Returns a list of problems (empty = all checks passed)."""
    problems = []
    for task, folds in folds_by_task.items():
        fc = f'fold_{task}'
        c = clips[clips[task].notna()]
        # 1. every group of the task has exactly one fold (a dict cannot hold two, so check coverage)
        missing = set(c['group']) - set(folds)
        if missing:
            problems.append(f'{task}: {len(missing)} groups without a fold')
        # 2. a source clip never appears in two folds (over all encoders and levels)
        if fc in windows:
            per_clip = windows.dropna(subset=[fc]).groupby(['dataset', 'rel_path'])[fc].nunique()
            bad = per_clip[per_clip > 1]
            if len(bad):
                problems.append(f'{task}: {len(bad)} clips in more than one fold')
            # 3. the same window has the same fold for every encoder and level
            per_win = windows.dropna(subset=[fc]).groupby('window_id')[fc].nunique()
            if (per_win > 1).any():
                problems.append(f'{task}: {(per_win > 1).sum()} windows change fold between encoders')
            # 4. a group never appears in two folds
            per_group = windows.dropna(subset=[fc]).groupby('group')[fc].nunique()
            if (per_group > 1).any():
                problems.append(f'{task}: {(per_group > 1).sum()} groups in more than one fold')
        # 5. near-duplicate pairs are in the same fold
        if pairs is not None and len(pairs):
            g = dict(zip(clips['dataset'] + '/' + clips['rel_path'], clips['group']))
            for a, b in zip(pairs['a'], pairs['b']):
                fa, fb = folds.get(g.get(a)), folds.get(g.get(b))
                if fa is not None and fb is not None and fa != fb:
                    problems.append(f'{task}: near-duplicates {a} and {b} are in folds {fa} and {fb}')
    return problems


def fold_warnings(windows: pd.DataFrame, tasks: Iterable[str]) -> List[str]:
    """Folds whose test part lacks a class. Not leakage: scores are computed over all folds together."""
    out = []
    for task in tasks:
        w = windows.dropna(subset=[f'fold_{task}'])
        counts = w.groupby([f'fold_{task}', task]).size().unstack(fill_value=0).reindex(columns=[0.0, 1.0], fill_value=0)
        out += [f'{task}: fold {int(f)} has no windows of class {int(c)}'
                for f, row in counts.iterrows() for c in row.index[row == 0]]
    return out


def mixed_cuts(encode_log: pd.DataFrame) -> pd.DataFrame:
    """Bitstreams whose length limit (max_seconds) differs from the usual one of their dataset, e.g. 5 s smoke-test
    encodes left in the log. Clips too short to be cut by either limit are fine and not listed."""
    log = encode_log.assign(limit=pd.to_numeric(encode_log['max_seconds'], errors='coerce').fillna(np.inf))
    usual = log.groupby('dataset')['limit'].transform(lambda s: s.mode().max())
    seconds = (log['frames'].astype(float) + 1) / log['fps'].map(lambda f: float(Fraction(str(f))))
    return encode_log[(log['limit'] != usual) & (seconds >= np.minimum(log['limit'], usual))]


def fold_summary(windows: pd.DataFrame, task: str) -> pd.DataFrame:
    fc = f'fold_{task}'
    w = windows.dropna(subset=[fc])
    one_stream = w.drop_duplicates('window_id')
    return (one_stream.groupby([fc, task])
            .agg(windows=('window_id', 'size'), clips=('rel_path', 'nunique'), groups=('group', 'nunique'))
            .unstack(fill_value=0))
