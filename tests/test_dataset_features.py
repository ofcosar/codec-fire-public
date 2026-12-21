"""Window features, leakage-free folds and the baseline SVM, on a small synthetic dataset.

    python -m pytest tests/test_dataset_features.py -q

Positive clips have a flickering, upward-moving patch on a slowly panning background (a crude stand-in for
flame/smoke); negative clips only pan. Every clip is encoded with the study's own encoder settings
(codecfire.encode) by each encoder that FFmpeg has and whose dump tool is built. Nothing here touches real data.
"""

import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from codecfire import baseline as B  # noqa: E402
from codecfire import dataset as D  # noqa: E402
from codecfire import encode as E  # noqa: E402
from codecfire import features as F  # noqa: E402
from codecfire import sequences as S  # noqa: E402

W, H, FPS, SECONDS = 160, 128, 10, 4
QP = {'libx265': 30, 'libvpx-vp9': 30, 'libaom-av1': 30, 'libsvtav1': 35, 'libvvenc': 32}
DUMPS = {'hevc': 'tools/hevc/build/hevc_dump', 'vp9': 'tools/vp9/build/vp9_dump',
         'av1': 'tools/av1/build/av1_dump', 'vvc': 'tools/vvc/build/vvc_dump'}


def _available():
    try:
        out = subprocess.run([E.FFMPEG, '-hide_banner', '-encoders'], capture_output=True, text=True).stdout
    except FileNotFoundError:
        return []
    return [e for e in QP if f' {e} ' in out and os.path.isfile(os.path.join(ROOT, DUMPS[E.ENCODERS[e]['codec']]))]


ENCODERS = _available()
pytestmark = pytest.mark.skipif(not ENCODERS, reason='no encoder with a built dump tool')


def _frames(seed, positive):
    rng = np.random.default_rng(seed)
    bg = rng.integers(40, 200, size=(H + 64, W + 64), dtype=np.uint8)
    bg = ((bg.astype(np.float32) + np.roll(bg, 1, 0) + np.roll(bg, 1, 1)) / 3).astype(np.uint8)  # smoother
    for t in range(FPS * SECONDS):
        y = bg[t // 2: t // 2 + H, 8: 8 + W].copy()        # slow downward pan
        if positive:
            ph, pw, x0, y0 = 40, 40, 60 + seed % 20, 60
            patch = rng.integers(0, 255, size=(ph, pw), dtype=np.uint8)   # new texture every frame (flicker)
            y[y0 - (t % 8): y0 - (t % 8) + ph, x0: x0 + pw] = patch       # moving upwards
        yield y, np.full((H // 2, W // 2), 128, np.uint8), np.full((H // 2, W // 2), 128, np.uint8)


def _source(path, seed, positive):
    cmd = [E.FFMPEG, '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'yuv420p',
           '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-', '-c:v', 'ffv1', str(path)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for y, u, v in _frames(seed, positive):
        p.stdin.write(y.tobytes() + u.tobytes() + v.tobytes())
    p.stdin.close()
    assert p.wait() == 0


N_CLIPS = 12          # 6 positive, 6 negative; clips 10 and 11 are re-encodes of clips 0 and 1 (near-duplicates)


@pytest.fixture(scope='module')
def synth(tmp_path_factory):
    d = tmp_path_factory.mktemp('synthds')
    raw = d / 'raw' / 'synth'
    raw.mkdir(parents=True)
    log = []
    for i in range(N_CLIPS):
        seed = i if i < 10 else i - 10
        positive = seed % 2 == 0
        rel = f'clip{i:02d}.mkv'
        _source(raw / rel, seed, positive)
        for enc in ENCODERS:
            out_rel = f'synth/{enc}/L2/clip{i:02d}{E.ENCODERS[enc]["ext"]}'
            out = d / 'encoded' / 'p' / out_rel
            out.parent.mkdir(parents=True, exist_ok=True)
            E.encode(raw / rel, out, enc, FPS, ('qp', QP[enc]), FPS)
            log.append({'profile': 'p', 'dataset': 'synth', 'clip_id': rel, 'rel_path': rel,
                        'label': 'positive' if positive else 'negative', 'subset': '', 'encoder': enc,
                        'codec': E.ENCODERS[enc]['codec'], 'level': 'L2', 'out_rel_path': out_rel,
                        'fps': FPS, 'frames': FPS * SECONDS})
    stats = F.extract_all(log, d / 'encoded', d / 'features', window_s=1.0, workers=2)
    return d, pd.DataFrame(log), stats


def test_targets_rules():
    t = D.targets('firesense', 'positive', 'flame')
    assert t['fire'] == 1.0 and np.isnan(t['smoke'])
    t = D.targets('kmu', 'negative', 'fire_like')
    assert (t['fire'], t['smoke']) == (0.0, 0.0) and np.isnan(t['densesmoke'])
    t = D.targets('flame2_clips', 'YN')
    assert (t['fire'], t['densesmoke']) == (1.0, 0.0) and np.isnan(t['smoke'])    # 'N' = smoke fills less than half
    assert D.targets('flame2_clips', 'YY')['smoke'] == 1.0 and D.targets('flame2_clips', 'NN')['smoke'] == 0.0
    assert np.isnan(D.targets('mivia_fire', 'negative')['smoke'])     # negatives may contain smoke
    assert D.source_group('flame2_clips', 'rgb/x', {'video': 3}) == 'flame2/video3'


def test_scene_groups():
    a, b = 'videos/mivia_smoke/Clouds/3_2012-07-24_12-31-18.avi', 'videos/mivia_smoke/SmokeAVI/3_2012-07-19_08-12-32.avi'
    assert D.source_group('mivia_smoke', a) == D.source_group('mivia_smoke', b)
    assert D.source_group('mivia_smoke', a, mivia_smoke='day') == 'mivia_smoke/camera3/2012-07-24'
    assert D.source_group('mivia_smoke', b, mivia_smoke='day') == 'mivia_smoke/camera3/2012-07-19'
    yard = {D.source_group('kmu', f'flame/outdoor_{x}_CCD_001.avi') for x in ('daytime_10m_heptane', 'night_30m_gasoline')}
    assert yard == {'kmu/outdoor_yard'}
    assert D.source_group('kmu', 'flame/flame1.avi') == 'kmu/flame/flame1.avi'


def test_mixed_cuts():
    row = lambda name, limit, frames: {'dataset': 'd', 'out_rel_path': name, 'max_seconds': limit, 'frames': frames, 'fps': '30000/1001'}
    log = pd.DataFrame([row('a', 10, 300), row('b', 10, 300), row('smoke_test', 5, 150), row('short', 5, 97)])
    assert D.mixed_cuts(log)['out_rel_path'].tolist() == ['smoke_test']
    assert D.mixed_cuts(log[log['max_seconds'] == 10]).empty
    assert D.mixed_cuts(log.assign(max_seconds='')).empty          # whole clips


def test_windows_cover_clip_and_skip_intra(synth):
    d, log, stats = synth
    assert stats['failed'] == 0
    for enc in ENCODERS:
        w = pd.read_csv(F.windows_path(d / 'features', 'p', enc, 'L2'))
        per_clip = w.groupby('rel_path')['win'].apply(list)
        assert all(v == list(range(SECONDS)) for v in per_clip), per_clip
        # GOP = 1 s = one window: each window has exactly one intra picture, which is left out
        assert (w['n_inter'] == FPS - 1).all()
        assert set(F.feature_names()) <= set(w.columns)
        assert np.isfinite(w[F.feature_names()].to_numpy()).all()


def test_resume_skips_done(synth):
    d, log, _ = synth
    again = F.extract_all(log.to_dict('records'), d / 'encoded', d / 'features')
    assert again['done'] == 0 and again['skipped'] == len(log)


def test_reextract_and_leftovers(synth, tmp_path):
    d, log, _ = synth
    rows = log[log['encoder'] == ENCODERS[0]].head(2).to_dict('records')
    quiet = dict(log=lambda *a: None)
    F.extract_all(rows, d / 'encoded', tmp_path, **quiet)
    n = len(F.load_windows(tmp_path, 'p'))
    # rows of a run that stopped before it was logged are ignored
    path = F.windows_path(tmp_path, 'p', ENCODERS[0], 'L2')
    pd.read_csv(path).head(3).assign(run_id='interrupted').to_csv(path, mode='a', header=False, index=False)
    assert len(F.load_windows(tmp_path, 'p')) == n
    # encoded again (new finished_utc): extracted again, old windows dropped
    rows[0]['finished_utc'] = '2026-12-22T00:00:00Z'
    s = F.extract_all(rows, d / 'encoded', tmp_path, **quiet)
    assert (s['done'], s['skipped']) == (1, 1) and len(F.load_windows(tmp_path, 'p')) == n
    # another hop for one bitstream only: refuse to mix
    F.extract_all(rows[:1], d / 'encoded', tmp_path, hop_s=2.0, **quiet)
    with pytest.raises(ValueError, match='hop'):
        F.load_windows(tmp_path, 'p')
    # a truncated bitstream does not pass as complete
    rows[1].update(frames=FPS * SECONDS + 1, finished_utc='x')
    assert F.extract_all(rows[1:], d / 'encoded', tmp_path, **quiet)['failed'] == 1


def test_sequences(synth):
    d, log, _ = synth
    w = F.load_windows(d / 'features', 'p')
    for enc in ENCODERS:
        for clip in ('clip00.mkv', 'clip01.mkv'):             # positive, negative
            g = w[(w['encoder'] == enc) & (w['rel_path'] == clip)].sort_values('win')
            q = S.load(d / 'features', 'p', g['out_rel_path'].iloc[0], g['run_id'].iloc[0])
            assert q['frame'].tolist() == list(range(FPS * SECONDS))            # intra pictures are kept too
            assert np.flatnonzero(q['intra']).tolist() == list(range(0, FPS * SECONDS, FPS))
            assert q['maps'].shape == (FPS * SECONDS, len(S.MAP_CHANNELS), H // 32, W // 32)
            st = pd.DataFrame(q['stats'], columns=S.STAT_NAMES)
            assert np.isfinite(q['stats']).all()
            assert np.allclose(st[[f'area_{a}' for a in S.AREA_LOG2]].sum(axis=1), 1, atol=1e-5)
            # the same pictures and channels as the window table: means over the inter pictures of a window agree
            inter = q['intra'] == 0
            for k in range(SECONDS):
                m = st[inter & (q['frame'] // FPS == k)]
                for c in ('blk_log2', 'frac_skip', 'cu_bits', 'coded_frac'):
                    assert np.isclose(m[f'{c}__mean'].mean(), g[f'{c}__mean'].iloc[k], rtol=1e-4), (enc, c, k)
                assert np.isclose(m['bpp'].mean(), g['bpp_mean'].iloc[k], rtol=1e-4)
            x = S.decode_maps(q['maps'])
            i = {c: j for j, c in enumerate(S.MAP_CHANNELS)}
            assert np.allclose(x[:, i['blk_log2']].mean((1, 2)), st['blk_log2__mean'], atol=0.03)
            assert np.allclose(x[:, i['frac_skip']].mean((1, 2)), st['frac_skip__mean'], atol=0.01)
            assert np.allclose(x[:, i['cu_bits']].mean((1, 2)), 16 * st['cu_bits__mean'], rtol=0.05, atol=1)


def test_map_quantisation():
    v = np.linspace(-12, 12, 97, dtype=np.float32).reshape(1, -1)
    m = np.stack([S._quantise(c, v if c in ('mv_x', 'mv_y') else np.abs(v) / 12) for c in S.MAP_CHANNELS])[None]
    x = S.decode_maps(m)[0]
    for c, y in zip(S.MAP_CHANNELS, x):
        ref = v if c in ('mv_x', 'mv_y') else np.abs(v) / 12
        assert (np.abs(y - ref) <= 0.03 * (1 + np.abs(ref))).all(), c


def test_missing_sequence_is_extracted_again(synth, tmp_path):
    d, log, _ = synth
    rows = log[log['encoder'] == ENCODERS[0]].head(2).to_dict('records')
    quiet = dict(log=lambda *a: None)
    F.extract_all(rows, d / 'encoded', tmp_path, sequences=False, **quiet)        # as notebook 05 did before
    old = F.load_windows(tmp_path, 'p')
    s = F.extract_all(rows, d / 'encoded', tmp_path, **quiet)
    assert (s['done'], s['skipped']) == (2, 0)
    new = F.load_windows(tmp_path, 'p')
    names = F.feature_names()
    assert np.array_equal(old[names], new[names])                 # the window features do not depend on the summary
    assert F.extract_all(rows, d / 'encoded', tmp_path, **quiet)['skipped'] == 2
    with pytest.raises(ValueError, match='another extraction'):
        S.load(tmp_path, 'p', rows[0]['out_rel_path'], 'x')


def _labelled(d, log, merge=True):
    clips = D.clip_table(log, {})
    # 'synth' is not a real dataset, so targets() knows no rule for it: label fire from positive/negative
    clips = clips.assign(fire=clips['label'].eq('positive').astype(float), smoke=np.nan)
    thumbs = D.clip_thumbnails(clips, d / 'raw', E.FFMPEG, E.FFPROBE, n=8)
    pairs = D.near_duplicates(thumbs, threshold=0.95)
    if merge:
        clips = D.merge_groups(clips, pairs)
    folds = {'fire': D.make_folds(clips, 'fire', k=3, seed=0)}
    win = pd.concat([pd.read_csv(F.windows_path(d / 'features', 'p', e, 'L2')) for e in ENCODERS])
    return clips, pairs, folds, D.label_windows(win, clips, folds)


def test_near_duplicates_found_and_merged(synth):
    d, log, _ = synth
    clips, pairs, folds, w = _labelled(d, log)
    found = {frozenset((a, b)) for a, b in zip(pairs['a'], pairs['b'])}
    assert frozenset(('synth/clip00.mkv', 'synth/clip10.mkv')) in found
    assert frozenset(('synth/clip01.mkv', 'synth/clip11.mkv')) in found
    g = dict(zip(clips['rel_path'], clips['group']))
    assert g['clip00.mkv'] == g['clip10.mkv'] and g['clip01.mkv'] == g['clip11.mkv']
    assert D.check_folds(w, clips, folds, pairs) == []


def test_check_folds_catches_leaks(synth):
    d, log, _ = synth
    clips, pairs, folds, w = _labelled(d, log, merge=False)    # duplicates left in separate groups
    probs = D.check_folds(w, clips, folds, pairs)
    if any(folds['fire'][clips.set_index('rel_path').loc[a.split('/')[1], 'group']] !=
           folds['fire'][clips.set_index('rel_path').loc[b.split('/')[1], 'group']]
           for a, b in zip(pairs['a'], pairs['b'])):
        assert any('near-duplicates' in p for p in probs)
    # plant a leak: one window of clip00 moved to another fold for one encoder
    bad = w.copy()
    i = bad.index[(bad['rel_path'] == 'clip00.mkv')][0]
    bad.loc[i, 'fold_fire'] = (bad.loc[i, 'fold_fire'] + 1) % 3
    probs = D.check_folds(bad, clips, folds)
    assert any('more than one fold' in p for p in probs)


def test_baseline_learns_synthetic_task(synth):
    d, log, _ = synth
    clips, pairs, folds, w = _labelled(d, log)
    tables = {(e, 'L2'): w[w['encoder'] == e] for e in ENCODERS}
    res, preds = B.run_all(tables, F.feature_names(), tasks=('fire',), grid={'svc__C': [1, 10]})
    assert len(res) == len(ENCODERS)
    assert (res['clip_bal_acc'] >= 0.8).all(), res
    # predictions of different encoders are paired by window id
    ids = [set(preds[preds['encoder'] == e]['window_id']) for e in ENCODERS]
    assert all(s == ids[0] for s in ids)
