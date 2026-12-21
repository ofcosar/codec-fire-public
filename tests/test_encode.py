"""Synthetic tests for codecfire.encode (no real data needed).

Run:  CODECFIRE_FFMPEG=/path/to/ffmpeg CODECFIRE_FFPROBE=/path/to/ffprobe python -m pytest -q tests
Needs an FFmpeg with libx265, libvpx-vp9, libaom-av1, libsvtav1 and libvvenc; tests skip otherwise.
"""
import csv
import json
import subprocess
from fractions import Fraction
from pathlib import Path

import pytest

from codecfire import encode as E

ALL = list(E.ENCODERS)


def _has_encoders():
    try:
        out = subprocess.run([E.FFMPEG, '-hide_banner', '-encoders'], capture_output=True, text=True).stdout
    except FileNotFoundError:
        return False
    return all(f' {e} ' in out for e in ALL)


pytestmark = pytest.mark.skipif(not _has_encoders(), reason='ffmpeg with all five encoders not found')


def lavfi(path, src, args):
    subprocess.run([E.FFMPEG, '-hide_banner', '-loglevel', 'error', '-y', '-f', 'lavfi', '-i', src, *args, str(path)],
                   check=True)


@pytest.fixture(scope='module')
def raw(tmp_path_factory):
    """A fake raw/<dataset>/ tree with sources like the real ones (mpeg4 AVI, raw bgr24 AVI, odd fps)."""
    root = tmp_path_factory.mktemp('raw')
    d = root / 'synth'
    (d / 'pos').mkdir(parents=True)
    (d / 'neg').mkdir(parents=True)
    # KMU-like: 320x240, 24 fps, MPEG-4 Part 2 AVI
    lavfi(d / 'pos' / 'a.avi', 'testsrc2=size=320x240:rate=24:duration=3', ['-c:v', 'mpeg4', '-q:v', '3'])
    # FIRESENSE-like: odd frame rate 4.7 fps, raw bgr24, size not a multiple of 8
    lavfi(d / 'neg' / 'b.avi', 'testsrc2=size=300x236:rate=47/10:duration=4', ['-c:v', 'rawvideo', '-pix_fmt', 'bgr24'])
    # NTSC-like 29.97 fps MJPEG, larger than 1080p (must be downscaled)
    lavfi(d / 'pos' / 'c.avi', 'testsrc2=size=1600x1200:rate=30000/1001:duration=1', ['-c:v', 'mjpeg', '-q:v', '4'])
    rows = [
        {'dataset': 'synth', 'clip_id': 'a', 'rel_path': 'pos/a.avi', 'label': 'positive', 'subset': 's', 'error': ''},
        {'dataset': 'synth', 'clip_id': 'b', 'rel_path': 'neg/b.avi', 'label': 'negative', 'subset': 's', 'error': ''},
        {'dataset': 'synth', 'clip_id': 'c', 'rel_path': 'pos/c.avi', 'label': 'positive', 'subset': 's', 'error': ''},
        {'dataset': 'synth', 'clip_id': 'x', 'rel_path': 'pos/x.avi', 'label': 'positive', 'subset': 's', 'error': 'bad'},
    ]
    return root, rows


def test_target_size():
    p = E.PROFILES['native1080']
    assert E.target_size(320, 240, p) == (320, 240, 320, 240)
    assert E.target_size(300, 236, p) == (300, 236, 296, 232)
    assert E.target_size(3840, 2160, p) == (1920, 1080, 1920, 1080)
    assert E.target_size(1600, 1200, p) == (1440, 1080, 1440, 1080)
    assert E.target_size(640, 512, p) == (640, 512, 640, 512)


def test_gop_frames():
    assert E.gop_frames('24/1', 1.0) == 24
    assert E.gop_frames('47/10', 1.0) == 5
    assert E.gop_frames('30000/1001', 1.0) == 30


def test_select_clips(raw):
    _, rows = raw
    assert [r['clip_id'] for r in E.select_clips(rows)] == ['a', 'b', 'c']
    assert [r['clip_id'] for r in E.select_clips(rows, labels=['negative'])] == ['b']
    assert len(E.select_clips(rows, limit=1)) == 1


def test_normalise(raw, tmp_path):
    root, _ = raw
    p = E.PROFILES['native1080']
    info = E.normalise(root / 'synth' / 'neg' / 'b.avi', tmp_path / 'b.mkv', p)
    assert (info['width'], info['height'], info['fps']) == (296, 232, '47/10')
    assert info['frames'] in (18, 19)          # 4 s at 4.7 fps
    v = E.probe_video(tmp_path / 'b.mkv')
    assert v['codec'] == 'ffv1' and v['pix_fmt'] == 'yuv420p'
    info = E.normalise(root / 'synth' / 'pos' / 'c.avi', tmp_path / 'c.mkv', p, max_seconds=0.5)
    assert (info['width'], info['height'], info['fps']) == (1440, 1080, '30000/1001')
    assert info['frames'] == 15


@pytest.mark.parametrize('enc', ALL)
@pytest.mark.parametrize('rate', [('qp', 32), ('kbps', 150)])
def test_low_delay(raw, tmp_path, enc, rate):
    root, _ = raw
    norm = tmp_path / 'a.mkv'
    E.normalise(root / 'synth' / 'pos' / 'a.avi', norm, E.PROFILES['native1080'])
    out = tmp_path / f'o{E.ENCODERS[enc]["ext"]}'
    E.encode(norm, out, enc, 24, rate, '24/1')
    chk = E.check_low_delay(out, E.ENCODERS[enc]['codec'], 24)
    assert chk['packets'] == 72
    assert chk['keyframes'] == 3 and chk['keyframes_ok'], chk
    assert chk['low_delay_ok'], chk
    ps = E.measure_psnr(out, norm)
    assert float(ps['psnr_y']) > 25, ps


def test_run_jobs_and_resume(raw, tmp_path):
    root, rows = raw
    clips = E.select_clips(rows)
    kw = dict(dataset='synth', rows=clips, raw_root=root, out_root=tmp_path / 'encoded', scratch=tmp_path / 'scratch',
              profile=E.PROFILES['native1080'], encoders=ALL, rate_mode='qp', levels=['L2', 'L4'], max_seconds=2)
    s1 = E.run_jobs(**kw)
    assert s1 == {'clips': 3, 'encoded': 30, 'skipped': 0, 'failed': 0, 'not_low_delay': 0}, s1
    log = list(csv.DictReader(open(tmp_path / 'encoded' / 'native1080' / 'encode_log.csv')))
    assert len(log) == 30
    assert all(r['low_delay_ok'] == 'True' and r['frames_ok'] == 'True' for r in log)
    assert {r['qp'] for r in log} == {'27', '37'}
    for r in log:
        assert (tmp_path / 'encoded' / 'native1080' / r['out_rel_path']).stat().st_size == int(r['bytes'])
    # the normalised clips on scratch are removed after each clip
    assert not list((tmp_path / 'scratch' / 'normalised').rglob('*.mkv'))
    # second run: nothing to do
    s2 = E.run_jobs(**kw)
    assert s2['encoded'] == 0 and s2['skipped'] == 30
    # a deleted output is redone
    (tmp_path / 'encoded' / 'native1080' / log[0]['out_rel_path']).unlink()
    s3 = E.run_jobs(**kw)
    assert s3['encoded'] == 1 and s3['skipped'] == 29


def test_rerun_with_other_length_or_qp(raw, tmp_path):
    """A smoke-test cut must not survive the full run."""
    root, rows = raw
    kw = dict(dataset='synth', rows=E.select_clips(rows, clip_ids=['a']), raw_root=root, out_root=tmp_path / 'enc',
              scratch=tmp_path / 'scr', profile=E.PROFILES['native1080'], encoders=['libx265'], levels=['L2'], psnr=False)
    assert E.run_jobs(**kw, max_seconds=1)['encoded'] == 1
    assert E.run_jobs(**kw, max_seconds=1)['skipped'] == 1
    assert E.run_jobs(**kw, max_seconds=None)['encoded'] == 1      # longer: encoded again
    last = list(E.done_jobs(tmp_path / 'enc' / 'native1080' / 'encode_log.csv').values())[0]
    assert int(last['frames']) == 72
    assert E.run_jobs(**kw, max_seconds=None)['skipped'] == 1
    assert E.run_jobs(**kw, max_seconds=60)['skipped'] == 1        # the 3 s clip is not cut by either limit
    table = {'libx265': [22, 30, 32, 37]}
    assert E.run_jobs(**kw, max_seconds=None, qp_table=table)['encoded'] == 1


def test_crashing_encoder_does_not_stop_calibration(raw, tmp_path, monkeypatch):
    """As on 2026-12-21, when libvvenc died without a message in the middle of the calibration."""
    root, rows = raw
    p = tmp_path / 'a.mkv'
    info = E.normalise(root / 'synth' / 'pos' / 'a.avi', p, E.PROFILES['native1080'], max_seconds=1)
    clips = [{'path': p, 'fps': info['fps'], 'frames': info['frames']}]
    real, tries = E.run, []

    def run(cmd, **kw):
        cmd = [str(c) for c in cmd]
        if 'libvpx-vp9' in cmd and '-crf' in cmd and 10 < int(cmd[cmd.index('-crf') + 1]) < 20:
            tries.append(cmd)
            return subprocess.CompletedProcess(cmd, -11, '', '')
        return real(cmd, **kw)
    monkeypatch.setattr(E, 'run', run)
    lines = []
    cal = E.calibrate_qp(clips, ['libx265', 'libvpx-vp9', 'libsvtav1'], tmp_path / 's', log=lines.append,
                         cache_path=tmp_path / 'c.json')
    assert len(cal['table']['libvpx-vp9']) == len(cal['table']['libsvtav1']) == 4
    assert len(tries) >= 3 and '-threads' in tries[2]
    assert 'libvpx-vp9' in cal['estimated'] and 'libsvtav1' not in cal['estimated']
    assert any('-11' in l for l in lines)


def test_estimate_q():
    known = {12: 2254.1, 31: 146.3}
    assert E._estimate_q(known, 1164.0, 0, 63, 22) == 17
    assert E._estimate_q(known, 114.3, 0, 63, 37) == 33
    assert E._estimate_q({}, 500, 0, 63, 27) == 27


def test_middle_cut(raw, tmp_path):
    """The label describes the whole clip, so the cut is taken from its middle, unless the row has a frame range."""
    root, rows = raw
    row = {**rows[0], 'duration_s': '3.0'}
    assert E.clip_start(row, 'middle', 1) == 1.0
    assert E.clip_start(row, 'middle', 10) == E.clip_start(row, 'middle', None) == 0.0
    assert E.clip_start({**row, 'duration_s': ''}, 'middle', 1) == 0.0
    assert E.clip_start({**row, 'start_frame': '5', 'end_frame': '60'}, 'middle', 1) == 0.0
    kw = dict(dataset='synth', rows=[row], raw_root=root, out_root=tmp_path / 'enc', scratch=tmp_path / 'scr',
              profile=E.PROFILES['native1080'], encoders=['libx265'], levels=['L2'], psnr=False, max_seconds=1)
    assert E.run_jobs(**kw)['encoded'] == 1
    assert E.run_jobs(**kw, start_s='middle')['encoded'] == 1       # other part of the clip: encoded again
    assert E.run_jobs(**kw, start_s='middle')['skipped'] == 1
    last = list(E.done_jobs(tmp_path / 'enc' / 'native1080' / 'encode_log.csv').values())[0]
    assert float(last['start_s']) == 1.0 and int(last['frames']) == 24


def test_millisecond_clock_avi(tmp_path):
    """Like MIVIA fire14.avi: the header says 1000 fps, but only 25 pictures per second are stored."""
    src = tmp_path / 'ms.avi'
    lavfi(src, "testsrc2=size=160x120:rate=1000:duration=4,select='not(mod(n,40))'",
          ['-fps_mode', 'vfr', '-c:v', 'mpeg4'])
    assert E.probe_video(src)['avg_frame_rate'] == '1000/1'
    assert E.measured_fps(src) == 25        # the fallback when no header rate is usable
    info = E.normalise(src, tmp_path / 'ms.mkv', E.PROFILES['max720'], 1.0, 2)
    assert info['fps'] == '25/1' and abs(info['frames'] - 50) <= 1


def test_search_q():
    import math
    for top, slope in [(32000, .11), (32000, .2), (3000, .06), (60000, .09)]:
        curve = lambda q: top * math.exp(-slope * q - 0.0005 * q * q)
        known = {}
        def rate(q):
            known[q] = curve(q)
            return known[q]
        for t in (2299, 1027, 437, 186, 1e6, 1e-3):
            q = E._search_q(rate, known, t, 0, 63, 0.03)
            err = lambda k: abs(math.log(curve(k) / t))
            assert err(q) <= max(0.03, min(err(k) for k in range(64))) + 1e-9
        assert len(known) <= 18, len(known)


def test_bitrate_mode(raw, tmp_path):
    root, rows = raw
    s = E.run_jobs('synth', E.select_clips(rows, clip_ids=['a']), root, tmp_path / 'enc', tmp_path / 'scr',
                   E.PROFILES['native1080'], ['libx265', 'libsvtav1'], rate_mode='bitrate', levels=['L1'])
    assert s['encoded'] == 2 and s['failed'] == 0
    log = list(csv.DictReader(open(tmp_path / 'enc' / 'native1080' / 'encode_log.csv')))
    # L1 = 0.2 bpp at 320x240x24 = 368.64 -> 369 kbps
    assert {r['target_kbps'] for r in log} == {'369'}


def test_calibrate(raw, tmp_path):
    root, _ = raw
    norm = tmp_path / 'a.mkv'
    info = E.normalise(root / 'synth' / 'pos' / 'a.avi', norm, E.PROFILES['native1080'])
    res = E.calibrate_qp([{'path': norm, 'fps': info['fps'], 'frames': info['frames']}],
                         ['libx265', 'libsvtav1'], tmp_path / 'cal', anchor_qps=[27, 37], log=lambda *a: None)
    q = res['table']['libsvtav1']
    assert len(q) == 2 and q[0] < q[1]
    for qq, t in zip(q, res['target_kbps']):
        got = res['details_kbps']['libsvtav1'][str(qq)]
        assert 0.5 < got / t < 2.0


def test_calibrate_continues(raw, tmp_path):
    root, _ = raw
    norm = tmp_path / 'a.mkv'
    info = E.normalise(root / 'synth' / 'pos' / 'a.avi', norm, E.PROFILES['native1080'], max_seconds=1)
    clips = [{'path': norm, 'fps': info['fps'], 'frames': info['frames'], 'clip': 'a'}]
    lines = []

    def stop_after_three(m):
        lines.append(m)
        if len(lines) == 3:
            raise KeyboardInterrupt

    kw = dict(encoders=['libx265', 'libsvtav1'], scratch=tmp_path / 'cal', anchor_qps=[27, 37],
              cache_path=tmp_path / 'cache.json')
    with pytest.raises(KeyboardInterrupt):
        E.calibrate_qp(clips, log=stop_after_three, **kw)
    n_saved = len(json.loads((tmp_path / 'cache.json').read_text())['passes'])
    assert n_saved >= 2
    lines2 = []
    res = E.calibrate_qp(clips, log=lines2.append, **kw)
    assert f'{n_saved} passes already measured' in lines2[0]
    assert not any('libx265' in l for l in lines2)
    assert len(res['table']['libsvtav1']) == 2
    lines3 = []
    E.calibrate_qp(clips, log=lines3.append, **kw)
    assert len(lines3) == 1                                         # nothing measured again
