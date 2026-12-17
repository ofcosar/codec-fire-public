"""Tests for codecfire.flame2_clips and the frame-exact cut in codecfire.encode.normalise.

The first tests use a frame map rebuilt from the facts in docs/flame2_labels.md (block starts, gap
positions and sizes), so they check the clip rules against the real layout without the real data.
The cut tests need only an FFmpeg with libx264 and ffv1.
"""
import csv
import subprocess
from pathlib import Path

import numpy as np
import pytest

from codecfire import encode as E
from codecfire import flame2_clips as F

LABELS = """1 13700 NN
13701 14699 YY
14700 15980 YN
15981 19802 YY
19803 19899 YN
19900 27183 YY
27184 27514 YN
27515 31294 YY
31295 31509 YN
31510 33597 YY
33598 33929 YN
33930 36550 YY
36551 38030 YN
38031 38153 YY
38154 41642 YN
41642 45279 YY
45280 51206 YN
51207 52286 YY
52287 53451 YN
"""
# block: (first 254p frame, last 254p frame, first video frame, [(after 254p frame, missing video frames)])
# from docs/flame2_labels.md; the exact place of block 6's gap is not documented there, 45000 is a stand-in.
BLOCKS = {1: (1, 8600, 100, []), 2: (8601, 13700, 0, []), 3: (13701, 25695, 0, [(19899, 100)]),
          4: (25696, 33929, 0, [(27514, 285), (31509, 300)]),
          5: (33930, 41100, 139, [(35589, 101), (37188, 500), (40108, 120)]),
          6: (41101, 46259, 0, [(45000, 400)]), 7: (46260, 53451, 0, [])}
VIDEO_FRAMES = {1: 8731, 2: 5497, 3: 12095, 4: 9024, 5: 8031, 6: 5559, 7: 7192}


def fake_map():
    rows = []
    for k, (a, b, v0, gaps) in BLOCKS.items():
        v = v0
        g = dict(gaps)
        for f in range(a, b + 1):
            rows.append({'video': k, 'frame_254p': f, 'video_frame': v, 'method': 'probe'})
            v += 1 + g.get(f, 0)
    return rows


def fake_videos():
    return {k: {'rel_path': f'videos/1-7__All_Video_Pairs/#{k}) RGB Video {k}.MP4', 'width': 3840 if k < 3 else 1920,
                'height': 2160 if k < 3 else 1080, 'fps': '29.97', 'frames': str(n)} for k, n in VIDEO_FRAMES.items()}


CROPS = {1: (570, 0, 2700, 2160), 2: (570, 0, 2700, 2160), **{k: (285, 0, 1350, 1080) for k in range(3, 8)}}


@pytest.fixture()
def labels(tmp_path):
    p = tmp_path / '#10) Frame Pair Labels.txt'
    p.write_text(LABELS)
    return F.read_labels(p)


def test_labels_conflict(labels):
    ranges, label, conflict = labels
    assert len(ranges) == 19 and conflict == {41642}
    assert len(label) == 53451


def test_real_layout(labels):
    ranges, label, conflict = labels
    fmap = fake_map()
    # the rebuilt map reproduces the block ends found in notebook 02
    last = {k: max(r['video_frame'] for r in fmap if r['video'] == k) for k in BLOCKS}
    assert last == {1: 8699, 2: 5099, 3: 12094, 4: 8818, 5: 8030, 6: 5558, 7: 7191}
    clips, s = F.build_clips(fmap, ranges, label, conflict, CROPS, fake_videos())
    assert s['frames_excluded_two_labels'] == [41642]
    assert s['frames_in_clips'] == 53451 - 1 and s['frames_dropped'] == 0
    assert len(clips) == 27
    # no clip spans a gap: every clip's video frame span equals its frame count
    for c in clips:
        assert c['end_frame'] - c['start_frame'] + 1 == c['frames']
    # the gap in block 3 sits between 19803-19899 YN and 19900-27183 YY: no extra split there
    v3 = [(c['start_frame'], c['end_frame'], c['label']) for c in clips if c['video'] == 3]
    assert v3 == [(0, 998, 'YY'), (999, 2279, 'YN'), (2280, 6101, 'YY'), (6102, 6198, 'YN'), (6299, 12094, 'YY')]
    # block 5's 101-frame gap is inside 33930-36550 YY, so that range becomes two clips
    v5 = [(c['start_frame'], c['end_frame'], c['label']) for c in clips if c['video'] == 5]
    assert v5[:2] == [(139, 1798, 'YY'), (1900, 2860, 'YY')]
    # frame 41642 (video 6 frame 541) is in no clip
    v6 = [(c['start_frame'], c['end_frame'], c['label']) for c in clips if c['video'] == 6]
    assert v6[0] == (0, 540, 'YN') and v6[1][0] == 542
    by = s['by_label']
    assert by['NN']['frames'] == 13700 and by['YN']['frames'] + by['YY']['frames'] == 53451 - 13700 - 1
    assert clips[0]['crop_w'] == 2700 and clips[-1]['crop_w'] == 1350


def test_pieces_and_min(labels):
    ranges, label, conflict = labels
    clips, s = F.build_clips(fake_map(), ranges, label, conflict, CROPS, fake_videos(), piece_frames=300, min_frames=150)
    assert all(150 <= c['frames'] <= 300 for c in clips)
    assert s['frames_in_clips'] + s['frames_dropped'] == 53450
    assert all(d['frames'] < 150 for d in s['dropped'])


def test_backwards_map_rejected(labels):
    ranges, label, conflict = labels
    fmap = fake_map()
    fmap[100]['video_frame'] = fmap[99]['video_frame']
    with pytest.raises(ValueError, match='backwards'):
        F.build_clips(fmap, ranges, label, conflict, CROPS, fake_videos())


def test_preburn():
    rows = [{'subset': 'rgb_preburn', 'rel_path': '#17) RGB Preburn Video 1.MP4', 'clip_id': 'flame2_0001',
             'width': '1920', 'height': '1080', 'fps': '29.97', 'frames': '11437', 'error': ''}]
    pb = F.preburn_clips(rows, (285, 0, 1350, 1080))
    assert len(pb) == 1 and pb[0]['end_frame'] == 11436 and pb[0]['label'] == 'NN' and pb[0]['crop_x'] == 285


def test_clip_cut_row():
    assert E.clip_cut({'start_frame': '5', 'end_frame': '9', 'crop_x': '1', 'crop_y': '2', 'crop_w': '3', 'crop_h': '4'}) == \
        {'frames': (5, 9), 'crop': (1, 2, 3, 4)}
    assert E.clip_cut({'rel_path': 'a.avi'}) == {}


# ---------------------------------------------------------------- frame-exact cut (needs ffmpeg)

def _has(enc):
    try:
        return f' {enc} ' in subprocess.run([E.FFMPEG, '-hide_banner', '-encoders'], capture_output=True, text=True).stdout
    except FileNotFoundError:
        return False


needs_ffmpeg = pytest.mark.skipif(not (_has('libx264') and _has('ffv1')), reason='ffmpeg with libx264 + ffv1 needed')

W, H, N = 400, 240, 150


def numbered_video(path, fps='30000/1001', bframes=3):
    """H.264 video whose frame n is a flat grey of level 16 + n (so every decoded frame says its own index),
    with B-frames (pictures stored out of display order, in case the drone videos use them) and a key frame every 60."""
    raw = b"".join([np.full((H, W), 16 + n, np.uint8).tobytes() + np.full((H // 2, W), 128, np.uint8).tobytes()
                          for n in range(N)])
    subprocess.run([E.FFMPEG, '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'yuv420p',
                    '-s', f'{W}x{H}', '-r', fps, '-i', '-', '-c:v', 'libx264', '-qp', '0', '-bf', str(bframes),
                    '-g', '60', '-movflags', '+faststart', str(path)], input=raw, check=True)


def frame_levels(path, w, h):
    out = subprocess.run([E.FFMPEG, '-v', 'error', '-i', str(path), '-f', 'rawvideo', '-pix_fmt', 'yuv420p', '-'],
                         capture_output=True, check=True).stdout
    a = np.frombuffer(out, np.uint8).reshape(-1, h * 3 // 2, w)[:, :h]      # Y plane only
    return [int(round(float(f[h // 4:3 * h // 4, w // 4:3 * w // 4].mean()))) - 16 for f in a]


@needs_ffmpeg
@pytest.mark.parametrize('a,b', [(0, 9), (37, 61), (59, 60), (120, 149), (61, 61)])
def test_cut_is_frame_exact(tmp_path, a, b):
    src = tmp_path / 'v.mp4'
    numbered_video(src)
    dst = tmp_path / 'c.mkv'
    info = E.normalise(src, dst, E.PROFILES['native1080'], frames=(a, b))
    assert info['frames'] == b - a + 1
    assert frame_levels(dst, info['width'], info['height']) == list(range(a, b + 1))


@needs_ffmpeg
def test_cut_crop_scale_and_max_seconds(tmp_path):
    src = tmp_path / 'v.mp4'
    numbered_video(src)
    p = E.NormProfile('t', max_width=200, max_height=100)
    info = E.normalise(src, tmp_path / 'c.mkv', p, frames=(10, 100), crop=(50, 20, 250, 200))
    # crop 250x200 -> fit into 200x100: 125x100 -> multiple of 8: 120x96
    assert (info['width'], info['height'], info['frames']) == (120, 96, 91)
    assert 'crop=250:200:50:20' in info['filter']
    info = E.normalise(src, tmp_path / 'd.mkv', p, frames=(10, 100), max_seconds=1.0)
    assert info['frames'] == 30 and info['end_frame'] == 39
    assert frame_levels(tmp_path / 'd.mkv', info['width'], info['height']) == list(range(10, 40))
    with pytest.raises(ValueError):
        E.normalise(src, tmp_path / 'e.mkv', p, frames=(0, 5), crop=(300, 0, 200, 240))
    with pytest.raises(RuntimeError, match='expected'):
        E.normalise(src, tmp_path / 'f.mkv', p, frames=(140, 160))


@pytest.mark.skipif(not (_has('libx265') and _has('libx264') and _has('ffv1')), reason='ffmpeg with libx265, libx264, ffv1 needed')
def test_run_jobs_with_clip_rows(tmp_path):
    """A clip row (src_dataset/src_rel_path + frame range + crop) goes through the encoding pipeline unchanged."""
    raw = tmp_path / 'raw'
    (raw / 'flame2').mkdir(parents=True)
    numbered_video(raw / 'flame2' / 'v.mp4')
    row = {'dataset': 'flame2_clips', 'clip_id': 'v1_00010-00069_YN', 'rel_path': 'rgb/v1_00010-00069_YN', 'label': 'YN',
           'subset': 'rgb', 'src_dataset': 'flame2', 'src_rel_path': 'v.mp4', 'start_frame': '10', 'end_frame': '69',
           'crop_x': '40', 'crop_y': '0', 'crop_w': '320', 'crop_h': '240', 'error': ''}
    st = E.run_jobs('flame2_clips', [row], raw, tmp_path / 'enc', tmp_path / 'scr', E.PROFILES['native1080'],
                    ['libx265'], levels=['L2'], psnr=False, log=lambda *a: None)
    assert st['encoded'] == 1 and st['failed'] == 0 and st['not_low_delay'] == 0
    with open(tmp_path / 'enc' / 'native1080' / 'encode_log.csv') as f:
        rec = next(csv.DictReader(f))
    assert rec['out_rel_path'] == 'flame2_clips/libx265/L2/rgb__v1_00010-00069_YN.265'
    assert (rec['frames'], rec['width'], rec['height'], rec['start_frame'], rec['end_frame']) == ('60', '320', '240', '10', '69')
    assert (tmp_path / 'enc' / 'native1080' / rec['out_rel_path']).exists()


def test_flame2_clips_same_size_after_normalising():
    """4K and 1080p FLAME 2 clips end up the same size, so resolution is no label cue."""
    for p in (E.PROFILES['native1080'], E.PROFILES['max720']):
        a = E.target_size(2700, 2160, p)      # 4K videos #1-#2, cropped
        b = E.target_size(1350, 1080, p)      # 1080p videos #3-#7 and pre-burn, cropped
        assert a[2:] == b[2:]
    assert E.target_size(2700, 2160, E.PROFILES['native1080'])[2:] == (1344, 1080)
    assert E.target_size(1350, 1080, E.PROFILES['max720'])[2:] == (896, 720)
