"""The vertical motion features must describe the content, for every codec: a rising scene moves up.

The parsers' vectors point the other way (from a block to its match in the past), which is easy to get wrong.
"""
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from codecfire import encode as E  # noqa: E402
from codecfire import features as F  # noqa: E402

W, H, T, STEP = 192, 160, 12, 2
QP = {'libx265': 27, 'libvpx-vp9': 25, 'libaom-av1': 25, 'libsvtav1': 30, 'libvvenc': 27}
DUMPS = {'hevc': 'tools/hevc/build/hevc_dump', 'vp9': 'tools/vp9/build/vp9_dump',
         'av1': 'tools/av1/build/av1_dump', 'vvc': 'tools/vvc/build/vvc_dump'}


def _available():
    try:
        out = subprocess.run([E.FFMPEG, '-hide_banner', '-encoders'], capture_output=True, text=True).stdout
    except FileNotFoundError:
        return []
    return [e for e in QP if f' {e} ' in out and os.path.isfile(os.path.join(ROOT, DUMPS[E.ENCODERS[e]['codec']]))]


def moving_patch(rising: bool) -> bytes:
    """Still background with a textured 96x96 patch that moves STEP px per picture."""
    rng = np.random.default_rng(3)
    smooth = lambda a: (a + np.roll(a, 1, 0) + np.roll(a, 1, 1) + np.roll(a, (1, 1), (0, 1))) / 4
    bg = smooth(rng.integers(60, 120, (H, W)).astype(float)).astype(np.uint8)
    patch = smooth(rng.integers(40, 250, (96, 96)).astype(float)).astype(np.uint8)
    out = b''
    for t in range(T):
        y = bg.copy()
        y0 = 48 - STEP * t if rising else 16 + STEP * t
        y[y0:y0 + 96, 48:144] = patch
        out += y.tobytes() + np.full(W * H // 2, 128, np.uint8).tobytes()
    return out


def features(path, enc):
    from codec_features import get_parser
    from codec_features.grid import rasterize
    frames = [fr for fr in get_parser(enc).frames(str(path)) if not F.is_intra(fr.frame_type)]
    arrs = [F._frame_channels(rasterize(fr, cell=8), F.CHANNELS) for fr in frames]
    return F.window_features(arrs, [0.1] * len(arrs))


def test_sign_of_the_features():
    """No codec needed: a block matched 2 px further down in the past has moved up."""
    fr = {c: np.zeros((4, 4)) for c in F.CHANNELS + ['mv_x', 'mv_y']}
    fr['mv_y'] = np.full((4, 4), 2.0)
    f = F.window_features([fr, fr], [0.1, 0.1])
    assert f['mv_vy_mean'] == -2 and f['mv_up_frac'] == 1


@pytest.mark.parametrize('enc', _available())
def test_rising_patch_moves_up(enc, tmp_path):
    res = {}
    for rising in (True, False):
        src = tmp_path / f'{rising}.mkv'
        subprocess.run([E.FFMPEG, '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'yuv420p', '-s', f'{W}x{H}',
                        '-r', '12', '-i', '-', '-c:v', 'ffv1', str(src)], input=moving_patch(rising), check=True)
        out = tmp_path / f'{rising}{E.ENCODERS[enc]["ext"]}'
        E.encode(src, out, enc, 12, ('qp', QP[enc]), '12/1')
        res[rising] = features(out, enc)
    print(enc, {k: (round(v['mv_vy_mean'], 2), round(v['mv_up_frac'], 2)) for k, v in res.items()})
    assert res[True]['mv_vy_mean'] < -0.2 and res[True]['mv_up_frac'] > 0.1
    assert res[False]['mv_vy_mean'] > 0.2 and res[False]['mv_up_frac'] < 0.02
