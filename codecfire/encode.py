"""Normalise source clips and encode them with several FFmpeg encoders.

Pipeline per clip:
  1. normalise: decode the source, force constant frame rate, downscale if larger than the
     profile's limit, crop to a multiple of 8, convert to 8-bit yuv420p, and store it losslessly
     (FFV1) on local scratch disk.
  2. encode the normalised clip with every selected encoder at every selected rate level, using
     low-delay settings (no picture reordering, no hidden/alt-ref frames) and the same intra period
     (GOP) for every encoder.
  3. verify each bitstream (no reordering, intra frames where expected, frame count), measure its
     bitrate and PSNR against the normalised clip, copy it to the output folder and append one row
     to encode_log.csv.

A job whose row is already in encode_log.csv and whose file exists is skipped, so a run can be
stopped and restarted at any time (Colab disconnects).

The settings and the reasons for them are in docs/encoding.md.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, asdict
from fractions import Fraction
from pathlib import Path

FFMPEG = os.environ.get('CODECFIRE_FFMPEG', 'ffmpeg')
FFPROBE = os.environ.get('CODECFIRE_FFPROBE', 'ffprobe')


def set_ffmpeg(ffmpeg: str, ffprobe: str | None = None):
    """Point the module at a specific ffmpeg/ffprobe (e.g. the static build installed in Colab)."""
    global FFMPEG, FFPROBE
    FFMPEG = str(ffmpeg)
    FFPROBE = str(ffprobe) if ffprobe else str(Path(ffmpeg).with_name('ffprobe'))


def run(cmd, **kw):
    return subprocess.run([str(c) for c in cmd], capture_output=True, text=True, **kw)


# --------------------------------------------------------------------------------------------
# Normalisation
# --------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class NormProfile:
    name: str
    max_width: int = 1920      # downscale (keeping aspect ratio) if the source is larger
    max_height: int = 1080
    align: int = 8             # crop width/height down to a multiple of this (centre crop)
    fps: str | None = None     # None: keep the source frame rate (made constant); else e.g. '25'
    pix_fmt: str = 'yuv420p'


PROFILES = {
    # Default: keep native resolution and frame rate, only bring 4K (FLAME 2 #1-#2) down to 1080p.
    'native1080': NormProfile('native1080'),
    # Cheaper option for CPU-limited runs: nothing larger than 1280x720.
    'max720': NormProfile('max720', max_width=1280, max_height=720),
}


def probe_video(path) -> dict:
    r = run([FFPROBE, '-v', 'error', '-select_streams', 'v:0', '-show_entries',
             'stream=codec_name,width,height,r_frame_rate,avg_frame_rate,nb_frames,pix_fmt:format=duration',
             '-of', 'json', path])
    if r.returncode:
        raise RuntimeError(f'ffprobe failed on {path}: {r.stderr.strip()}')
    j = json.loads(r.stdout)
    s = j['streams'][0]
    dur = j.get('format', {}).get('duration')
    return {
        'codec': s.get('codec_name'), 'width': int(s['width']), 'height': int(s['height']),
        'pix_fmt': s.get('pix_fmt'),
        'r_frame_rate': s.get('r_frame_rate'), 'avg_frame_rate': s.get('avg_frame_rate'),
        'nb_frames': s.get('nb_frames'), 'duration': float(dur) if dur not in (None, 'N/A') else None,
    }


def source_fps(info: dict) -> Fraction:
    # avg_frame_rate is the real rate for most AVI/MP4 files; r_frame_rate can be a timebase guess
    # (e.g. 1000/1). Fall back to r_frame_rate if avg is missing or absurd.
    for key in ('avg_frame_rate', 'r_frame_rate'):
        v = info.get(key)
        if v and v != '0/0':
            f = Fraction(v)
            if 0 < f <= 120:
                return f.limit_denominator(1001)
    raise ValueError(f'cannot determine frame rate: {info}')


def measured_fps(path, seconds: float = 20) -> Fraction:
    """Pictures per second actually stored in the first `seconds`, for files whose header rate is absurd (MIVIA
    fire14.avi says 1000 fps: a millisecond clock with empty packets between the pictures)."""
    r = run([FFPROBE, '-v', 'error', '-select_streams', 'v:0', '-read_intervals', f'%+{seconds}',
             '-show_entries', 'packet=pts_time,dts_time,size', '-of', 'json', path])
    times = []
    for p in json.loads(r.stdout or '{}').get('packets', []):
        t = p.get('pts_time', p.get('dts_time'))
        if t is not None and int(p.get('size', 0)) > 0:
            times.append(float(t))
    if len(times) > 1 and max(times) > min(times):
        fps = round((len(times) - 1) / (max(times) - min(times)))
        if 1 <= fps <= 120:
            return Fraction(fps)
    raise ValueError(f'cannot measure the frame rate of {path}')


def target_size(w: int, h: int, p: NormProfile) -> tuple[int, int, int, int]:
    """Return (scaled_w, scaled_h, crop_w, crop_h)."""
    s = min(1.0, p.max_width / w, p.max_height / h)
    sw, sh = w, h
    if s < 1.0:
        sw = max(2, int(round(w * s / 2)) * 2)
        sh = max(2, int(round(h * s / 2)) * 2)
    cw, ch = sw // p.align * p.align, sh // p.align * p.align
    if cw == 0 or ch == 0:
        raise ValueError(f'{w}x{h} is too small for align={p.align}')
    return sw, sh, cw, ch


def normalise(src, dst, profile: NormProfile, start_s: float = 0.0, max_seconds: float | None = None,
              frames: tuple[int, int] | None = None, crop: tuple[int, int, int, int] | None = None) -> dict:
    """Decode `src` and write a lossless FFV1/MKV clip to `dst`. Returns what was done.

    frames=(a, b): keep only decoded frames a..b (0-based, inclusive), counted exactly like
    `select=eq(n,...)` in notebook 02, i.e. in display order from the first decoded frame. The whole
    prefix is decoded (no seeking), so the cut is frame-exact whatever the GOP structure.
    crop=(x, y, w, h): crop this region of the source picture first (before any downscaling).
    """
    info = probe_video(src)
    if profile.fps:
        fps = Fraction(profile.fps)
    else:
        try:
            fps = source_fps(info)
        except ValueError:
            fps = measured_fps(src)
    w0, h0 = info['width'], info['height']
    vf = []
    if frames is not None:
        a, b = int(frames[0]), int(frames[1])
        if a < 0 or b < a:
            raise ValueError(f'bad frame range {frames}')
        if start_s:
            raise ValueError('use either frames or start_s, not both')
        if max_seconds:     # test runs: keep only the first max_seconds of the range
            b = min(b, a + max(1, int(round(max_seconds * fps))) - 1)
        # trim counts frames as they leave the decoder; then make the timestamps exactly constant-rate,
        # so the fps filter below can neither drop nor duplicate a frame
        vf.append(f'trim=start_frame={a}:end_frame={b + 1}')
        vf.append(f'setpts=N/({fps.numerator}/{fps.denominator})/TB')
    vf.append(f'fps={fps.numerator}/{fps.denominator}')
    if crop is not None:
        x, y, cw0, ch0 = (int(v) for v in crop)
        if x < 0 or y < 0 or x + cw0 > w0 or y + ch0 > h0:
            raise ValueError(f'crop {crop} outside the {w0}x{h0} picture')
        vf.append(f'crop={cw0}:{ch0}:{x}:{y}:exact=1')
        w0, h0 = cw0, ch0
    sw, sh, cw, ch = target_size(w0, h0, profile)
    if (sw, sh) != (w0, h0):
        vf.append(f'scale={sw}:{sh}:flags=lanczos')
    if (cw, ch) != (sw, sh):
        vf.append(f'crop={cw}:{ch}:{(sw - cw) // 2}:{(sh - ch) // 2}')
    vf += [f'format={profile.pix_fmt}', 'setsar=1']
    vf = ','.join(vf)
    cmd = [FFMPEG, '-nostdin', '-hide_banner', '-loglevel', 'error', '-y']
    if start_s:
        cmd += ['-ss', f'{start_s}']
    cmd += ['-i', src]
    if max_seconds and frames is None:
        cmd += ['-t', f'{max_seconds}']
    cmd += ['-map', '0:v:0', '-an', '-sn', '-dn', '-vf', vf]
    if frames is not None:
        cmd += ['-frames:v', str(b - a + 1)]
    cmd += ['-c:v', 'ffv1', '-level', '3', '-g', '1', dst]
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    r = run(cmd)
    if r.returncode:
        raise RuntimeError(f'normalise failed for {src}: {r.stderr.strip()[-2000:]}')
    n_out = count_packets(dst)
    if n_out == 0:
        raise RuntimeError(f'normalise produced no frames for {src}')
    if frames is not None and n_out != b - a + 1:
        raise RuntimeError(f'cut {src} frames {a}-{b}: got {n_out} frames, expected {b - a + 1} '
                           f'(does the video have that many frames?)')
    return {
        'src_codec': info['codec'], 'src_w': info['width'], 'src_h': info['height'],
        'src_pix_fmt': info['pix_fmt'], 'src_fps': info['avg_frame_rate'],
        'width': cw, 'height': ch, 'fps': f'{fps.numerator}/{fps.denominator}', 'frames': n_out,
        'start_s': start_s, 'max_seconds': max_seconds or '', 'filter': vf,
        'start_frame': a if frames is not None else '', 'end_frame': b if frames is not None else '',
    }


def count_packets(path) -> int:
    r = run([FFPROBE, '-v', 'error', '-select_streams', 'v:0', '-count_packets',
             '-show_entries', 'stream=nb_read_packets', '-of', 'csv=p=0', path])
    try:
        return int(r.stdout.strip().split(',')[0])
    except ValueError:
        return 0


# --------------------------------------------------------------------------------------------
# Encoders
# --------------------------------------------------------------------------------------------

# Elementary-stream outputs, because the feature parsers (codec_features: patched libde265,
# libvpx, libaom, VVdeC) read these formats.
ENCODERS = {
    'libx265':    {'codec': 'hevc', 'ext': '.265'},
    'libvpx-vp9': {'codec': 'vp9',  'ext': '.ivf'},
    'libaom-av1': {'codec': 'av1',  'ext': '.ivf'},
    'libsvtav1':  {'codec': 'av1',  'ext': '.ivf'},
    'libvvenc':   {'codec': 'vvc',  'ext': '.266'},
}

# Speed settings. They change the encoder's decisions (and so the features), so keep them fixed
# for the whole study once chosen. Values picked for a CPU-limited Colab; see docs/encoding.md.
PRESETS = {
    'libx265': 'medium',      # x265 --preset
    'libvpx-vp9': 2,          # -deadline good -cpu-used N
    'libaom-av1': 6,          # -usage good -cpu-used N
    'libsvtav1': 8,           # --preset N
    'libvvenc': 'faster',     # vvenc preset
}


def gop_frames(fps: Fraction | str, gop_seconds: float) -> int:
    return max(1, int(round(float(Fraction(fps)) * gop_seconds)))


def encoder_args(enc: str, gop: int, rate: tuple, presets: dict = PRESETS) -> list[str]:
    """FFmpeg output options for one encoder.

    rate = ('qp', q) for a fixed quantiser (adaptive quantisation off), or ('kbps', k) for
    single-pass rate control at k kbit/s (CBR-like where the encoder offers it).
    """
    mode, val = rate
    if mode not in ('qp', 'kbps'):
        raise ValueError(rate)
    p = presets[enc]
    if enc == 'libx265':
        xp = [f'keyint={gop}', f'min-keyint={gop}', 'scenecut=0', 'bframes=0', 'open-gop=0', 'log-level=error']
        a = ['-c:v', 'libx265', '-preset', str(p)]
        if mode == 'qp':
            xp.append('aq-mode=0')
            a += ['-qp', str(val)]
        else:
            xp += [f'vbv-maxrate={val}', f'vbv-bufsize={val}']
            a += ['-b:v', f'{val}k']
        return a + ['-x265-params', ':'.join(xp)]
    if enc == 'libvpx-vp9':
        a = ['-c:v', 'libvpx-vp9', '-deadline', 'good', '-cpu-used', str(p), '-row-mt', '1',
             '-g', str(gop), '-keyint_min', str(gop), '-lag-in-frames', '0', '-auto-alt-ref', '0']
        if mode == 'qp':
            return a + ['-aq-mode', '0', '-b:v', '0', '-crf', str(val), '-qmin', str(val), '-qmax', str(val)]
        return a + ['-b:v', f'{val}k', '-minrate', f'{val}k', '-maxrate', f'{val}k', '-bufsize', f'{val}k']
    if enc == 'libaom-av1':
        a = ['-c:v', 'libaom-av1', '-usage', 'good', '-cpu-used', str(p), '-row-mt', '1',
             '-g', str(gop), '-keyint_min', str(gop), '-lag-in-frames', '0', '-auto-alt-ref', '0']
        if mode == 'qp':
            return a + ['-aq-mode', '0', '-b:v', '0', '-crf', str(val), '-qmin', str(val), '-qmax', str(val),
                        '-aom-params', 'deltaq-mode=0']
        return a + ['-b:v', f'{val}k', '-minrate', f'{val}k', '-maxrate', f'{val}k', '-bufsize', f'{val}k']
    if enc == 'libsvtav1':
        sp = ['pred-struct=1', 'scd=0']          # 1 = low delay
        a = ['-c:v', 'libsvtav1', '-preset', str(p), '-g', str(gop)]
        if mode == 'qp':
            sp += ['rc=0', 'aq-mode=0']
            a += ['-qp', str(val)]
        else:
            sp += ['rc=2']                       # SVT-AV1 allows only CBR in low-delay mode
            a += ['-b:v', f'{val}k']
        return a + ['-svtav1-params', ':'.join(sp)]
    if enc == 'libvvenc':
        # vvenc's low-delay GOP needs GOPSize=8 with PicReordering=0, and only accepts
        # DecodingRefreshType=none there; IntraPeriod then gives an intra (IRAP) picture every `gop` frames.
        vp = ['GOPSize=8', 'PicReordering=0', 'DecodingRefreshType=none', f'IntraPeriod={gop}']
        a = ['-c:v', 'libvvenc', '-preset', str(p)]
        if mode == 'qp':
            a += ['-qp', str(val), '-qpa', '0']
        else:
            a += ['-b:v', f'{val}k']
        return a + ['-vvenc-params', ':'.join(vp)]
    raise KeyError(enc)


ENCODE_TIMEOUT_S = 3600      # one clip; a hanging encoder must not stop an overnight run


def encode(src, dst, enc: str, gop: int, rate: tuple, fps, presets: dict = PRESETS, threads: int | None = None) -> dict:
    # '-r' before '-i' makes FFmpeg read the normalised clip as exactly `fps` frames per second, one
    # output frame per input frame. Without it FFmpeg can guess another rate from the MKV timestamps
    # (e.g. 23.5 for a 4.7 fps clip) and duplicate frames.
    fps = Fraction(str(fps))
    cmd = [FFMPEG, '-nostdin', '-hide_banner', '-loglevel', 'error', '-y', '-r', f'{fps.numerator}/{fps.denominator}',
           '-i', src, '-map', '0:v:0', '-an', '-fps_mode', 'passthrough']
    if threads:
        cmd += ['-threads', str(threads)]
    cmd += encoder_args(enc, gop, rate, presets)
    cmd += [dst]
    # An encoder that crashes (killed by a signal, no message) gets a second try, then one with a single thread.
    crashed = []
    for attempt in (cmd, cmd, cmd[:-1] + ['-threads', '1', dst]):
        t0 = time.time()
        r = run(attempt, timeout=ENCODE_TIMEOUT_S)
        dt = time.time() - t0
        if r.returncode == 0 and Path(dst).exists() and Path(dst).stat().st_size > 0:
            cmd = attempt
            break
        crashed.append(r.returncode)
        # ffmpeg itself reports ordinary errors with a message; those would only repeat
        if r.stderr.strip() and r.returncode > 0 and r.returncode < 128:
            break
    else:
        r.stderr = r.stderr or '(no message)'
    if r.returncode or not Path(dst).exists() or Path(dst).stat().st_size == 0:
        raise RuntimeError(f'{enc} failed (return codes {crashed}; negative = killed by that signal): '
                           f'{r.stderr.strip()[-2000:]}')
    return {'encode_s': round(dt, 2), 'cmd': ' '.join(str(c) for c in cmd[1:])}


# --------------------------------------------------------------------------------------------
# Checks and measurements
# --------------------------------------------------------------------------------------------

def check_low_delay(path, codec: str, gop: int) -> dict:
    """Check that a bitstream has no picture reordering and intra pictures every `gop` frames.

    HEVC/VVC: the largest sps_/dpb_max_num_reorder_pics must be 0.
    VP9/AV1:  no hidden frames (show_frame = 0) and no show_existing_frame = 1, which is how
              these codecs code alt-ref / out-of-order frames.
    Uses FFmpeg's trace_headers bitstream filter (header parsing only, no decoding).
    """
    r = run([FFMPEG, '-nostdin', '-hide_banner', '-loglevel', 'trace', '-i', path, '-map', '0:v:0',
             '-c', 'copy', '-bsf:v', 'trace_headers', '-f', 'null', '-'])
    txt = r.stderr
    out = {'reorder_max': '', 'hidden_frames': ''}
    if codec in ('hevc', 'vvc'):
        vals = [int(v) for v in re.findall(r'(?:sps|dpb)_max_num_reorder_pics\[\d+\]\s+\S+\s+=\s+(\d+)', txt)]
        out['reorder_max'] = max(vals) if vals else 'not found'
    else:
        hidden = len(re.findall(r'\bshow_frame\s+\S+\s+=\s+0\b', txt))
        existing = len(re.findall(r'\bshow_existing_frame\s+\S+\s+=\s+1\b', txt))
        out['hidden_frames'] = hidden + existing
    # Intra/key pictures from the packet flags (parser level, no decoding).
    p = run([FFPROBE, '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'packet=flags', '-of', 'csv=p=0', path])
    flags = [ln.strip() for ln in p.stdout.splitlines() if ln.strip()]
    keys = [i for i, f in enumerate(flags) if 'K' in f]
    expected = list(range(0, len(flags), gop))
    out['packets'] = len(flags)
    out['keyframes'] = len(keys)
    out['keyframes_ok'] = keys == expected
    ok_reorder = out['reorder_max'] == 0 if codec in ('hevc', 'vvc') else out['hidden_frames'] == 0
    out['low_delay_ok'] = bool(ok_reorder and out['keyframes_ok'])
    return out


def measure_psnr(dist, ref) -> dict:
    """PSNR of the decoded bitstream against the normalised clip, pairing frames by index.

    Frames are paired by index (setpts=N), not by timestamp, because raw .265/.266 streams may not
    carry the frame rate. The decoded picture is converted to 8-bit yuv420p first (vvenc codes in 10 bit).
    """
    graph = ('[0:v]settb=1,setpts=N,format=yuv420p[d];[1:v]settb=1,setpts=N,format=yuv420p[r];'
             '[d][r]psnr=shortest=1')
    r = run([FFMPEG, '-nostdin', '-hide_banner', '-loglevel', 'info', '-i', dist, '-i', ref,
             '-lavfi', graph, '-f', 'null', '-'])
    m = re.search(r'PSNR y:([\d.inf]+) u:([\d.inf]+) v:([\d.inf]+) average:([\d.inf]+)', r.stderr)
    if not m:
        return {'psnr_y': '', 'psnr_avg': '', 'psnr_error': r.stderr.strip()[-300:]}
    return {'psnr_y': m.group(1), 'psnr_avg': m.group(4), 'psnr_error': ''}


# --------------------------------------------------------------------------------------------
# Rate levels
# --------------------------------------------------------------------------------------------

# Rate levels L1..L4. In 'qp' mode the anchor is libx265 at the HEVC common-test-condition QPs
# (22, 27, 32, 37); the other encoders get the quantiser that gives the same total bitrate on a
# calibration set (see calibrate_qp). Until calibration has been run these placeholders are used
# and are NOT bitrate-matched.
ANCHOR_ENCODER = 'libx265'
ANCHOR_QPS = [22, 27, 32, 37]
PLACEHOLDER_QP_TABLE = {enc: list(ANCHOR_QPS) for enc in ENCODERS}

# Quantiser search ranges for calibration (FFmpeg option scales).
QP_RANGE = {'libx265': (0, 51), 'libvpx-vp9': (0, 63), 'libaom-av1': (0, 63), 'libsvtav1': (1, 63), 'libvvenc': (0, 63)}

# Rate levels for 'bitrate' mode, in bits per pixel per frame; kbps = bpp * W * H * fps / 1000.
DEFAULT_BPP_LEVELS = [0.2, 0.1, 0.05, 0.025]


def rate_levels(mode: str, enc: str, width: int, height: int, fps, qp_table: dict | None = None,
                bpp_levels=DEFAULT_BPP_LEVELS) -> list[tuple[str, tuple]]:
    """[(level_tag, rate), ...] for one encoder and clip."""
    if mode == 'qp':
        table = qp_table or PLACEHOLDER_QP_TABLE
        return [(f'L{i + 1}', ('qp', int(q))) for i, q in enumerate(table[enc])]
    if mode == 'bitrate':
        f = float(Fraction(fps))
        return [(f'L{i + 1}', ('kbps', max(1, int(round(b * width * height * f / 1000))))) for i, b in enumerate(bpp_levels)]
    raise ValueError(mode)


def _search_q(rate, known: dict, target: float, lo0: int, hi0: int, tol: float) -> int:
    """Quantiser in [lo0, hi0] whose rate is closest to target in log terms. known: {q: rate} measured so far."""
    known = dict(known)
    miss = lambda q: abs(math.log(known[q] / target))
    probes = 0
    while True:
        if known:
            best = min(known, key=miss)
            if miss(best) <= tol:
                return best
        # rate(lo) >= target > rate(hi); lo0 - 1 and hi0 + 1 stand for "not measured on that side"
        lo = max((q for q, r in known.items() if r >= target), default=lo0 - 1)
        hi = min((q for q, r in known.items() if r < target and q > lo), default=hi0 + 1)
        if hi - lo <= 1:
            return min((q for q in (lo, hi) if q in known), key=miss)
        if not known or probes >= 4:
            q = (lo + hi) // 2
        elif lo in known and hi in known:
            q = lo + round((hi - lo) * math.log(known[lo] / target) / math.log(known[lo] / known[hi]))
        else:                               # only one side measured: about 11% bitrate per quantiser step
            q0 = lo if lo in known else hi
            q = q0 + round(math.log(known[q0] / target) / 0.11)
        q = min(max(q, lo + 1), hi - 1)
        known[q] = rate(q)
        probes += 1


def _estimate_q(known: dict, target: float, lo0: int, hi0: int, default: int) -> int:
    """Quantiser for `target` read off the measured points (log-bitrate linear in the quantiser), without encoding."""
    if len(known) < 2:
        return min(max(default, lo0), hi0)
    pts = sorted(known.items())
    a, b = next(((p, q) for p, q in zip(pts, pts[1:]) if q[1] <= target), pts[-2:])
    slope = math.log(a[1] / b[1]) / (b[0] - a[0])
    q = a[0] + math.log(a[1] / target) / slope if slope > 0 else default
    return min(max(int(round(q)), lo0), hi0)


def calibrate_qp(norm_clips: list[dict], encoders, scratch, gop_seconds: float = 1.0,
                 anchor=ANCHOR_ENCODER, anchor_qps=ANCHOR_QPS, presets: dict = PRESETS, log=print,
                 cache_path=None, tol: float = 0.03) -> dict:
    """Find, for each encoder, the fixed quantiser whose total bitrate on the calibration clips is
    closest (in log-rate) to the anchor's at each anchor QP.

    norm_clips: [{'path': normalised clip, 'fps': '25/1', 'frames': N}, ...]
    Assumes bitrate falls monotonically as the quantiser rises (checked: a warning is logged if not).
    The next quantiser to try is predicted from the measured points (log-bitrate is nearly linear in the
    quantiser). The search stops at a quantiser within `tol` of the target, or when the two neighbouring
    quantisers around the target are both measured.
    cache_path: JSON file updated after every encode pass, so an interrupted calibration continues where it
    stopped. It is ignored when the clips, the intra period or an encoder's preset differ from the current ones.
    Returns {'table': {enc: [q per level]}, 'details': {...}}.
    """
    scratch = Path(scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    total_s = sum(c['frames'] / float(Fraction(c['fps'])) for c in norm_clips)
    setup = {'clips': [[c.get('clip', Path(c['path']).name), str(c['fps']), int(c['frames'])] for c in norm_clips],
             'gop_seconds': gop_seconds, 'ffmpeg': ffmpeg_version()}
    cache: dict[tuple, float] = {}
    if cache_path and Path(cache_path).exists():
        try:
            old = json.loads(Path(cache_path).read_text())
        except ValueError:          # cut off while being written
            old = {}
        if old.get('setup') == setup:
            cache = {(e, int(q)): r for e, p, q, r in old['passes'] if p == str(presets.get(e))}
            log(f'  continuing: {len(cache)} passes already measured')

    def kbps(enc, q):
        if (enc, q) in cache:
            return cache[(enc, q)]
        bits = 0
        for i, c in enumerate(norm_clips):
            out = scratch / f'cal_{enc}_{q}_{i}{ENCODERS[enc]["ext"]}'
            encode(c['path'], out, enc, gop_frames(c['fps'], gop_seconds), ('qp', q), c['fps'], presets)
            bits += out.stat().st_size * 8
            out.unlink()
        cache[(enc, q)] = bits / total_s / 1000
        log(f'  {enc} q={q}: {cache[(enc, q)]:.1f} kbps')
        if cache_path:
            tmp = Path(f'{cache_path}.part')
            tmp.write_text(json.dumps({'setup': setup, 'passes': [[e, str(presets[e]), k, r]
                                                                  for (e, k), r in cache.items()]}))
            os.replace(tmp, cache_path)
        return cache[(enc, q)]

    targets = [kbps(anchor, q) for q in anchor_qps]
    table = {anchor: list(anchor_qps)}
    estimated: dict[str, list] = {}         # levels whose search stopped on an encoder failure
    details = {anchor: {str(q): t for q, t in zip(anchor_qps, targets)}}
    for enc in encoders:
        if enc == anchor:
            continue
        lo0, hi0 = QP_RANGE[enc]
        qs = []
        for i, t in enumerate(targets):
            measured = lambda: {q: r for (e, q), r in cache.items() if e == enc}
            try:
                qs.append(_search_q(lambda q: kbps(enc, q), measured(), t, lo0, hi0, tol))
            except (RuntimeError, subprocess.TimeoutExpired) as ex:
                # one crashing encoder must not stop the others: estimate this level and go on
                qs.append(_estimate_q(measured(), t, lo0, hi0, anchor_qps[i]))
                estimated.setdefault(enc, []).append(f'L{i + 1}')
                log(f'WARNING: {enc} L{i + 1}: quantiser {qs[-1]} is estimated, not measured, because: {ex}')
        rates = sorted((q, r) for (e, q), r in cache.items() if e == enc)
        if any(r2 > r1 * 1.001 for (_, r1), (_, r2) in zip(rates, rates[1:])):
            log(f'WARNING: {enc} bitrate is not monotonic in q on this set: {rates}')
        table[enc] = qs
        details[enc] = {str(q): r for q, r in rates}
    return {'table': table, 'anchor': anchor, 'anchor_qps': list(anchor_qps),
            'estimated': estimated, 'target_kbps': targets, 'details_kbps': details, 'calibration_seconds': total_s,
            'gop_seconds': gop_seconds, 'presets': {k: presets[k] for k in table}}


# --------------------------------------------------------------------------------------------
# Manifests, clip selection, job runner
# --------------------------------------------------------------------------------------------

def read_manifest(path) -> list[dict]:
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def select_clips(rows, labels=None, subsets=None, clip_ids=None, limit=None, skip_errors=True):
    out = []
    for r in rows:
        if skip_errors and r.get('error'):
            continue
        if labels and r.get('label') not in labels:
            continue
        if subsets and r.get('subset') not in subsets:
            continue
        if clip_ids and r.get('clip_id') not in clip_ids and r.get('rel_path') not in clip_ids:
            continue
        out.append(r)
    return out[:limit] if limit else out


def clip_slug(rel_path: str) -> str:
    stem = str(Path(rel_path).with_suffix(''))
    return re.sub(r'[^A-Za-z0-9._-]+', '_', stem.replace('/', '__')).strip('_')


LOG_FIELDS = [
    'profile', 'dataset', 'clip_id', 'rel_path', 'label', 'subset', 'encoder', 'codec', 'level', 'rate_mode',
    'qp', 'target_kbps', 'out_rel_path', 'width', 'height', 'fps', 'frames', 'gop', 'start_s', 'max_seconds',
    'bytes', 'kbps', 'bpp', 'psnr_y', 'psnr_avg', 'encode_s', 'packets', 'keyframes', 'reorder_max',
    'hidden_frames', 'low_delay_ok', 'frames_ok', 'preset', 'ffmpeg_version', 'finished_utc', 'cmd',
    'start_frame', 'end_frame',
]
NORM_FIELDS = ['profile', 'dataset', 'clip_id', 'rel_path', 'src_codec', 'src_w', 'src_h', 'src_pix_fmt', 'src_fps',
               'width', 'height', 'fps', 'frames', 'start_s', 'max_seconds', 'filter', 'normalise_s', 'finished_utc',
               'start_frame', 'end_frame']


def append_row(path, fields, row):
    path = Path(path)
    new = not path.exists() or path.stat().st_size == 0
    if not new:     # keep the columns of an existing log (written by an older version), so rows stay aligned
        with open(path, newline='') as f:
            fields = next(csv.reader(f), None) or fields
    with open(path, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        if new:
            w.writeheader()
        w.writerow(row)
        f.flush()
        os.fsync(f.fileno())


def done_jobs(log_path) -> dict:
    """{out_rel_path: its last log row}. A bitstream that was encoded again has several rows; the last one counts."""
    if not Path(log_path).exists():
        return {}
    with open(log_path, newline='') as f:
        return {r['out_rel_path']: r for r in csv.DictReader(f)}


def same_settings(rec: dict, rate_mode: str, rate: tuple, preset, gop_seconds: float, start_s: float,
                  max_seconds: float | None) -> bool:
    """Was the logged bitstream made with the current settings? If not, run_jobs encodes it again (for example
    the 5 s clips of a smoke test, once MAX_SECONDS is raised)."""
    num = lambda v, default: float(v) if str(v if v is not None else '').strip() else default
    if rec.get('rate_mode') != rate_mode or str(rec.get('preset')) != str(preset):
        return False
    if rate_mode == 'qp' and num(rec.get('qp'), None) != float(rate[1]):
        return False
    if int(rec['gop']) != gop_frames(rec['fps'], gop_seconds) or num(rec.get('start_s'), 0.0) != float(start_s):
        return False
    old, new = num(rec.get('max_seconds'), math.inf), num(max_seconds, math.inf)
    # a clip shorter than both limits was not cut by either, so changing the limit changes nothing
    fps = float(Fraction(rec['fps']))
    return old == new or (int(rec['frames']) + 1) / fps < min(old, new)


def ffmpeg_version() -> str:
    r = run([FFMPEG, '-version'])
    return r.stdout.splitlines()[0] if r.stdout else 'unknown'


_VERSION_PATTERNS = {
    'libx265': r'HEVC encoder version (\S+)',
    'libvpx-vp9': r'\[libvpx-vp9 @ [^\]]+\] (v\S+)',
    'libaom-av1': r'\[libaom-av1 @ [^\]]+\] (v\S+)',
    'libsvtav1': r'SVT-AV1 Encoder Lib (v\S+)',
    'libvvenc': r'libvvenc version: (\S+)',
}


def encoder_versions() -> dict:
    """Library version of each encoder, read from its log line on a 1-frame test encode."""
    out = {}
    for enc, pat in _VERSION_PATTERNS.items():
        r = run([FFMPEG, '-nostdin', '-hide_banner', '-loglevel', 'verbose', '-f', 'lavfi',
                 '-i', 'testsrc2=size=64x64:rate=1:duration=1', '-c:v', enc, '-f', 'null', '-'])
        m = re.search(pat, r.stderr)
        out[enc] = m.group(1) if m else ('MISSING' if r.returncode else 'unknown')
    return out


def run_jobs(dataset: str, rows, raw_root, out_root, scratch, profile: NormProfile, encoders,
             rate_mode: str = 'qp', qp_table: dict | None = None, bpp_levels=DEFAULT_BPP_LEVELS, levels=None,
             gop_seconds: float = 1.0, start_s: float | str = 0.0, max_seconds: float | None = None,
             presets: dict = PRESETS, psnr: bool = True, verify: bool = True, keep_normalised: bool = False,
             dry_run: bool = False, log=print) -> dict:
    """Encode every selected clip of one dataset. Safe to re-run: finished jobs are skipped, unless their
    settings (length, start, quantiser, preset, intra period) differ from the current ones; those are encoded again.
    start_s='middle' takes the max_seconds from the middle of each clip (see clip_start).

    Output: <out_root>/<profile>/<dataset>/<encoder>/<level>/<clip_slug><ext>
    Logs:   <out_root>/<profile>/encode_log.csv, normalise_log.csv
    """
    raw_root, out_root, scratch = Path(raw_root), Path(out_root), Path(scratch)
    base = out_root / profile.name
    base.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    log_path, norm_log = base / 'encode_log.csv', base / 'normalise_log.csv'
    done = done_jobs(log_path)
    ver = ffmpeg_version()
    if rate_mode == 'qp' and qp_table is None:
        log('WARNING: no calibrated qp_table given; using placeholder QPs that are NOT bitrate-matched across encoders')
    stats = {'clips': 0, 'encoded': 0, 'skipped': 0, 'failed': 0, 'not_low_delay': 0}
    for row in rows:
        rel = row['rel_path']
        slug = clip_slug(rel)
        start = clip_start(row, start_s, max_seconds)
        stats['clips'] += 1
        norm = scratch / 'normalised' / profile.name / dataset / f'{slug}.mkv'
        ninfo = None
        for enc in encoders:
            for li, (lvl, rate) in enumerate(_levels_for(rate_mode, enc, row, qp_table, bpp_levels)):
                if levels and lvl not in levels:
                    continue
                out_rel = f'{dataset}/{enc}/{lvl}/{slug}{ENCODERS[enc]["ext"]}'
                out = base / out_rel
                if out_rel in done and out.exists() and same_settings(
                        done[out_rel], rate_mode, rate, presets[enc], gop_seconds, start, max_seconds):
                    stats['skipped'] += 1
                    continue
                if dry_run:
                    log(f'[dry run] would encode {rel} -> {out_rel} {rate}')
                    continue
                try:
                    if ninfo is None:
                        t0 = time.time()
                        ninfo = normalise_row(row, dataset, raw_root, norm, profile, start, max_seconds)
                        ninfo['normalise_s'] = round(time.time() - t0, 2)
                        append_row(norm_log, NORM_FIELDS, {**ninfo, 'profile': profile.name, 'dataset': dataset,
                                                           'clip_id': row.get('clip_id', ''), 'rel_path': rel,
                                                           'finished_utc': _utc()})
                        log(f'{dataset}/{rel}: {ninfo["src_w"]}x{ninfo["src_h"]} {ninfo["src_codec"]} -> '
                            f'{ninfo["width"]}x{ninfo["height"]} @ {ninfo["fps"]}, {ninfo["frames"]} frames')
                    w, h, fps, frames = ninfo['width'], ninfo['height'], ninfo['fps'], ninfo['frames']
                    gop = gop_frames(fps, gop_seconds)
                    # bitrate-mode targets depend on the normalised size, so recompute them here
                    rate = _levels_for(rate_mode, enc, {**row, 'width': w, 'height': h, 'fps': fps},
                                       qp_table, bpp_levels)[li][1]
                    tmp = scratch / 'enc' / out_rel
                    tmp.parent.mkdir(parents=True, exist_ok=True)
                    e = encode(norm, tmp, enc, gop, rate, fps, presets)
                    rec = {'profile': profile.name, 'dataset': dataset, 'clip_id': row.get('clip_id', ''), 'rel_path': rel,
                           'label': row.get('label', ''), 'subset': row.get('subset', ''), 'encoder': enc,
                           'codec': ENCODERS[enc]['codec'], 'level': lvl, 'rate_mode': rate_mode,
                           'qp': rate[1] if rate[0] == 'qp' else '', 'target_kbps': rate[1] if rate[0] == 'kbps' else '',
                           'out_rel_path': out_rel, 'width': w, 'height': h, 'fps': fps, 'frames': frames, 'gop': gop,
                           'start_s': start, 'max_seconds': max_seconds or '', 'preset': presets[enc],
                           'start_frame': ninfo.get('start_frame', ''), 'end_frame': ninfo.get('end_frame', ''),
                           'ffmpeg_version': ver, **e}
                    size = tmp.stat().st_size
                    secs = frames / float(Fraction(fps))
                    rec.update(bytes=size, kbps=round(size * 8 / secs / 1000, 3),
                               bpp=round(size * 8 / (frames * w * h), 5))
                    if verify:
                        chk = check_low_delay(tmp, ENCODERS[enc]['codec'], gop)
                        rec.update({k: chk[k] for k in ('packets', 'keyframes', 'reorder_max', 'hidden_frames', 'low_delay_ok')})
                        rec['frames_ok'] = chk['packets'] == frames
                        if not chk['low_delay_ok'] or not rec['frames_ok']:
                            stats['not_low_delay'] += 1
                            log(f'  CHECK {out_rel}: {chk}, normalised frames={frames}')
                    if psnr:
                        rec.update({k: v for k, v in measure_psnr(tmp, norm).items() if k != 'psnr_error'})
                    out.parent.mkdir(parents=True, exist_ok=True)
                    part = out.with_name(out.name + '.part')
                    shutil.copyfile(tmp, part)
                    os.replace(part, out)
                    tmp.unlink()
                    rec['finished_utc'] = _utc()
                    append_row(log_path, LOG_FIELDS, rec)
                    stats['encoded'] += 1
                    log(f'  {enc:11s} {lvl} {rate[0]}={rate[1]}: {rec["kbps"]:.1f} kbps, '
                        f'PSNR-Y {rec.get("psnr_y", "")}, {e["encode_s"]} s')
                except Exception as ex:  # keep going with the other jobs; the failure is printed
                    stats['failed'] += 1
                    log(f'  FAILED {out_rel}: {ex}')
        if ninfo is not None and not keep_normalised and norm.exists():
            norm.unlink()
    return stats


def source_path(row, dataset, raw_root) -> Path:
    """Source video of a manifest row. Clip manifests (e.g. FLAME 2 labelled clips) point at a frame range of
    another dataset's video through the columns src_dataset and src_rel_path."""
    return Path(raw_root) / (row.get('src_dataset') or dataset) / (row.get('src_rel_path') or row['rel_path'])


def clip_start(row, start_s: float | str, max_seconds: float | None) -> float:
    """Start of the cut in seconds. 'middle' centres the cut in the clip, using the manifest's duration_s: the label
    describes the whole clip, and several clips (e.g. KMU outdoor flames) begin before the fire is lit. Rows with a
    frame range (FLAME 2 labelled clips) are labelled frame by frame, so they always start at their first frame."""
    if start_s != 'middle':
        return float(start_s)
    if 'frames' in clip_cut(row) or not max_seconds:
        return 0.0
    try:
        return round(max(0.0, (float(row.get('duration_s') or 0) - max_seconds) / 2), 2)
    except ValueError:
        return 0.0


def normalise_row(row, dataset, raw_root, dst, profile: NormProfile, start_s: float | str = 0.0,
                  max_seconds: float | None = None) -> dict:
    """normalise() for one manifest row, applying its frame range and crop if it has them."""
    cut = clip_cut(row)
    src = source_path(row, dataset, raw_root)
    if cut:
        return normalise(src, dst, profile, max_seconds=max_seconds, frames=cut.get('frames'), crop=cut.get('crop'))
    return normalise(src, dst, profile, clip_start(row, start_s, max_seconds), max_seconds)


def clip_cut(row) -> dict:
    """Frame range / crop given in a manifest row (columns start_frame, end_frame, crop_x/y/w/h), if any."""
    cut = {}
    if str(row.get('start_frame', '')).strip() not in ('', 'None'):
        cut['frames'] = (int(row['start_frame']), int(row['end_frame']))
    if str(row.get('crop_w', '')).strip() not in ('', 'None'):
        cut['crop'] = tuple(int(row[k]) for k in ('crop_x', 'crop_y', 'crop_w', 'crop_h'))
    return cut


def _levels_for(rate_mode, enc, row, qp_table, bpp_levels):
    if rate_mode == 'qp':
        return rate_levels('qp', enc, 0, 0, 1, qp_table=qp_table)
    w, h, fps = row.get('width'), row.get('height'), row.get('fps')
    try:
        w, h = int(float(w)), int(float(h))
        fps = Fraction(str(fps)) if '/' in str(fps) else Fraction(float(fps)).limit_denominator(1001)
    except (TypeError, ValueError):
        w, h, fps = 0, 0, Fraction(1)   # placeholders; recomputed after normalisation
    return rate_levels('bitrate', enc, w, h, fps, bpp_levels=bpp_levels)


def _utc():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


# --------------------------------------------------------------------------------------------
# CLI (for running outside Colab, e.g. on a local machine or UHeM)
# --------------------------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data-root', required=True, help='folder with raw/, manifests/, encoded/')
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--profile', default='native1080', choices=sorted(PROFILES))
    ap.add_argument('--encoders', default=','.join(ENCODERS))
    ap.add_argument('--rate-mode', default='qp', choices=['qp', 'bitrate'])
    ap.add_argument('--qp-table', help='qp_table.json written by calibration (qp mode)')
    ap.add_argument('--levels', help='e.g. L1,L3')
    ap.add_argument('--labels', help='e.g. positive,negative')
    ap.add_argument('--limit', type=int)
    ap.add_argument('--max-seconds', type=float)
    ap.add_argument('--gop-seconds', type=float, default=1.0)
    ap.add_argument('--scratch', default='/tmp/codecfire_scratch')
    ap.add_argument('--ffmpeg')
    ap.add_argument('--no-psnr', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args(argv)
    if a.ffmpeg:
        set_ffmpeg(a.ffmpeg)
    root = Path(a.data_root)
    rows = select_clips(read_manifest(root / 'manifests' / f'{a.dataset}_manifest.csv'),
                        labels=a.labels.split(',') if a.labels else None, limit=a.limit)
    table = json.load(open(a.qp_table))['table'] if a.qp_table else None
    stats = run_jobs(a.dataset, rows, root / 'raw', root / 'encoded', a.scratch, PROFILES[a.profile],
                     a.encoders.split(','), a.rate_mode, qp_table=table,
                     levels=a.levels.split(',') if a.levels else None, gop_seconds=a.gop_seconds,
                     max_seconds=a.max_seconds, psnr=not a.no_psnr, dry_run=a.dry_run)
    print(stats)
    return 0 if stats['failed'] == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
