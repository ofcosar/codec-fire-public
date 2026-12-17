"""Synthetic VP9 / AV1 / VVC test clips with known content motion.

The pictures are the ones of tests/make_synthetic.py (a seeded random texture
shifted by a known whole number of pixels per frame). They are encoded with the
study's own encoder settings (codecfire.encode.encoder_args: low delay, intra
period GOP, fixed QP or one-pass rate control), so the parsers are tested on
exactly the kind of bitstream the pipeline writes.

    python tests/make_synthetic_codecs.py OUT_DIR [ENCODER ...]

FFmpeg is codecfire.encode.FFMPEG (env CODECFIRE_FFMPEG); encoders it lacks are skipped.
"""

import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

import make_synthetic  # noqa: E402
from codecfire import encode as E  # noqa: E402

FPS = 25
GOP = 10

# fixed quantiser per encoder in qp mode (libvpx/libaom: 0..63 scale, SVT-AV1: 0..63, vvenc: 0..63)
QP = {"libvpx-vp9": 30, "libaom-av1": 30, "libsvtav1": 35, "libvvenc": 32}

# name: (width, height, frames, dx, dy, rate)
CLIPS = {
    # the proposal's setting: low delay, fixed QP
    "pan": (320, 240, 20, 3, 1, "qp"),
    # width/height not multiples of 8 (VVC: conformance window; VP9/AV1: partial blocks)
    "odd": (330, 186, 10, -2, 2, "qp"),
    # one-pass rate control: the quantiser moves between frames and blocks
    "cbr": (320, 240, 20, 1, 0, "kbps"),
}

EXT = {"libvpx-vp9": ".ivf", "libaom-av1": ".ivf", "libsvtav1": ".ivf", "libvvenc": ".266"}
CODEC = {"libvpx-vp9": "vp9", "libaom-av1": "av1", "libsvtav1": "av1", "libvvenc": "vvc"}


def available_encoders(ffmpeg=None):
    try:
        out = subprocess.run([ffmpeg or E.FFMPEG, "-hide_banner", "-encoders"], capture_output=True,
                             text=True).stdout
    except FileNotFoundError:
        return []
    return [e for e in EXT if f" {e} " in out]


def encoder_options(enc, rate):
    a = E.encoder_args(enc, GOP, ("qp", QP[enc]) if rate == "qp" else ("kbps", 300))
    if enc == "libvvenc":
        a[-1] += ":SEIDecodedPictureHash=1"   # MD5 of every picture, checked by the decoder
    return a


def encode(enc, name, out_dir, extra=None):
    """Encode clip `name` with encoder `enc`; `extra` replaces the encoder options if given."""
    w, h, n, dx, dy, rate = CLIPS[name]
    path = os.path.join(out_dir, f"{name}.{enc}{EXT[enc]}")
    opts = extra if extra is not None else encoder_options(enc, rate)
    fmt = "ivf" if EXT[enc] == ".ivf" else "vvc"
    cmd = [E.FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
           "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-",
           *opts, "-f", fmt, path]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    for y, u, v in make_synthetic.frames(w, h, n, dx, dy, make_synthetic.SEED):
        p.stdin.write(y.tobytes()); p.stdin.write(u.tobytes()); p.stdin.write(v.tobytes())
    p.stdin.close()
    err = p.stderr.read().decode(errors="replace")
    if p.wait() != 0:
        raise RuntimeError(f"ffmpeg failed for {enc} {name}: {err[-2000:]}")
    return path


def main(out_dir, encoders=None):
    os.makedirs(out_dir, exist_ok=True)
    for enc in encoders or available_encoders():
        for name in CLIPS:
            print(encode(enc, name, out_dir))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "synthetic_codecs", sys.argv[2:] or None)
