"""Generate small synthetic x265 test clips with known content motion.

Every clip is made from a smoothed random texture (seeded, so the clips are
reproducible) that is shifted by a known integer number of pixels per frame,
then encoded with FFmpeg's libx265. x265 writes MD5 picture-hash SEIs
(hash=1) so the decoder can check every reconstructed picture, and a CSV log
(csv-log-level=2) with its own per-frame decisions for cross-checking.

    python tests/make_synthetic.py OUT_DIR
"""

import os
import subprocess
import sys

import numpy as np

# name: (width, height, frames, dx, dy, x265 params)
CLIPS = {
    # low-delay P only, constant QP: the proposal's setting
    "pan_p": (320, 240, 20, 3, 1, "bframes=0:qp=27"),
    # B-frames + b-pyramid, to check POC-distance normalisation of MVs
    "pan_b": (320, 240, 20, 3, 1, "bframes=3:b-pyramid=1:qp=27"),
    # size that is not a multiple of 8, so x265 pads and sets a conformance window
    "odd_size": (330, 186, 10, -2, 2, "bframes=0:qp=30"),
    # CRF + adaptive quantisation: QP varies per CU (cu_qp_delta)
    "crf_aq": (320, 240, 12, 1, 0, "bframes=0:crf=28:aq-mode=2"),
}
FPS = 25
SEED = 601


def texture(h, w, seed):
    rng = np.random.default_rng(seed)
    base = rng.random((h // 4 + 2, w // 4 + 2))
    # upsample by 4 with bilinear interpolation -> smooth but strongly textured
    yi = np.linspace(0, base.shape[0] - 1, h)
    xi = np.linspace(0, base.shape[1] - 1, w)
    y0 = np.floor(yi).astype(int); x0 = np.floor(xi).astype(int)
    y1 = np.minimum(y0 + 1, base.shape[0] - 1); x1 = np.minimum(x0 + 1, base.shape[1] - 1)
    fy = (yi - y0)[:, None]; fx = (xi - x0)[None, :]
    t = (base[y0][:, x0] * (1 - fy) * (1 - fx) + base[y0][:, x1] * (1 - fy) * fx +
         base[y1][:, x0] * fy * (1 - fx) + base[y1][:, x1] * fy * fx)
    return (16 + 219 * t).astype(np.uint8)


def frames(w, h, n, dx, dy, seed):
    """Frame k shows the texture window at offset (k*dx, k*dy): content moves by (-dx, -dy)."""
    m = 4 + n * max(abs(dx), abs(dy))
    big = texture(h + 2 * m, w + 2 * m, seed)
    for k in range(n):
        ox, oy = m + k * dx, m + k * dy
        y = big[oy:oy + h, ox:ox + w]
        u = np.full((h // 2, w // 2), 128, np.uint8)
        yield y, u, u


def encode(name, out_dir):
    w, h, n, dx, dy, params = CLIPS[name]
    path = os.path.join(out_dir, name + ".hevc")
    csv = os.path.join(out_dir, name + ".csv")
    x265 = f"{params}:hash=1:csv={csv}:csv-log-level=2:log-level=error"
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
           "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-",
           "-c:v", "libx265", "-preset", "medium", "-x265-params", x265, "-f", "hevc", path]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for y, u, v in frames(w, h, n, dx, dy, SEED):
        p.stdin.write(y.tobytes()); p.stdin.write(u.tobytes()); p.stdin.write(v.tobytes())
    p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError(f"ffmpeg failed for {name}")
    return path


def main(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for name in CLIPS:
        print(encode(name, out_dir))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "synthetic")
