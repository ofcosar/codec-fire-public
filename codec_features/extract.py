"""Command line: bitstream -> per-frame grid features (.npz).

    python -m codec_features.extract --codec hevc clip.265 clip_features.npz [--cell 8]
    python -m codec_features.extract --codec vp9  clip.ivf clip_features.npz
    python -m codec_features.extract --codec av1  clip.ivf clip_features.npz   (libaom or SVT-AV1)
    python -m codec_features.extract --codec vvc  clip.266 clip_features.npz

--codec also accepts the encoder names of codecfire.encode (libx265, libsvtav1, ...).
"""

import argparse
import json
import time

import numpy as np

from . import get_parser
from .grid import video_to_arrays


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bitstream")
    ap.add_argument("out_npz")
    ap.add_argument("--codec", default="hevc", help="hevc, vp9, av1 or vvc (or an encoder name)")
    ap.add_argument("--cell", type=int, default=8, help="grid cell size in luma samples (default 8)")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--no-extra", action="store_true", help="only the channels common to all codecs")
    a = ap.parse_args(argv)

    parser = get_parser(a.codec)
    t0 = time.time()
    arrays = video_to_arrays(parser.frames(a.bitstream), cell=a.cell,
                             extra=not a.no_extra, max_frames=a.max_frames)
    dt = time.time() - t0
    arrays["provenance"] = np.asarray(json.dumps({
        "codec": parser.codec, "tool": parser.version(), "bitstream": a.bitstream,
        "cell": a.cell, "seconds": round(dt, 3)}))
    np.savez_compressed(a.out_npz, **arrays)
    T = len(arrays["frame_poc"])
    print(f"{a.bitstream}: {T} frames, grid {arrays['qp'].shape[1:]} -> {a.out_npz} ({dt:.2f} s)")


if __name__ == "__main__":
    main()
