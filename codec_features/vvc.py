"""VVC (H.266) compressed-domain parser.

Runs tools/vvc/build/vvc_dump (VVdeC v3.3.0 + codec-fire patch, built by
tools/vvc/build.sh) on an Annex-B elementary stream (.266) and turns its
records into `Frame` objects. See docs/codec_parsers.md.
"""

from __future__ import annotations

import os
import shutil
from typing import Iterator, Optional

import numpy as np

from .base import PRED_INTER, PRED_INTRA, PRED_SKIP, CompressedDomainParser, Frame
from .records import check_counts, read_records, run_dump

_HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_BINARY = os.path.join(_HERE, os.pardir, "tools", "vvc", "build", "vvc_dump")
FORMAT_VERSION = 1

MODE_INTER, MODE_INTRA, MODE_IBC = 0, 1, 2      # VVdeC PredMode
MV_FRAC = 16.0                                  # VVC stores motion in 1/16 luma sample


def _frame_type(mask: int) -> str:
    # bit (1 << slice_type), VVC slice_type: 0 = B, 1 = P, 2 = I
    return "".join(t for bit, t in ((2, "I"), (1, "P"), (0, "B")) if mask & (1 << bit))


def build_frame(fv, tabs) -> Frame:
    cl, ct = fv["crop_left"], fv["crop_top"]
    poc = fv["poc"]

    c = tabs["C"]
    cu = {k: v for k, v in c.items()}
    cu["x"] = c["x"] - cl
    cu["y"] = c["y"] - ct
    inter = c["pred_mode"] == MODE_INTER
    cu["pred"] = np.where(inter, np.where(c["skip"] == 1, PRED_SKIP, PRED_INTER), PRED_INTRA)
    cu["rect"] = (c["w"] != c["h"]).astype(np.int64)
    cu["bits"] = c["bits"].astype(float)

    p = tabs["P"]
    pu = {k: v for k, v in p.items()}
    pu["x"] = p["x"] - cl
    pu["y"] = p["y"] - ct
    m = len(pu["x"])
    sx, sy, cnt = np.zeros(m), np.zeros(m), np.zeros(m)
    for l in (0, 1):
        used = p[f"ref_idx{l}"] >= 0
        dist = (poc - p[f"ref_poc{l}"]).astype(float)
        ok = used & (dist != 0)
        sx[ok] += p[f"mv{l}_x"][ok] / MV_FRAC / dist[ok]
        sy[ok] += p[f"mv{l}_y"][ok] / MV_FRAC / dist[ok]
        cnt[ok] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        pu["mv_x"] = np.where(cnt > 0, sx / np.maximum(cnt, 1), np.nan)
        pu["mv_y"] = np.where(cnt > 0, sy / np.maximum(cnt, 1), np.nan)

    t = tabs["T"]
    tu = {k: v for k, v in t.items()}
    tu["x"] = t["x"] - cl
    tu["y"] = t["y"] - ct
    ts = t["transform_skip"] == 1                 # levels of transform-skip blocks are not counted (-1)
    tu["n_coeff"] = np.where(ts, 0, t["n_coeff"])
    tu["sum_abs_level"] = np.where(ts, 0, t["sum_abs_level"])
    tu["bits"] = t["bits"].astype(float)

    width = fv["coded_width"] - cl - fv["crop_right"]
    height = fv["coded_height"] - ct - fv["crop_bottom"]
    return Frame(display_index=fv["out_idx"], decode_index=fv["dec_idx"], poc=poc,
                 frame_type=_frame_type(fv["slice_type_mask"]), width=width, height=height,
                 coded_bytes=fv["slice_nal_bytes"], tables={"cu": cu, "pu": pu, "tu": tu}, meta=dict(fv))


def parse_records(lines) -> Iterator[Frame]:
    for kind, item in read_records(lines, FORMAT_VERSION, "vvc_dump"):
        fv = item.values
        check_counts(item, (("n_cu", "C"), ("n_pu", "P"), ("n_tu", "T")))
        if fv["hash_status"] == 2:
            raise ValueError(f"picture POC {fv['poc']}: SEI picture hash mismatch")
        fr = build_frame(fv, item.tables)
        if (fr.width, fr.height) != (fv["out_width"], fv["out_height"]):
            raise ValueError(f"picture POC {fv['poc']}: cropped size {fr.width}x{fr.height} "
                             f"but the decoder output {fv['out_width']}x{fv['out_height']}")
        yield fr


class VVCParser(CompressedDomainParser):
    codec = "vvc"

    def __init__(self, binary: Optional[str] = None, check_hash: bool = True):
        self.binary = binary or os.environ.get("VVC_DUMP") or DEFAULT_BINARY
        if not (os.path.isfile(self.binary) or shutil.which(self.binary)):
            raise FileNotFoundError(f"vvc_dump not found at {self.binary}; run tools/vvc/build.sh")
        self.check_hash = check_hash

    def version(self) -> Optional[str]:
        return "VVdeC 3.3.0 + codec-fire patch (vvc_dump format %d)" % FORMAT_VERSION

    def frames(self, path: str) -> Iterator[Frame]:
        """Decode a VVC Annex-B stream (.266, as written by codecfire.encode / FFmpeg -f vvc).

        For MP4/MKV input: ffmpeg -i in.mp4 -c:v copy -bsf:v vvc_mp4toannexb -f vvc out.266
        """
        cmd = [self.binary, path]
        if not self.check_hash:
            cmd.append("--no-hash")
        yield from parse_records(run_dump(cmd, "vvc_dump"))
