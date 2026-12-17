"""VP9 compressed-domain parser.

Runs tools/vp9/build/vp9_dump (libvpx v1.17.0 + codec-fire patch, built by
tools/vp9/build.sh) on an IVF file and turns its records into `Frame` objects.
See docs/codec_parsers.md.
"""

from __future__ import annotations

import os
import shutil
from typing import Iterator, Optional

import numpy as np

from .base import PRED_INTER, PRED_INTRA, PRED_SKIP, CompressedDomainParser, Frame
from .records import check_counts, read_records, run_dump

_HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_BINARY = os.path.join(_HERE, os.pardir, "tools", "vp9", "build", "vp9_dump")
FORMAT_VERSION = 1

KEY_FRAME, INTER_FRAME = 0, 1
INTRA_FRAME = 0   # ref_frame values: LAST_FRAME = 1, GOLDEN_FRAME = 2, ALTREF_FRAME = 3; -1 = none


def build_frame(fv, tabs, display_index: int) -> Frame:
    b = tabs["B"]
    inter = b["is_inter"] == 1
    cu = {k: v for k, v in b.items()}
    cu["pred"] = np.where(inter, np.where(b["skip"] == 1, PRED_SKIP, PRED_INTER), PRED_INTRA)
    cu["qp"] = b["qindex"]                      # VP9 qindex, 0..255 (not an HEVC QP)
    cu["rect"] = (b["w"] != b["h"]).astype(np.int64)
    cu["bits"] = b["bits"].astype(float)       # mode info + coefficients of the block

    p = tabs["P"]
    pu = {k: v for k, v in p.items()}
    ref_out = np.array([fv[f"ref_out{r}"] for r in (1, 2, 3)])
    m = len(pu["x"])
    sx, sy, cnt = np.zeros(m), np.zeros(m), np.zeros(m)
    for i in (0, 1):
        ref = pu[f"ref{i}"]
        used = ref > INTRA_FRAME
        refo = np.where(used, ref_out[np.clip(ref - 1, 0, 2)], -1)
        dist = (display_index - refo).astype(float)
        ok = used & (refo >= 0) & (dist != 0)
        sx[ok] += pu[f"mv{i}_col"][ok] / 8.0 / dist[ok]
        sy[ok] += pu[f"mv{i}_row"][ok] / 8.0 / dist[ok]
        cnt[ok] += 1
        pu[f"ref_dist{i}"] = np.where(used & (refo >= 0), display_index - refo, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        pu["mv_x"] = np.where(cnt > 0, sx / np.maximum(cnt, 1), np.nan)
        pu["mv_y"] = np.where(cnt > 0, sy / np.maximum(cnt, 1), np.nan)
    pu["compound"] = (pu["ref1"] > INTRA_FRAME).astype(np.int64)

    t = tabs["T"]
    coded = t["eob"] > 0
    tu = {k: v[coded] for k, v in t.items()}
    tu["c_idx"] = tu["plane"]
    tu["n_coeff"] = tu["nnz"]
    tu["sum_abs_level"] = tu["sum_abs"]
    tu["bits"] = tu["bits"].astype(float)

    if fv["frame_type"] == KEY_FRAME or fv["intra_only"]:
        frame_type = "I"
    else:
        used_refs = set(int(r) for r in np.concatenate([pu["ref0"], pu["ref1"]]) if r > 0)
        frame_type = "B" if any(ref_out[r - 1] > display_index for r in used_refs) else "P"

    meta = dict(fv)
    meta["n_txb_zero"] = int((~coded).sum())
    return Frame(display_index=display_index, decode_index=fv["dec_idx"], poc=display_index,
                 frame_type=frame_type, width=fv["width"], height=fv["height"],
                 coded_bytes=fv["coded_bytes"], tables={"cu": cu, "pu": pu, "tu": tu}, meta=meta)


def parse_records(lines) -> Iterator[Frame]:
    for kind, item in read_records(lines, FORMAT_VERSION, "vp9_dump"):
        if kind == "show_existing":
            raise NotImplementedError(
                "stream uses show_existing_frame (hidden/alt-ref frames); only low-delay streams "
                "without hidden frames are supported (see docs/encoding.md)")
        fv = item.values
        check_counts(item, (("n_blk", "B"), ("n_pred", "P"), ("n_txb", "T")))
        if fv["show_frame"] != 1:
            raise NotImplementedError(
                f"frame {fv['dec_idx']} is not shown (hidden alt-ref frame); only low-delay "
                "streams without hidden frames are supported (encode with -auto-alt-ref 0)")
        yield build_frame(fv, item.tables, fv["out_idx"])


class VP9Parser(CompressedDomainParser):
    codec = "vp9"

    def __init__(self, binary: Optional[str] = None):
        self.binary = binary or os.environ.get("VP9_DUMP") or DEFAULT_BINARY
        if not (os.path.isfile(self.binary) or shutil.which(self.binary)):
            raise FileNotFoundError(f"vp9_dump not found at {self.binary}; run tools/vp9/build.sh")

    def version(self) -> Optional[str]:
        return "libvpx 1.17.0 + codec-fire patch (vp9_dump format %d)" % FORMAT_VERSION

    def frames(self, path: str) -> Iterator[Frame]:
        """Decode a VP9 IVF file. For WebM/MKV input: ffmpeg -i in.webm -c:v copy -f ivf out.ivf"""
        yield from parse_records(run_dump([self.binary, path], "vp9_dump"))
