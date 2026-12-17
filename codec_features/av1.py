"""AV1 compressed-domain parser.

Runs tools/av1/build/av1_dump (libaom v3.15.3 + codec-fire patch, built by
tools/av1/build.sh) on an IVF file and turns its records into `Frame` objects.
Works for any AV1 encoder (libaom, SVT-AV1, ...). See docs/codec_parsers.md.
"""

from __future__ import annotations

import os
import shutil
from typing import Iterator, Optional

import numpy as np

from .base import PRED_INTER, PRED_INTRA, PRED_SKIP, CompressedDomainParser, Frame
from .records import check_counts, read_records, run_dump

_HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_BINARY = os.path.join(_HERE, os.pardir, "tools", "av1", "build", "av1_dump")
FORMAT_VERSION = 1

# AV1 enums (libaom av1/common/enums.h)
KEY_FRAME, INTER_FRAME, INTRA_ONLY_FRAME, S_FRAME = 0, 1, 2, 3
INTRA_FRAME = 0          # ref_frame value; LAST_FRAME = 1 ... ALTREF_FRAME = 7
NONE_FRAME = -1
MOTION_MODES = ["SIMPLE_TRANSLATION", "OBMC_CAUSAL", "WARPED_CAUSAL"]


def build_frame(fv, tabs, display_index: int) -> Frame:
    b = tabs["B"]
    n = len(b["x"])
    inter = b["is_inter"] == 1
    pred = np.where(inter, np.where(b["skip_txfm"] == 1, PRED_SKIP, PRED_INTER), PRED_INTRA)

    cu = {k: v for k, v in b.items()}
    cu["pred"] = pred
    cu["qp"] = b["qindex"]                  # AV1 qindex, 0..255 (not an HEVC QP)
    cu["bits"] = b["bits_q3"] / 8.0          # mode info + coefficients of the block
    cu["rect"] = (b["w"] != b["h"]).astype(np.int64)

    # one prediction block per inter block; compound blocks average both vectors
    ref_out = np.array([fv[f"ref_out{r}"] for r in range(1, 8)])
    pu = {k: b[k][inter] for k in ("x", "y", "w", "h", "ref0", "ref1", "mv0_row", "mv0_col",
                                   "mv1_row", "mv1_col", "motion_mode", "skip_txfm")}
    m = len(pu["x"])
    sx, sy, cnt = np.zeros(m), np.zeros(m), np.zeros(m)
    for i in (0, 1):
        ref = pu[f"ref{i}"]
        used = ref > INTRA_FRAME              # ref1 = 0 (inter-intra) or -1 (none): not a vector
        refo = np.where(used, ref_out[np.clip(ref - 1, 0, 6)], -1)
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
    tu["bits"] = tu["bits_q3"] / 8.0

    ftype = fv["frame_type"]
    if ftype in (KEY_FRAME, INTRA_ONLY_FRAME):
        frame_type = "I"
    else:
        used_refs = set(int(r) for r in np.concatenate([b["ref0"][inter], b["ref1"][inter]]) if r > 0)
        future = any(ref_out[r - 1] > display_index for r in used_refs)
        frame_type = "B" if future else "P"

    meta = dict(fv)
    meta["n_txb_zero"] = int((~coded).sum())
    meta["txb_bits_zero"] = float(t["bits_q3"][~coded].sum() / 8.0)
    return Frame(display_index=display_index, decode_index=fv["dec_idx"], poc=display_index,
                 frame_type=frame_type, width=fv["width"], height=fv["height"],
                 coded_bytes=fv["coded_bytes"], tables={"cu": cu, "pu": pu, "tu": tu}, meta=meta)


def parse_records(lines) -> Iterator[Frame]:
    for kind, item in read_records(lines, FORMAT_VERSION, "av1_dump"):
        if kind == "show_existing":
            raise NotImplementedError(
                "stream uses show_existing_frame (hidden/alt-ref frames); only low-delay streams "
                "without hidden frames are supported (see docs/encoding.md)")
        fv, tabs = item.values, item.tables
        check_counts(item, (("n_blk", "B"), ("n_txb", "T")))
        if fv["show_frame"] != 1:
            raise NotImplementedError(
                f"frame {fv['dec_idx']} is not shown (hidden frame); only low-delay streams "
                "without hidden frames are supported")
        if fv["width"] != fv["coded_width"]:
            raise NotImplementedError("superres (coded width != upscaled width) is not supported")
        yield build_frame(fv, tabs, fv["out_idx"])


class AV1Parser(CompressedDomainParser):
    codec = "av1"

    def __init__(self, binary: Optional[str] = None):
        self.binary = binary or os.environ.get("AV1_DUMP") or DEFAULT_BINARY
        if not (os.path.isfile(self.binary) or shutil.which(self.binary)):
            raise FileNotFoundError(f"av1_dump not found at {self.binary}; run tools/av1/build.sh")

    def version(self) -> Optional[str]:
        return "libaom 3.15.3 + codec-fire patch (av1_dump format %d)" % FORMAT_VERSION

    def frames(self, path: str) -> Iterator[Frame]:
        """Decode an AV1 IVF file (FFmpeg: -f ivf, or the .ivf files of codecfire.encode).

        For MP4/MKV input: ffmpeg -i in.mp4 -c:v copy -f ivf out.ivf
        """
        yield from parse_records(run_dump([self.binary, path], "av1_dump"))
