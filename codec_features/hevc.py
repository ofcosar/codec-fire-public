"""HEVC compressed-domain parser.

Runs tools/hevc/hevc_dump (libde265 v1.1.3 + codec-fire patch, built by
tools/hevc/build.sh) and turns its text records into `Frame` objects.
See docs/hevc_parser.md for the meaning of every column.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from typing import Dict, Iterator, List, Optional

import numpy as np

from .base import PRED_INTER, PRED_INTRA, PRED_SKIP, CompressedDomainParser, Frame

_HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_BINARY = os.path.join(_HERE, os.pardir, "tools", "hevc", "build", "hevc_dump")

FORMAT_VERSION = 1

F_FIELDS = ["out_idx", "dec_idx", "poc", "slice_type_mask", "n_slices", "slice_nal_bytes",
            "slice_header_bytes", "coded_width", "coded_height", "crop_left", "crop_right",
            "crop_top", "crop_bottom", "bit_depth_luma", "chroma_format_idc", "log2_ctb",
            "log2_min_cb", "integrity", "hash_status", "n_cu", "n_pu", "n_tu"]
C_FIELDS = ["x", "y", "log2_cb", "ct_depth", "pred", "part_mode", "pcm", "tq_bypass", "qp",
            "intra0", "intra1", "intra2", "intra3", "intra_chroma", "bits"]
P_FIELDS = ["x", "y", "w", "h", "merge", "pred_l0", "pred_l1", "ref_idx_l0", "ref_idx_l1",
            "mv_l0_x", "mv_l0_y", "mv_l1_x", "mv_l1_y", "ref_poc_l0", "ref_poc_l1",
            "lt_l0", "lt_l1"]
T_FIELDS = ["x", "y", "log2_size", "c_idx", "transform_skip", "n_coeff", "sum_abs_level", "bits"]

# HEVC PartMode values (libde265 enum PartMode == spec table 7-10 order)
PART_MODES = ["2Nx2N", "2NxN", "Nx2N", "NxN", "2NxnU", "2NxnD", "nLx2N", "nRx2N"]

# libde265 enum PredMode: MODE_INTRA=0, MODE_INTER=1, MODE_SKIP=2
assert (PRED_INTRA, PRED_INTER, PRED_SKIP) == (0, 1, 2)

# libde265 integrity values (image.h)
INTEGRITY_CORRECT = 0


def _frame_type(mask: int) -> str:
    # bit (1 << slice_type), HEVC slice_type: 0 = B, 1 = P, 2 = I
    return "".join(t for bit, t in ((2, "I"), (1, "P"), (0, "B")) if mask & (1 << bit))


def _table(rows: List[str], fields: List[str]) -> Dict[str, np.ndarray]:
    """rows: record lines without their tag, e.g. '0 0 3 3 0 ...'."""
    if rows:
        a = np.array(" ".join(rows).split(), dtype=np.int64)
        if a.size != len(rows) * len(fields):
            raise ValueError(f"malformed records: expected {len(fields)} fields per line")
        a = a.reshape(len(rows), len(fields))
    else:
        a = np.zeros((0, len(fields)), dtype=np.int64)
    return {f: a[:, i] for i, f in enumerate(fields)}


def _build_frame(fv: Dict[str, int], cus, pus, tus) -> Frame:
    cl, ct = fv["crop_left"], fv["crop_top"]
    width = fv["coded_width"] - cl - fv["crop_right"]
    height = fv["coded_height"] - ct - fv["crop_bottom"]
    poc = fv["poc"]

    cu = _table(cus, C_FIELDS)
    cu["x"] = cu["x"] - cl
    cu["y"] = cu["y"] - ct
    cu["w"] = np.left_shift(1, cu["log2_cb"])
    cu["h"] = cu["w"].copy()

    pu = _table(pus, P_FIELDS)
    pu["x"] = pu["x"] - cl
    pu["y"] = pu["y"] - ct
    # Motion normalised by temporal distance, in luma pixels per frame:
    # mv / (POC_cur - POC_ref). Both lists are normalised with their signed
    # distance, so a bi-predicted block's two vectors agree in sign for linear
    # motion; the block's vector is the mean over the lists it uses.
    sx = np.zeros(len(pu["x"]))
    sy = np.zeros(len(pu["x"]))
    n = np.zeros(len(pu["x"]))
    for l in (0, 1):
        used = pu[f"pred_l{l}"] == 1
        dist = (poc - pu[f"ref_poc_l{l}"]).astype(float)
        ok = used & (dist != 0)
        sx[ok] += pu[f"mv_l{l}_x"][ok] / 4.0 / dist[ok]
        sy[ok] += pu[f"mv_l{l}_y"][ok] / 4.0 / dist[ok]
        n[ok] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        pu["mv_x"] = np.where(n > 0, sx / np.maximum(n, 1), np.nan)
        pu["mv_y"] = np.where(n > 0, sy / np.maximum(n, 1), np.nan)
    # raw L0 vector in pixels (no temporal normalisation), for reference
    pu["mv_l0_x_px"] = np.where(pu["pred_l0"] == 1, pu["mv_l0_x"] / 4.0, np.nan)
    pu["mv_l0_y_px"] = np.where(pu["pred_l0"] == 1, pu["mv_l0_y"] / 4.0, np.nan)

    tu = _table(tus, T_FIELDS)
    tu["x"] = tu["x"] - cl
    tu["y"] = tu["y"] - ct
    # size of the transform block in luma samples (chroma TBs are scaled up to
    # the luma area they cover; only 4:2:0 / 4:4:4 / mono handled here)
    sub = 2 if fv["chroma_format_idc"] == 1 else 1
    scale = np.where(tu["c_idx"] > 0, sub, 1)
    tu["w"] = np.left_shift(1, tu["log2_size"]) * scale
    tu["h"] = tu["w"].copy()

    return Frame(
        display_index=fv["out_idx"],
        decode_index=fv["dec_idx"],
        poc=poc,
        frame_type=_frame_type(fv["slice_type_mask"]),
        width=width,
        height=height,
        coded_bytes=fv["slice_nal_bytes"],
        tables={"cu": cu, "pu": pu, "tu": tu},
        meta=dict(fv),
    )


def parse_records(lines) -> Iterator[Frame]:
    """Parse hevc_dump text output (an iterable of lines) into frames."""
    fv: Optional[Dict[str, int]] = None
    cus: List[str] = []
    pus: List[str] = []
    tus: List[str] = []
    for line in lines:
        if not line:
            continue
        tag = line[0]
        if tag == "C":
            cus.append(line[2:])
        elif tag == "P":
            pus.append(line[2:])
        elif tag == "T":
            tus.append(line[2:])
        elif tag == "F":
            if fv is not None:
                yield _check(_build_frame(fv, cus, pus, tus))
            vals = [int(v) for v in line[2:].split()]
            if len(vals) != len(F_FIELDS):
                raise ValueError(f"bad F line: {line!r}")
            fv = dict(zip(F_FIELDS, vals))
            cus, pus, tus = [], [], []
        elif tag == "H":
            parts = line.split()
            if int(parts[1]) != FORMAT_VERSION:
                raise ValueError(f"hevc_dump format {parts[1]}, expected {FORMAT_VERSION}")
        else:
            raise ValueError(f"unknown record: {line!r}")
    if fv is not None:
        yield _check(_build_frame(fv, cus, pus, tus))


def _check(fr: Frame) -> Frame:
    m = fr.meta
    for key, tab in (("n_cu", "cu"), ("n_pu", "pu"), ("n_tu", "tu")):
        if len(fr.tables[tab]["x"]) != m[key]:
            raise ValueError(f"frame {fr.display_index}: {key}={m[key]} but "
                             f"{len(fr.tables[tab]['x'])} records")
    if m["hash_status"] == 2:
        raise ValueError(f"frame {fr.display_index}: SEI picture hash mismatch")
    if m["integrity"] != INTEGRITY_CORRECT:
        raise ValueError(f"frame {fr.display_index}: libde265 integrity flag {m['integrity']}")
    return fr


class HEVCParser(CompressedDomainParser):
    codec = "hevc"

    def __init__(self, binary: Optional[str] = None, check_hash: bool = True):
        self.binary = binary or os.environ.get("HEVC_DUMP") or DEFAULT_BINARY
        if not (os.path.isfile(self.binary) or shutil.which(self.binary)):
            raise FileNotFoundError(
                f"hevc_dump not found at {self.binary}; run tools/hevc/build.sh")
        self.check_hash = check_hash

    def version(self) -> Optional[str]:
        return "libde265 1.1.3 + codec-fire patch (hevc_dump format %d)" % FORMAT_VERSION

    def frames(self, path: str) -> Iterator[Frame]:
        """Decode an HEVC Annex-B elementary stream (.hevc/.265).

        MP4/MKV files must be converted first, e.g.
        ffmpeg -i in.mp4 -c:v copy -bsf:v hevc_mp4toannexb -f hevc out.hevc
        """
        cmd = [self.binary, path]
        if not self.check_hash:
            cmd.append("--no-hash")
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, bufsize=1 << 20)
        try:
            yield from parse_records(l.rstrip("\n") for l in proc.stdout)
        finally:
            proc.stdout.close()
            err = proc.stderr.read()
            proc.stderr.close()
            rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"hevc_dump failed on {path} (exit {rc}): {err.strip()}")
