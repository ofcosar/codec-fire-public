"""Put block tables of any codec on one fixed grid.

Grid definition (shared by every encoder):
  * The grid covers the *displayed* picture (after conformance-window
    cropping), origin at its top-left luma sample.
  * Cell size is `cell` luma samples (default 8, as in the proposal), so a
    W x H video gives ceil(H/cell) x ceil(W/cell) cells. 8 is the smallest
    coding-block size that HEVC, VP9, AV1 and VVC all have, so a cell never
    straddles more than one HEVC CU, while smaller blocks (HEVC 8x4 PUs, 4x4
    TUs, AV1/VP9/VVC 4x4 blocks) are averaged inside the cell.
  * Blocks are painted on an internal 4x4-sample raster (the smallest block
    size of all four codecs) and then summed into cells, so every value is an
    exact area-weighted aggregate; nothing is sampled at a single point.
  * Cells on the right/bottom edge that extend past the picture are
    normalised by the part of the cell that lies inside the picture.

Channels: see COMMON_CHANNELS (every codec) and CODEC_CHANNELS (extras per codec).
"""

from __future__ import annotations

from typing import Dict, Iterable, Optional

import numpy as np

from .base import PRED_INTER, PRED_INTRA, PRED_SKIP, Frame

UNIT = 4  # internal raster, luma samples

COMMON_CHANNELS = {
    "blk_log2": "area-weighted mean of log2(sqrt(w*h)) of the coding blocks (CU) in the cell",
    "frac_intra": "fraction of the cell covered by intra-coded coding blocks",
    "frac_inter": "fraction covered by inter-coded, non-skipped coding blocks",
    "frac_skip": "fraction covered by skipped coding blocks",
    "mv_frac": "fraction covered by prediction blocks that carry a motion vector",
    "mv_x": "mean horizontal motion vector of those blocks, luma px per frame of POC distance (NaN if none)",
    "mv_y": "mean vertical motion vector, as mv_x",
    "qp": "area-weighted mean luma QP of the coding blocks",
    "coded_frac": "fraction covered by luma transform blocks with at least one non-zero coefficient",
}

HEVC_CHANNELS = {
    "ct_depth": "area-weighted mean coding-tree depth (0 = 64x64 CU for a 64x64 CTB)",
    "merge_frac": "fraction covered by PUs coded in merge mode (skip CUs included)",
    "nonsquare_frac": "fraction covered by CUs whose PartMode is not 2Nx2N",
    "cu_bits": "CABAC bits of the CUs, spread over each CU by area (bits inside the cell)",
    "res_bits": "CABAC bits of residual_coding() for luma+chroma TBs, spread by area",
    "n_coeff": "number of non-zero luma coefficients, spread by TB area",
    "sum_abs": "sum of |luma coefficient levels|, spread by TB area",
}

_BITS_COEFF = {
    "cu_bits": "bits the decoder read for the coding blocks (mode info + residual), spread over each block by area",
    "res_bits": "bits read for the residual of the transform blocks (luma + chroma), spread by area",
    "n_coeff": "number of non-zero luma coefficients, spread by transform-block area",
    "sum_abs": "sum of |luma coefficient levels|, spread by transform-block area",
}

# extra channels per codec (computed when extra=True); COMMON_CHANNELS come for every codec
CODEC_CHANNELS = {
    "hevc": HEVC_CHANNELS,
    "vp9": {"rect_frac": "fraction covered by non-square coding blocks",
            "compound_frac": "fraction covered by compound (two-reference) prediction blocks", **_BITS_COEFF},
    "av1": {"rect_frac": "fraction covered by non-square coding blocks",
            "compound_frac": "fraction covered by compound (two-reference) prediction blocks", **_BITS_COEFF},
    "vvc": {"rect_frac": "fraction covered by non-square coding units",
            "merge_frac": "fraction covered by prediction blocks in merge mode (skip CUs included)",
            "affine_frac": "fraction covered by affine prediction blocks", **_BITS_COEFF},
}


def grid_shape(width: int, height: int, cell: int = 8):
    return (-(-height // cell), -(-width // cell))


class _Painter:
    def __init__(self, width: int, height: int):
        self.width, self.height = width, height
        self.uw = -(-width // UNIT)
        self.uh = -(-height // UNIT)

    def units(self, t: Dict[str, np.ndarray]):
        """Flat raster indices covered by each block, and the owning block id."""
        x, y, w, h = (np.asarray(t[k], dtype=np.int64) for k in ("x", "y", "w", "h"))
        if np.any((x % UNIT) | (y % UNIT) | (w % UNIT) | (h % UNIT)):
            raise ValueError("block geometry is not a multiple of 4 samples")
        x0 = np.clip(x // UNIT, 0, self.uw)
        y0 = np.clip(y // UNIT, 0, self.uh)
        x1 = np.clip((x + w) // UNIT, 0, self.uw)
        y1 = np.clip((y + h) // UNIT, 0, self.uh)
        bw = np.maximum(x1 - x0, 0)
        bh = np.maximum(y1 - y0, 0)
        n = bw * bh
        total = int(n.sum())
        bid = np.repeat(np.arange(len(x)), n)
        start = np.cumsum(n) - n
        k = np.arange(total) - np.repeat(start, n)
        bwr = np.repeat(bw, n)
        ux = np.repeat(x0, n) + k % np.maximum(bwr, 1)
        uy = np.repeat(y0, n) + k // np.maximum(bwr, 1)
        return uy * self.uw + ux, bid, n

    def paint(self, idx, values) -> np.ndarray:
        return np.bincount(idx, weights=values, minlength=self.uw * self.uh).reshape(self.uh, self.uw)


def _to_cells(a: np.ndarray, cell: int) -> np.ndarray:
    f = cell // UNIT
    uh, uw = a.shape
    ph, pw = (-uh) % f, (-uw) % f
    if ph or pw:
        a = np.pad(a, ((0, ph), (0, pw)))
    return a.reshape(a.shape[0] // f, f, a.shape[1] // f, f).sum(axis=(1, 3))


def rasterize(frame: Frame, cell: int = 8, extra: bool = True) -> Dict[str, np.ndarray]:
    """Return {channel: float32 array (rows, cols)} for one frame."""
    if cell % UNIT:
        raise ValueError("cell must be a multiple of 4")
    P = _Painter(frame.width, frame.height)
    inside = np.zeros((P.uh, P.uw))
    inside[: -(-frame.height // UNIT), : -(-frame.width // UNIT)] = 1.0
    area = _to_cells(inside, cell)  # number of 4x4 units of the cell inside the picture

    out: Dict[str, np.ndarray] = {}
    cu = frame.tables["cu"]
    idx, bid, _ = P.units(cu)
    cover = P.paint(idx, np.ones(len(idx)))
    if np.any(cover[inside > 0] != 1):
        raise ValueError(f"frame {frame.display_index}: coding blocks do not tile the picture")

    def mean_of(table_idx, table_bid, col_values, mask=None):
        v = col_values[table_bid].astype(float)
        wts = np.ones(len(table_idx)) if mask is None else mask[table_bid].astype(float)
        num = _to_cells(P.paint(table_idx, v * wts), cell)
        den = _to_cells(P.paint(table_idx, wts), cell)
        with np.errstate(invalid="ignore", divide="ignore"):
            return num / den, den

    side = np.sqrt(cu["w"].astype(float) * cu["h"].astype(float))
    out["blk_log2"], _ = mean_of(idx, bid, np.log2(side))
    pred = cu["pred"]
    for name, code in (("frac_intra", PRED_INTRA), ("frac_inter", PRED_INTER), ("frac_skip", PRED_SKIP)):
        out[name] = _to_cells(P.paint(idx, (pred[bid] == code).astype(float)), cell) / area
    out["qp"], _ = mean_of(idx, bid, cu["qp"])

    pu = frame.tables["pu"]
    pidx, pbid, _ = P.units(pu)
    has_mv = np.isfinite(pu["mv_x"]) if len(pu["x"]) else np.zeros(0, bool)
    mvx = np.nan_to_num(pu["mv_x"]) if len(pu["x"]) else np.zeros(0)
    mvy = np.nan_to_num(pu["mv_y"]) if len(pu["x"]) else np.zeros(0)
    out["mv_x"], den = mean_of(pidx, pbid, mvx, has_mv)
    out["mv_y"], _ = mean_of(pidx, pbid, mvy, has_mv)
    out["mv_frac"] = den / area

    tu = frame.tables["tu"]
    luma = {k: v[tu["c_idx"] == 0] for k, v in tu.items()}
    tidx, tbid, tn = P.units(luma)
    # one TB record exists only when the TB has coded coefficients (cbf = 1)
    out["coded_frac"] = _to_cells(P.paint(tidx, np.ones(len(tidx))), cell) / area

    if extra:
        _extra_channels(out, P, cell, area, cu, idx, bid, pu, pidx, pbid, tu, luma, tidx, tbid, tn, mean_of)

    return {k: v.astype(np.float32) for k, v in out.items()}


def _extra_channels(out, P, cell, area, cu, idx, bid, pu, pidx, pbid, tu, luma, tidx, tbid, tn, mean_of):
    """Codec-specific channels: each is computed when the parser provides its columns."""
    has_pu = len(pu["x"]) > 0

    def frac(cond_idx, cond):
        return _to_cells(P.paint(cond_idx, cond.astype(float)), cell) / area

    if "ct_depth" in cu:                                     # HEVC
        out["ct_depth"], _ = mean_of(idx, bid, cu["ct_depth"])
    if "part_mode" in cu:                                    # HEVC
        out["nonsquare_frac"] = frac(idx, cu["part_mode"][bid] != 0)
    elif "rect" in cu:                                       # VP9, AV1, VVC
        out["rect_frac"] = frac(idx, cu["rect"][bid] != 0)
    if "merge" in pu:                                        # HEVC, VVC
        merge = (pu["merge"] == 1) if has_pu else np.zeros(0, bool)
        out["merge_frac"] = frac(pidx, merge[pbid] if len(pbid) else np.zeros(0, bool))
    for col, name in (("compound", "compound_frac"), ("affine", "affine_frac")):
        if col in pu:                                        # AV1/VP9 compound; VVC affine
            v = (pu[col] == 1) if has_pu else np.zeros(0, bool)
            out[name] = frac(pidx, v[pbid] if len(pbid) else np.zeros(0, bool))
    if "bits" in cu:
        _, _, cn = P.units(cu)
        out["cu_bits"] = _to_cells(P.paint(idx, (cu["bits"] / np.maximum(cn, 1))[bid]), cell)
    if "bits" in tu:
        aidx, abid, an = P.units(tu)
        out["res_bits"] = _to_cells(P.paint(aidx, (tu["bits"] / np.maximum(an, 1))[abid]), cell)
    if "n_coeff" in tu:
        out["n_coeff"] = _to_cells(P.paint(tidx, (luma["n_coeff"] / np.maximum(tn, 1))[tbid]), cell)
    if "sum_abs_level" in tu:
        out["sum_abs"] = _to_cells(P.paint(tidx, (luma["sum_abs_level"] / np.maximum(tn, 1))[tbid]), cell)


def video_to_arrays(frames: Iterable[Frame], cell: int = 8, extra: bool = True,
                    max_frames: Optional[int] = None) -> Dict[str, np.ndarray]:
    """Stack rasterized frames: {channel: (T, rows, cols)} plus per-frame vectors."""
    chans: Dict[str, list] = {}
    meta = {"poc": [], "decode_index": [], "frame_type": [], "coded_bytes": []}
    for i, fr in enumerate(frames):
        if max_frames is not None and i >= max_frames:
            break
        for k, v in rasterize(fr, cell, extra).items():
            chans.setdefault(k, []).append(v)
        meta["poc"].append(fr.poc)
        meta["decode_index"].append(fr.decode_index)
        meta["frame_type"].append(fr.frame_type)
        meta["coded_bytes"].append(fr.coded_bytes)
    out = {k: np.stack(v) for k, v in chans.items()}
    out["frame_poc"] = np.asarray(meta["poc"], dtype=np.int32)
    out["frame_decode_index"] = np.asarray(meta["decode_index"], dtype=np.int32)
    out["frame_type"] = np.asarray(meta["frame_type"])
    out["frame_coded_bytes"] = np.asarray(meta["coded_bytes"], dtype=np.int64)
    out["cell"] = np.int32(cell)
    return out
