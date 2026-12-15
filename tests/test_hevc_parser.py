"""Checks for the HEVC parser on small synthetic x265 clips.

Run:  bash tools/hevc/build.sh && python -m pytest tests -q
Needs ffmpeg with libx265 on PATH. Nothing here touches the real datasets.
"""

import csv
import hashlib
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

import make_synthetic  # noqa: E402
from codec_features import get_parser, rasterize, video_to_arrays  # noqa: E402
from codec_features.grid import grid_shape  # noqa: E402
from codec_features.hevc import DEFAULT_BINARY  # noqa: E402

BIN = os.environ.get("HEVC_DUMP", DEFAULT_BINARY)
pytestmark = pytest.mark.skipif(not os.path.isfile(BIN), reason="run tools/hevc/build.sh first")


@pytest.fixture(scope="session")
def clips(tmp_path_factory):
    d = tmp_path_factory.mktemp("synthetic")
    make_synthetic.main(str(d))
    return d


@pytest.fixture(scope="session")
def parsed(clips):
    p = get_parser("hevc")
    return {name: list(p.frames(str(clips / f"{name}.hevc"))) for name in make_synthetic.CLIPS}


def _x265_csv(path):
    rows = list(csv.reader(open(path)))
    out = {}
    for r in rows[1:]:
        if len(r) < 5:
            continue
        out[int(r[2])] = {"order": int(r[0]), "type": r[1].strip(), "qp": float(r[3]), "bits": int(r[4])}
    return out


def _nal_units(data):
    """Split an Annex-B stream into (nal_unit_type, size) pairs; size excludes start codes."""
    starts = []
    i = 0
    while True:
        j = data.find(b"\x00\x00\x01", i)
        if j < 0:
            break
        starts.append(j + 3)
        i = j + 3
    out = []
    for k, s in enumerate(starts):
        e = starts[k + 1] - 3 if k + 1 < len(starts) else len(data)
        while k + 1 < len(starts) and e > s and data[e - 1] == 0:  # zero_byte of a 4-byte start code
            e -= 1
        out.append(((data[s] >> 1) & 0x3F, e - s))
    return out


# ---------------------------------------------------------------- decoding


@pytest.mark.parametrize("name", list(make_synthetic.CLIPS))
def test_decoded_pictures_match_ffmpeg(clips, name):
    """hevc_dump's reconstruction (which used the parsed syntax) equals FFmpeg's, bit-exact."""
    src = str(clips / f"{name}.hevc")
    ours = str(clips / f"{name}.de265.yuv")
    subprocess.run([BIN, src, "-o", os.devnull, "-y", ours], check=True, capture_output=True)
    ref = subprocess.run(["ffmpeg", "-v", "error", "-i", src, "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
                         check=True, capture_output=True).stdout
    w, h, n = make_synthetic.CLIPS[name][:3]
    assert len(ref) == n * w * h * 3 // 2
    assert hashlib.md5(open(ours, "rb").read()).hexdigest() == hashlib.md5(ref).hexdigest()


def test_every_picture_passes_x265_md5_sei(parsed):
    for name, frames in parsed.items():
        assert all(f.meta["hash_status"] == 1 for f in frames), name


def test_corrupted_hash_is_reported(clips, tmp_path):
    data = bytearray(open(clips / "pan_p.hevc", "rb").read())
    i = 0
    while True:  # first suffix SEI (type 40) holds picture 0's MD5
        j = data.find(b"\x00\x00\x01", i)
        assert j >= 0
        if (data[j + 3] >> 1) & 0x3F == 40:
            data[j + 3 + 2 + 4] ^= 0x55  # NAL header (2) + type, size, hash_type (3) + 1 byte into the MD5
            break
        i = j + 3
    bad = tmp_path / "bad.hevc"
    bad.write_bytes(bytes(data))
    with pytest.raises((ValueError, RuntimeError)):
        list(get_parser("hevc").frames(str(bad)))


def test_frame_count_order_and_size(parsed):
    for name, frames in parsed.items():
        w, h, n = make_synthetic.CLIPS[name][:3]
        assert len(frames) == n, name
        assert [f.display_index for f in frames] == list(range(n))
        assert sorted(f.decode_index for f in frames) == list(range(n))
        assert all((f.width, f.height) == (w, h) for f in frames), name


# ------------------------------------------------------- against x265's log


def test_types_qp_bits_match_x265_log(clips, parsed):
    for name, frames in parsed.items():
        log = _x265_csv(clips / f"{name}.csv")
        nals = _nal_units(open(clips / f"{name}.hevc", "rb").read())
        # VPS/SPS/PPS (NAL types 32-34): x265 adds them to the first frame's bits
        ps_bytes = sum(s for t, s in nals if t in (32, 33, 34))
        for f in frames:
            r = log[f.poc]
            assert r["order"] == f.decode_index, (name, f.poc)
            assert r["type"][0].upper() == f.frame_type, (name, f.poc, r["type"], f.frame_type)
            cu = f.tables["cu"]
            area = (cu["w"] * cu["h"]).astype(float)
            mean_qp = float((cu["qp"] * area).sum() / area.sum())
            if "crf" in make_synthetic.CLIPS[name][5]:
                # AQ: x265 averages its QPs differently; agree to within 0.05
                assert abs(mean_qp - r["qp"]) < 0.05, (name, f.poc, mean_qp, r["qp"])
            else:
                assert np.all(cu["qp"] == r["qp"]), (name, f.poc)
            # slice NAL bytes vs x265's frame bits: exact
            nal_bits = f.coded_bytes * 8
            if f.decode_index == 0:
                nal_bits += 8 * ps_bytes
            assert r["bits"] == nal_bits, (name, f.poc, r["bits"], nal_bits)
        # and the slice sizes add up to the file: slices + other NALs + start codes
        slice_bytes = sum(s for t, s in nals if t < 32)
        assert slice_bytes == sum(f.coded_bytes for f in frames), name


# ------------------------------------------------------------ block syntax


def _tiles(frame, table, mask=None):
    t = frame.tables[table]
    m = np.ones(len(t["x"]), bool) if mask is None else mask
    cov = np.zeros((frame.meta["coded_height"], frame.meta["coded_width"]), np.int32)
    for x, y, w, h in zip(t["x"][m], t["y"][m], t["w"][m], t["h"][m]):
        cov[y + frame.meta["crop_top"]: y + h + frame.meta["crop_top"],
            x + frame.meta["crop_left"]: x + w + frame.meta["crop_left"]] += 1
    return cov


def test_cus_tile_picture_and_pus_tile_inter_cus(parsed):
    for name, frames in parsed.items():
        for f in frames:
            cu, pu = f.tables["cu"], f.tables["pu"]
            assert np.all(_tiles(f, "cu") == 1), (name, f.poc)
            inter_cov = _tiles(f, "cu", cu["pred"] != 0)
            if len(pu["x"]):
                assert np.array_equal(_tiles(f, "pu"), inter_cov), (name, f.poc)
            else:
                assert inter_cov.sum() == 0
            intra = cu["pred"] == 0
            assert np.all((cu["intra0"][intra] <= 34)), name
            assert np.all(cu["intra0"][~intra] == 255), name
            assert np.all(cu["bits"] >= 0)
            assert cu["bits"].sum() <= f.coded_bytes * 8


def test_motion_vectors_match_known_pan(parsed):
    """The texture moves by a known integer (dx, dy) per frame; most inter area must carry it."""
    for name, frames in parsed.items():
        _, _, _, dx, dy, _ = make_synthetic.CLIPS[name]
        for f in frames:
            pu = f.tables["pu"]
            if not len(pu["x"]):
                continue
            ok = np.isfinite(pu["mv_x"])
            area = (pu["w"] * pu["h"])[ok]
            hit = (np.abs(pu["mv_x"][ok] - dx) < 1e-9) & (np.abs(pu["mv_y"][ok] - dy) < 1e-9)
            assert area[hit].sum() / area.sum() > 0.85, (name, f.poc, area[hit].sum() / area.sum())


def test_motion_compensation_with_parsed_vectors(clips, parsed):
    """Integer-pel L0 vectors point to the reference block the decoder used.

    For uni-predicted L0 PUs with integer vectors, the decoded block must be
    much closer to the reference block displaced by the parsed vector than to
    the co-located block (the residual makes it not exactly equal).
    """
    name = "pan_p"
    w, h, n = make_synthetic.CLIPS[name][:3]
    yuv = str(clips / f"{name}.mc.yuv")
    subprocess.run([BIN, str(clips / f"{name}.hevc"), "-o", os.devnull, "-y", yuv], check=True,
                   capture_output=True)
    raw = np.fromfile(yuv, np.uint8).reshape(n, h * w * 3 // 2)[:, : w * h].reshape(n, h, w).astype(int)
    by_poc = {f.poc: f.display_index for f in parsed[name]}
    mc_err, zero_err, count = [], [], 0
    for f in parsed[name]:
        pu = f.tables["pu"]
        for i in range(len(pu["x"])):
            if not (pu["pred_l0"][i] and not pu["pred_l1"][i]):
                continue
            mvx, mvy = pu["mv_l0_x"][i], pu["mv_l0_y"][i]
            if mvx % 4 or mvy % 4:
                continue
            x, y, bw, bh = pu["x"][i], pu["y"][i], pu["w"][i], pu["h"][i]
            rx, ry = x + mvx // 4, y + mvy // 4
            if rx < 0 or ry < 0 or rx + bw > w or ry + bh > h:
                continue
            cur = raw[f.display_index, y:y + bh, x:x + bw]
            ref = raw[by_poc[pu["ref_poc_l0"][i]]]
            mc_err.append(np.abs(cur - ref[ry:ry + bh, rx:rx + bw]).mean())
            zero_err.append(np.abs(cur - ref[y:y + bh, x:x + bw]).mean())
            count += 1
    assert count > 100
    assert np.median(mc_err) < 2.0, np.median(mc_err)
    assert np.median(zero_err) > 5 * np.median(mc_err) + 1


# ------------------------------------------------------------------- grid


def test_grid_channels(parsed):
    for name, frames in parsed.items():
        f = frames[-1]
        g = rasterize(f, cell=8)
        rows, cols = grid_shape(f.width, f.height, 8)
        for k, v in g.items():
            assert v.shape == (rows, cols), (name, k)
        s = g["frac_intra"] + g["frac_inter"] + g["frac_skip"]
        assert np.allclose(s, 1.0), name
        # cells and blocks agree on totals
        assert abs(g["cu_bits"].sum() - f.tables["cu"]["bits"].sum()) < 1e-3 * max(1, f.tables["cu"]["bits"].sum()) + 1
        luma = f.tables["tu"]["c_idx"] == 0
        assert abs(g["n_coeff"].sum() - f.tables["tu"]["n_coeff"][luma].sum()) < 1e-2
        mv = g["mv_x"][g["mv_frac"] > 0]
        if len(mv):
            assert np.isfinite(mv).all()


def test_grid_other_cell_sizes(parsed):
    f = parsed["odd_size"][3]
    for cell in (4, 8, 16, 32):
        g = rasterize(f, cell=cell)
        assert g["qp"].shape == grid_shape(330, 186, cell)
        assert np.allclose(g["frac_intra"] + g["frac_inter"] + g["frac_skip"], 1.0)


def test_video_to_arrays(clips):
    p = get_parser("hevc")
    a = video_to_arrays(p.frames(str(clips / "pan_b.hevc")), cell=8)
    assert a["qp"].shape == (20, 30, 40)
    assert list(a["frame_poc"]) == list(range(20))
    assert set(a["frame_type"]) <= {"I", "P", "B"}
