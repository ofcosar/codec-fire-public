"""Checks for the VP9, AV1 and VVC parsers on small synthetic clips.

Run:
    bash tools/vp9/build.sh && bash tools/av1/build.sh && bash tools/vvc/build.sh
    CODECFIRE_FFMPEG=/path/to/ffmpeg python -m pytest tests/test_codec_parsers.py -q

Needs an FFmpeg with the encoders (libvpx-vp9, libaom-av1, libsvtav1, libvvenc) and with
VP9/AV1/VVC decoders for the reference decode. Encoders or dump tools that are missing
are skipped. Nothing here touches the real datasets.
"""

import hashlib
import os
import struct
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

import make_synthetic  # noqa: E402
import make_synthetic_codecs as MS  # noqa: E402
from codec_features import get_parser, rasterize, video_to_arrays  # noqa: E402
from codec_features.base import PRED_INTRA  # noqa: E402
from codec_features.grid import grid_shape  # noqa: E402
from codecfire import encode as E  # noqa: E402

DUMPS = {
    "vp9": os.environ.get("VP9_DUMP", os.path.join(ROOT, "tools", "vp9", "build", "vp9_dump")),
    "av1": os.environ.get("AV1_DUMP", os.path.join(ROOT, "tools", "av1", "build", "av1_dump")),
    "vvc": os.environ.get("VVC_DUMP", os.path.join(ROOT, "tools", "vvc", "build", "vvc_dump")),
}
ENCODERS = [e for e in MS.available_encoders() if os.path.isfile(DUMPS[MS.CODEC[e]])]
CASES = [(e, c) for e in ENCODERS for c in MS.CLIPS]

pytestmark = pytest.mark.skipif(not ENCODERS, reason="no encoder with a built dump tool "
                                "(run tools/*/build.sh; set CODECFIRE_FFMPEG)")


@pytest.fixture(scope="session")
def clips(tmp_path_factory):
    d = tmp_path_factory.mktemp("synthetic_codecs")
    return {(e, c): MS.encode(e, c, str(d)) for e, c in CASES}


@pytest.fixture(scope="session")
def parsed(clips):
    return {k: list(get_parser(MS.CODEC[k[0]]).frames(p)) for k, p in clips.items()}


def ivf_frame_sizes(path):
    data = open(path, "rb").read()
    i, sizes = 32, []
    while i < len(data):
        n = struct.unpack("<I", data[i:i + 4])[0]
        sizes.append(n)
        i += 12 + n
    return sizes


def vvc_nal_units(data):
    """(nal_unit_type, size without start code) of an Annex-B VVC stream."""
    starts, i = [], 0
    while True:
        j = data.find(b"\x00\x00\x01", i)
        if j < 0:
            break
        starts.append(j + 3)
        i = j + 3
    out = []
    for k, s in enumerate(starts):
        e = starts[k + 1] - 3 if k + 1 < len(starts) else len(data)
        while k + 1 < len(starts) and e > s and data[e - 1] == 0:
            e -= 1
        out.append(((data[s + 1] >> 3) & 0x1F, e - s))
    return out


def coverage(frame, table, mask=None):
    """How often each luma sample of the displayed picture is covered by blocks of `table`."""
    t = frame.tables[table]
    m = np.ones(len(t["x"]), bool) if mask is None else mask
    cov = np.zeros((frame.height, frame.width), np.int32)
    for x, y, w, h in zip(t["x"][m], t["y"][m], t["w"][m], t["h"][m]):
        cov[max(y, 0):y + h, max(x, 0):x + w] += 1
    return cov


def decoded_luma(enc, path, w, h, n, tmp_path):
    """The dump tool's own reconstruction (luma planes, as int arrays)."""
    yuv = str(tmp_path / (os.path.basename(path) + ".yuv"))
    subprocess.run([DUMPS[MS.CODEC[enc]], path, "-o", os.devnull, "-y", yuv], check=True, capture_output=True)
    bps = 2 if MS.CODEC[enc] == "vvc" else 1
    frame = w * h * 3 // 2
    raw = np.fromfile(yuv, np.uint16 if bps == 2 else np.uint8).reshape(n, frame)[:, : w * h]
    luma = raw.reshape(n, h, w).astype(int)
    return luma >> 2 if bps == 2 else luma   # vvenc codes 10 bit: back to the 8-bit scale


# ---------------------------------------------------------------- decoding


@pytest.mark.parametrize("enc,clip", CASES)
def test_reconstruction_matches_ffmpeg(clips, enc, clip, tmp_path):
    """The dump tool's decoded pictures equal FFmpeg's decode of the same stream, bit-exact."""
    path = clips[(enc, clip)]
    w, h, n = MS.CLIPS[clip][:3]
    ours = str(tmp_path / "ours.yuv")
    subprocess.run([DUMPS[MS.CODEC[enc]], path, "-o", os.devnull, "-y", ours], check=True, capture_output=True)
    pix = "yuv420p10le" if MS.CODEC[enc] == "vvc" else "yuv420p"
    ref = subprocess.run([E.FFMPEG, "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", pix, "-"],
                         check=True, capture_output=True).stdout
    bps = 2 if pix.endswith("le") else 1
    assert len(ref) == n * (w * h + 2 * ((w + 1) // 2) * ((h + 1) // 2)) * bps
    assert hashlib.md5(open(ours, "rb").read()).hexdigest() == hashlib.md5(ref).hexdigest()


def test_vvc_picture_hashes_checked(parsed):
    for (enc, clip), frames in parsed.items():
        if MS.CODEC[enc] == "vvc":
            assert all(f.meta["hash_status"] == 1 for f in frames), clip


@pytest.mark.parametrize("enc,clip", CASES)
def test_frames_order_size_type(parsed, enc, clip):
    frames = parsed[(enc, clip)]
    w, h, n = MS.CLIPS[clip][:3]
    assert len(frames) == n
    assert [f.display_index for f in frames] == list(range(n))
    assert [f.decode_index for f in frames] == list(range(n))      # low delay: no reordering
    assert all((f.width, f.height) == (w, h) for f in frames)
    for f in frames:
        intra = f.display_index % MS.GOP == 0
        assert f.frame_type == "I" if intra else f.frame_type in ("P", "B"), (f.display_index, f.frame_type)
        if not intra and MS.CODEC[enc] != "vvc":
            assert f.frame_type == "P"   # VP9/AV1: every reference is in the past


def test_hidden_frames_are_rejected(tmp_path):
    """Streams with hidden (alt-ref) frames are refused instead of being misread.

    libaom with look-ahead makes hidden alt-ref frames even in one pass. (One-pass libvpx-vp9 made
    none on this clip, so the VP9 reader's identical check is not exercised here.)
    """
    if "libaom-av1" not in ENCODERS:
        pytest.skip("libaom-av1 not available")
    opts = ["-c:v", "libaom-av1", "-g", "10", "-lag-in-frames", "16", "-auto-alt-ref", "1",
            "-crf", "30", "-b:v", "0", "-cpu-used", "6"]
    path = MS.encode("libaom-av1", "pan", str(tmp_path), extra=opts)
    with pytest.raises(NotImplementedError):
        list(get_parser("av1").frames(path))


# ------------------------------------------------------------- bitstream


@pytest.mark.parametrize("enc,clip", CASES)
def test_coded_bytes_add_up(clips, parsed, enc, clip):
    frames, path = parsed[(enc, clip)], clips[(enc, clip)]
    if MS.CODEC[enc] == "vvc":
        nals = vvc_nal_units(open(path, "rb").read())
        assert sum(s for t, s in nals if t <= 11) == sum(f.coded_bytes for f in frames)
    else:
        assert ivf_frame_sizes(path) == [f.coded_bytes for f in frames]   # one IVF frame per picture


@pytest.mark.parametrize("enc,clip", CASES)
def test_block_bits(parsed, enc, clip):
    """Bits per block are read-position differences: they add up to most of each frame, never more."""
    for f in parsed[(enc, clip)]:
        cu_bits = f.tables["cu"]["bits"].sum()
        tu_bits = f.tables["tu"]["bits"].sum()
        assert np.all(f.tables["cu"]["bits"] >= 0)
        assert cu_bits <= 8 * f.coded_bytes, (f.display_index, cu_bits, f.coded_bytes)
        assert tu_bits <= cu_bits + 1e-6
        if f.coded_bytes > 400:
            assert cu_bits >= 0.5 * 8 * f.coded_bytes, (f.display_index, cu_bits / 8 / f.coded_bytes)


@pytest.mark.parametrize("enc,clip", CASES)
def test_quantiser(parsed, enc, clip):
    frames = parsed[(enc, clip)]
    codec = MS.CODEC[enc]
    rate = MS.CLIPS[clip][5]
    for f in frames:
        qp = f.tables["cu"]["qp"]
        if codec in ("vp9", "av1"):
            assert np.all((qp >= 0) & (qp <= 255))
        else:
            assert np.all((qp >= 0) & (qp <= 63))
        if rate != "qp":
            continue
        if enc in ("libvpx-vp9", "libaom-av1"):
            # -crf q with qmin = qmax = q, no AQ: every block has qindex = 4 q (libvpx/libaom table, q < 62)
            assert np.all(qp == 4 * MS.QP[enc]), (f.display_index, np.unique(qp))
        elif enc == "libsvtav1":
            assert len(np.unique(qp)) == 1   # one quantiser per frame (it may change between frames)
        elif codec == "vvc":
            # vvenc in qp mode ("-qp q -qpa 0") still sends CU QP deltas: on synthetic clips the CU QP
            # stayed within 4 of the slice QP, varying inside intra pictures and the first picture of
            # each 8-picture low-delay GOP, constant inside the other pictures
            assert np.all(np.abs(qp - f.meta["slice_qp"]) <= 4), (f.display_index, np.unique(qp))
    if codec == "vvc" and rate == "qp":
        uniform = [len(np.unique(f.tables["cu"]["qp"])) == 1 for f in frames if f.frame_type != "I"]
        assert np.mean(uniform) >= 0.5


# ------------------------------------------------------------ block syntax


@pytest.mark.parametrize("enc,clip", CASES)
def test_blocks_tile_picture(parsed, enc, clip):
    for f in parsed[(enc, clip)]:
        cu = f.tables["cu"]
        assert np.all(coverage(f, "cu") == 1), f.display_index
        inter = cu["pred"] != PRED_INTRA
        inter_cov = coverage(f, "cu", inter)
        if len(f.tables["pu"]["x"]):
            assert np.array_equal(coverage(f, "pu"), inter_cov), f.display_index
        else:
            assert inter_cov.sum() == 0
        # transform blocks with coefficients lie inside coded blocks and do not overlap (per plane)
        tu = f.tables["tu"]
        for c in (0, 1, 2):
            assert coverage(f, "tu", tu["c_idx"] == c).max(initial=0) <= 1, (f.display_index, c)
        assert np.all(tu["n_coeff"][tu["c_idx"] == 0] >= 0)
        assert np.all(tu["sum_abs_level"] >= tu["n_coeff"])


@pytest.mark.parametrize("enc,clip", CASES)
def test_motion_vectors_match_known_pan(parsed, enc, clip):
    """The texture moves by a known integer (dx, dy) per frame; most inter area must carry it."""
    _, _, _, dx, dy, _ = MS.CLIPS[clip]
    frames = parsed[(enc, clip)]
    seen = 0
    for f in frames:
        pu = f.tables["pu"]
        ok = np.isfinite(pu["mv_x"]) if len(pu["x"]) else np.zeros(0, bool)
        if not ok.any():
            continue
        area = (pu["w"] * pu["h"])[ok]
        hit = (np.abs(pu["mv_x"][ok] - dx) < 1e-9) & (np.abs(pu["mv_y"][ok] - dy) < 1e-9)
        assert area[hit].sum() / area.sum() > 0.85, (f.display_index, area[hit].sum() / area.sum())
        seen += 1
    assert seen >= len(frames) - 2 * (len(frames) // MS.GOP) - 1


@pytest.mark.parametrize("enc", ENCODERS)
def test_motion_compensation_with_parsed_vectors(clips, parsed, enc, tmp_path):
    """Integer-pel single-reference vectors point to the block the decoder predicted from."""
    clip = "pan"
    w, h, n = MS.CLIPS[clip][:3]
    luma = decoded_luma(enc, clips[(enc, clip)], w, h, n, tmp_path)
    codec = MS.CODEC[enc]
    mc_err, zero_err = [], []
    for f in parsed[(enc, clip)]:
        pu = f.tables["pu"]
        for i in range(len(pu["x"])):
            if codec == "vvc":
                if pu["ref_idx1"][i] >= 0 or pu["ref_idx0"][i] < 0:
                    continue
                vx, vy, unit = pu["mv0_x"][i], pu["mv0_y"][i], 16
                ref_disp = pu["ref_poc0"][i]        # POC = display index in these streams
            else:
                if pu["ref1"][i] > 0 or pu["ref0"][i] <= 0:
                    continue
                if codec == "av1" and pu["motion_mode"][i] != 0:
                    continue                        # OBMC / warped: not a plain block copy
                vx, vy, unit = pu["mv0_col"][i], pu["mv0_row"][i], 8
                ref_disp = f.display_index - pu["ref_dist0"][i]
            if vx % unit or vy % unit:
                continue
            x, y, bw, bh = pu["x"][i], pu["y"][i], pu["w"][i], pu["h"][i]
            rx, ry = x + vx // unit, y + vy // unit
            if min(x, y, rx, ry) < 0 or max(x, rx) + bw > w or max(y, ry) + bh > h:
                continue
            cur = luma[f.display_index, y:y + bh, x:x + bw]
            ref = luma[ref_disp]
            mc_err.append(np.abs(cur - ref[ry:ry + bh, rx:rx + bw]).mean())
            zero_err.append(np.abs(cur - ref[y:y + bh, x:x + bw]).mean())
    assert len(mc_err) > 20
    assert np.median(mc_err) < 2.0, np.median(mc_err)
    assert np.median(zero_err) > 5 * np.median(mc_err) + 1


# ------------------------------------------------------------------- grid


@pytest.mark.parametrize("enc,clip", CASES)
def test_grid_channels(parsed, enc, clip):
    w, h = MS.CLIPS[clip][:2]
    for f in (parsed[(enc, clip)][0], parsed[(enc, clip)][-1]):
        for cell in (4, 8, 16):
            g = rasterize(f, cell=cell)
            shape = grid_shape(w, h, cell)
            for k, v in g.items():
                assert v.shape == shape, (k, v.shape)
            assert np.allclose(g["frac_intra"] + g["frac_inter"] + g["frac_skip"], 1.0)
            assert np.all((g["coded_frac"] >= 0) & (g["coded_frac"] <= 1 + 1e-6))
            mv = g["mv_x"][g["mv_frac"] > 0]
            assert np.isfinite(mv).all()
        g = rasterize(f, cell=8)
        # cell totals equal block totals (blocks reaching past the picture edge excepted)
        cu = f.tables["cu"]
        inside = (cu["x"] + cu["w"] <= w) & (cu["y"] + cu["h"] <= h)
        if inside.all():
            assert abs(g["cu_bits"].sum() - cu["bits"].sum()) < 1e-3 * max(1.0, cu["bits"].sum())
        tu = f.tables["tu"]
        luma = (tu["c_idx"] == 0) & (tu["x"] + tu["w"] <= w) & (tu["y"] + tu["h"] <= h)
        if luma.sum() == (tu["c_idx"] == 0).sum():
            assert abs(g["n_coeff"].sum() - tu["n_coeff"][luma].sum()) < 1e-2


def test_video_to_arrays_and_cli(clips, tmp_path):
    enc = ENCODERS[0]
    path = clips[(enc, "pan")]
    a = video_to_arrays(get_parser(MS.CODEC[enc]).frames(path), cell=8)
    assert a["qp"].shape == (20, 30, 40)
    out = tmp_path / "f.npz"
    subprocess.run([sys.executable, "-m", "codec_features.extract", "--codec", MS.CODEC[enc], path, str(out)],
                   check=True, cwd=ROOT, capture_output=True)
    z = np.load(out)
    assert z["mv_x"].shape == (20, 30, 40)
    assert list(z["frame_poc"]) == list(range(20))
