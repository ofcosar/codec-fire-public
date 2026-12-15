"""Compressed-domain feature extraction for codec-fire (HEVC now; VP9/AV1/VVC later)."""

from .base import PRED_INTER, PRED_INTRA, PRED_SKIP, CompressedDomainParser, Frame
from .grid import COMMON_CHANNELS, HEVC_CHANNELS, grid_shape, rasterize, video_to_arrays


def get_parser(codec: str, **kwargs) -> CompressedDomainParser:
    codec = codec.lower()
    if codec in ("hevc", "h265", "x265"):
        from .hevc import HEVCParser
        return HEVCParser(**kwargs)
    raise ValueError(f"no parser for codec {codec!r} yet (available: hevc)")
