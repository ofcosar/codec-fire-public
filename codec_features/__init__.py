"""Compressed-domain feature extraction for codec-fire (HEVC, VP9, AV1, VVC)."""

from .base import PRED_INTER, PRED_INTRA, PRED_SKIP, CompressedDomainParser, Frame
from .grid import CODEC_CHANNELS, COMMON_CHANNELS, HEVC_CHANNELS, grid_shape, rasterize, video_to_arrays

CODECS = ("hevc", "vp9", "av1", "vvc")

# codec names, and the encoder names of codecfire.encode, that select each parser
_ALIASES = {
    "hevc": "hevc", "h265": "hevc", "x265": "hevc", "libx265": "hevc",
    "vp9": "vp9", "libvpx-vp9": "vp9",
    "av1": "av1", "libaom-av1": "av1", "libsvtav1": "av1", "svt-av1": "av1",
    "vvc": "vvc", "h266": "vvc", "libvvenc": "vvc", "vvenc": "vvc",
}


def get_parser(codec: str, **kwargs) -> CompressedDomainParser:
    """Parser for a codec name ('hevc', 'vp9', 'av1', 'vvc') or an encoder name ('libsvtav1', ...)."""
    name = _ALIASES.get(codec.lower())
    if name == "hevc":
        from .hevc import HEVCParser
        return HEVCParser(**kwargs)
    if name == "vp9":
        from .vp9 import VP9Parser
        return VP9Parser(**kwargs)
    if name == "av1":
        from .av1 import AV1Parser
        return AV1Parser(**kwargs)
    if name == "vvc":
        from .vvc import VVCParser
        return VVCParser(**kwargs)
    raise ValueError(f"no parser for codec {codec!r} (available: {', '.join(CODECS)})")
