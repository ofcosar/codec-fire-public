"""Codec-independent data model for compressed-domain features.

Every codec parser (HEVC now; VP9, AV1, VVC later) turns a bitstream into a
sequence of `Frame` objects in display order. A frame holds *block tables*:
plain dicts of equal-length numpy arrays, one row per block, with at least the
columns x, y, w, h (luma samples, relative to the displayed picture's top-left
corner). Which tables exist is codec-specific, but every parser must provide
the tables and columns needed by the common channels in `COMMON_CHANNELS`
(see codec_features/grid.py), so that all encoders can be put on one grid.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Dict, Iterator, Optional

import numpy as np

# prediction type codes shared by all codecs
PRED_INTRA = 0
PRED_INTER = 1
PRED_SKIP = 2

BlockTable = Dict[str, np.ndarray]


@dataclass
class Frame:
    """One decoded picture's compressed-domain syntax, in display order."""

    display_index: int          # 0-based position in display order
    decode_index: int           # 0-based position in decoding order
    poc: int                    # picture order count (or codec equivalent)
    frame_type: str             # 'I', 'P', 'B' (or a combination such as 'IP')
    width: int                  # displayed luma width
    height: int                 # displayed luma height
    coded_bytes: int            # bytes of the coded picture payload (codec-specific definition)
    tables: Dict[str, BlockTable] = field(default_factory=dict)
    meta: Dict[str, object] = field(default_factory=dict)


class CompressedDomainParser(abc.ABC):
    """Interface that every codec parser implements."""

    codec: str = ""

    @abc.abstractmethod
    def frames(self, path: str) -> Iterator[Frame]:
        """Yield the frames of the bitstream at `path` in display order."""

    def version(self) -> Optional[str]:
        """Version string of the underlying decoder/tool, for provenance."""
        return None


def empty_table(columns) -> BlockTable:
    return {c: np.zeros(0, dtype=np.int64) for c in columns}
