"""Reader for the self-describing text records of av1_dump, vp9_dump and vvc_dump.

Format (one record per line, fields separated by single spaces):

    H <format-version> <tool> <decoder-version>
    S <tag> <column> <column> ...     column names of the records with that tag
    F ...                             a frame; the records up to the next F belong to it
    <tag> ...                         any other record tag declared with S

All values are integers. `read_records` groups the lines into frames:
(frame values as a dict, {tag: {column: int64 array}}), plus the E records
(frames shown again) in a separate list.
"""

from __future__ import annotations

import subprocess
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

import numpy as np

Table = Dict[str, np.ndarray]


class RawFrame:
    __slots__ = ("values", "tables")

    def __init__(self, values: Dict[str, int], tables: Dict[str, Table]):
        self.values = values
        self.tables = tables


def _table(rows: List[str], cols: List[str]) -> Table:
    if rows:
        a = np.array(" ".join(rows).split(), dtype=np.int64)
        if a.size != len(rows) * len(cols):
            raise ValueError(f"malformed records: expected {len(cols)} fields per line")
        a = a.reshape(len(rows), len(cols))
    else:
        a = np.zeros((0, len(cols)), dtype=np.int64)
    return {c: a[:, i] for i, c in enumerate(cols)}


def read_records(lines: Iterable[str], format_version: int, tool: str,
                 header: Optional[dict] = None) -> Iterator[Tuple[str, object]]:
    """Yield ('frame', RawFrame) and ('show_existing', dict) items in stream order.

    `header`, if given, receives the H line's fields (version, tool, decoder).
    """
    schema: Dict[str, List[str]] = {}
    fv: Optional[Dict[str, int]] = None
    rows: Dict[str, List[str]] = {}
    seen_h = False

    def finish():
        tabs = {t: _table(rows.get(t, []), schema[t]) for t in schema if t not in ("F", "E")}
        return RawFrame(fv, tabs)

    for line in lines:
        line = line.rstrip("\n")
        if not line:
            continue
        tag, _, rest = line.partition(" ")
        if tag == "H":
            parts = rest.split(" ", 2)
            if int(parts[0]) != format_version or parts[1] != tool:
                raise ValueError(f"expected {tool} format {format_version}, got {line!r}")
            if header is not None:
                header.update(version=int(parts[0]), tool=parts[1],
                              decoder=parts[2] if len(parts) > 2 else "")
            seen_h = True
        elif tag == "S":
            t, *cols = rest.split()
            schema[t] = cols
        elif tag == "F":
            if not seen_h:
                raise ValueError("record stream does not start with an H line")
            if fv is not None:
                yield "frame", finish()
            vals = [int(v) for v in rest.split()]
            if len(vals) != len(schema["F"]):
                raise ValueError(f"bad F line ({len(vals)} fields, expected {len(schema['F'])}): {line[:200]!r}")
            fv = dict(zip(schema["F"], vals))
            rows = {}
        elif tag == "E":
            if fv is not None:
                yield "frame", finish()
                fv = None
            vals = [int(v) for v in rest.split()]
            yield "show_existing", dict(zip(schema["E"], vals))
        elif tag in schema:
            if fv is None:
                raise ValueError(f"{tag} record before any F record")
            rows.setdefault(tag, []).append(rest)
        else:
            raise ValueError(f"unknown record: {line[:200]!r}")
    if fv is not None:
        yield "frame", finish()


def run_dump(cmd: List[str], name: str) -> Iterator[str]:
    """Run a dump tool and yield its stdout lines; raise if it fails."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, bufsize=1 << 20)
    try:
        yield from proc.stdout
    finally:
        proc.stdout.close()
        err = proc.stderr.read()
        proc.stderr.close()
        rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"{name} failed on {cmd[1]} (exit {rc}): {err.strip()[-2000:]}")


def check_counts(fr: RawFrame, pairs) -> None:
    """pairs: ((frame value name, table tag), ...): record counts must match."""
    for key, tag in pairs:
        n = len(next(iter(fr.tables[tag].values()))) if fr.tables[tag] else 0
        if n != fr.values[key]:
            raise ValueError(f"frame {fr.values.get('dec_idx')}: {key}={fr.values[key]} but {n} {tag} records")
