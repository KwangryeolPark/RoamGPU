"""CLI formatting and parsing helpers."""

from __future__ import annotations

import re
import time


def parse_memory_mb(spec: str) -> int:
    """Parse memory size string like '24G', '16384M', or '24' (default GiB) into MiB."""
    s = spec.strip().upper()
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(G|GB|GIB|M|MB|MIB)?", s)
    if not m:
        raise ValueError(f"Invalid memory specification: {spec!r}")
    val = float(m.group(1))
    unit = m.group(2) or "G"
    if unit.startswith("G"):
        return int(val * 1024)
    return int(val)


def format_duration(start: float | None, end: float | None = None) -> str:
    """Format elapsed seconds as HH:MM:SS."""
    if not start:
        return "-"
    secs = max(0, int((end or time.time()) - start))
    h, rem = divmod(secs, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def format_age(ts: float) -> str:
    """Format timestamp age as e.g. '5s', '3m', or 'never'."""
    if not ts:
        return "never"
    secs = max(0, int(time.time() - ts))
    if secs < 60:
        return f"{secs}s ago"
    if secs < 3600:
        return f"{secs // 60}m ago"
    return f"{secs // 3600}h ago"


def print_table(headers: list[str], rows: list[list[str]]) -> None:
    """Print an aligned plain-text table."""
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(str(cell)))
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    print(fmt.format(*headers))
    print(fmt.format(*["-" * w for w in widths]))
    for row in rows:
        print(fmt.format(*[str(c) for c in row]))
