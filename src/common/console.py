"""Console helper for the command-line entry points."""

from __future__ import annotations

import sys


def utf8_console() -> None:
    """Print Vietnamese / θ / λ safely when Windows defaults stdout to a legacy code page."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
