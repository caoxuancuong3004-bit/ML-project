"""Download the public SMS dataset (Tran et al., 2026, CC BY 4.0) to data/raw/public_tran2026.csv.

Owner: Cường
Usage: python -m src.data.fetch_public

The URL is pinned to one commit and the file is checked against its SHA-256, so everybody builds
the same v0. An existing file with other content is never overwritten.
"""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

from src.common import paths

URL = ("https://raw.githubusercontent.com/trannguyenthaituan251209/vietnamese_sms_dataset/"
       "464a028878023598e16f2f344ee36f7d5d74257f/full_dataset.csv")
SHA256 = "710cd7b56ef1b4aa82e72c1be0f46a5c89a5fdce8382b30874b3cea494d16e3e"
TARGET = paths.RAW / "public_tran2026.csv"


def fetch(url: str = URL, out: Path = TARGET, sha256: str = SHA256) -> bool:
    """True if the file was downloaded, False if it was already there."""
    if out.exists():
        if hashlib.sha256(out.read_bytes()).hexdigest() == sha256:
            return False
        raise FileExistsError(f"{out} is not the expected file; move it away to download again")
    with urllib.request.urlopen(url, timeout=60) as r:
        data = r.read()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"{url} does not have the expected SHA-256; nothing was saved")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    return True


def main() -> None:
    print(("downloaded " if fetch() else "already there: ") + str(TARGET))


if __name__ == "__main__":
    main()
