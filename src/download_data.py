"""Download the three English RGB testbeds into ``data/``.

Only the *data* files are fetched (not the reference implementation code).
Source: https://github.com/chen700564/RGB (MIT-licensed data).
"""
from __future__ import annotations

import sys
import urllib.request

from . import config

BASE = "https://raw.githubusercontent.com/chen700564/RGB/master/data"
FILES = ["en_refine.json", "en_int.json", "en_fact.json"]


def main() -> int:
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        dest = config.DATA_DIR / name
        if dest.exists() and dest.stat().st_size > 0:
            print(f"[skip] {name} already present ({dest.stat().st_size} bytes)")
            continue
        url = f"{BASE}/{name}"
        print(f"[get ] {url}")
        urllib.request.urlretrieve(url, dest)
        print(f"[ok  ] {name} ({dest.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
