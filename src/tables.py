"""Write result tables as CSV (via pandas) and Markdown (paper format)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import config


def to_markdown(headers: list[str], rows: list[list]) -> str:
    head = "| " + " | ".join(str(h) for h in headers) + " |"
    sep = "| " + " | ".join("---" for _ in headers) + " |"
    body = [
        "| " + " | ".join("" if c is None else str(c) for c in row) + " |"
        for row in rows
    ]
    return "\n".join([head, sep, *body])


def write_table(
    name: str, headers: list[str], rows: list[list], run_tag: str = "", title: str | None = None
) -> str:
    """Write ``<name>.csv`` and ``<name>.md`` under outputs/results. Returns md."""
    config.ensure_dirs()
    prefix = f"{run_tag}_" if run_tag else ""
    df = pd.DataFrame(rows, columns=headers)
    csv_path = config.RESULTS_DIR / f"{prefix}{name}.csv"
    df.to_csv(csv_path, index=False)

    md = to_markdown(headers, rows)
    md_doc = (f"### {title}\n\n" if title else "") + md + "\n"
    (config.RESULTS_DIR / f"{prefix}{name}.md").write_text(md_doc, encoding="utf-8")
    return md_doc
