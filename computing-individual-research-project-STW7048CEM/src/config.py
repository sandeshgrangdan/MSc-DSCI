"""Single source of truth for which estate the pipeline analyses.

The employer withdrew permission for the real Cost and Usage Report, so the
thesis is built on a synthetic estate generated from stated assumptions (see
``src/synth/generate.py``).  Every module resolves its database path
through here, so there is one switch rather than nine.

``MSC_DATA_SOURCE`` selects the estate and **defaults to synthetic**, so a run
that forgets to set it cannot accidentally reach the withdrawn data.

    MSC_DATA_SOURCE=synthetic   data/processed/synth.duckdb   (default)
    MSC_DATA_SOURCE=real        data/processed/cur.duckdb     (not for submission)
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SOURCE = os.environ.get("MSC_DATA_SOURCE", "synthetic")

if SOURCE == "synthetic":
    DB_PATH = ROOT / "data" / "processed" / "synth.duckdb"
    SOURCE_DIR = ROOT / "data" / "synthetic" / "cur"
    ESTATE = "synthetic"
elif SOURCE == "real":
    DB_PATH = ROOT / "data" / "processed" / "cur.duckdb"
    SOURCE_DIR = ROOT / "data" / "s3"
    ESTATE = "real (permission withdrawn - not for submission)"
else:
    raise ValueError(
        f"MSC_DATA_SOURCE must be 'synthetic' or 'real', got {SOURCE!r}"
    )


def db_path() -> str:
    """Path to the analysis database for the selected estate."""
    return str(DB_PATH)
