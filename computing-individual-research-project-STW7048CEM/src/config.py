"""Single source of truth for where the data lives.

A real Cost and Usage Report is private business data, so the thesis is built
on a synthetic estate generated from stated assumptions (see
``src/synth/generate.py``).  Every module resolves its database path through
here, so the location is set in one place rather than nine.

    data/synthetic/cur            the generated bill (Parquet)
    data/processed/synth.duckdb   the analysis database
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DB_PATH = ROOT / "data" / "processed" / "synth.duckdb"
SOURCE_DIR = ROOT / "data" / "synthetic" / "cur"


def db_path() -> str:
    """Path to the analysis database."""
    return str(DB_PATH)
