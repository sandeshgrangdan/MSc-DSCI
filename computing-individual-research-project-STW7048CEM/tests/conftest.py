"""Shared fixtures for the MSC test suite.

The DuckDB database is opened READ-ONLY and shared across the whole session.
A pipeline stage may hold the write lock; unlimited concurrent readers are
permitted, a second writer is not.  No test may CREATE, DROP or ALTER.
"""

from __future__ import annotations

import sys
from pathlib import Path

import duckdb
import pytest
from src.config import DB_PATH as _DB_PATH

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = _DB_PATH

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def con() -> duckdb.DuckDBPyConnection:
    """Read-only handle on the analysis database."""
    if not DB_PATH.exists():
        pytest.skip(f"database not built: {DB_PATH}")
    connection = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        yield connection
    finally:
        connection.close()


@pytest.fixture(scope="session")
def scalar(con):
    """Run a query expected to yield a single value."""

    def _scalar(sql: str):
        return con.execute(sql).fetchone()[0]

    return _scalar
