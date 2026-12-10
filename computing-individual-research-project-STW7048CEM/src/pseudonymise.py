"""Pseudonymisation for the CUR dataset.

Identifiers are hashed with HMAC-SHA256 under a salt held outside the repository
(``~/.msc_pseudonym_salt``).  Hashing is deterministic, so joins survive, but the
mapping cannot be reversed without the salt.

Account IDs additionally get a stable short alias (A1..An) ordered by spend, so
the thesis can refer to "A1" rather than a 24-character digest.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
from functools import lru_cache
from pathlib import Path

SALT_PATH = Path(os.environ.get("MSC_SALT_PATH", Path.home() / ".msc_pseudonym_salt"))

# Brand-bearing strings that must never reach the thesis or a public repo.
#
# These are held OUTSIDE the source tree, because writing the employer's bucket
# and brand names into a redaction list would publish the very strings the list
# exists to suppress.  The file is a JSON array of strings, mode 600.
LITERALS_PATH = Path(
    os.environ.get("MSC_LITERALS_PATH", Path.home() / ".msc_redact_literals.json")
)


@lru_cache(maxsize=1)
def redact_literals() -> tuple[str, ...]:
    """Load the literals to redact. Missing file means nothing extra to redact."""
    if not LITERALS_PATH.exists():
        return ()
    try:
        return tuple(json.loads(LITERALS_PATH.read_text()))
    except (OSError, ValueError):
        return ()

ACCOUNT_ID_RE = re.compile(r"\b\d{12}\b")
ARN_RE = re.compile(r"arn:aws[a-z-]*:[^\s\"',]+")


@lru_cache(maxsize=1)
def _salt() -> bytes:
    if not SALT_PATH.exists():
        raise FileNotFoundError(
            f"Pseudonymisation salt not found at {SALT_PATH}. "
            "Create one with: head -c 32 /dev/urandom | base64 > ~/.msc_pseudonym_salt"
        )
    salt = SALT_PATH.read_bytes().strip()
    if not salt:
        raise ValueError(f"Salt file {SALT_PATH} is empty.")
    return salt


@lru_cache(maxsize=1_000_000)
def pseudonymise(value: str | None, prefix: str = "", length: int = 16) -> str | None:
    """Deterministically hash one identifier. ``None`` and empty pass through."""
    if value is None or value == "":
        return value
    digest = hmac.new(_salt(), str(value).encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{prefix}{digest[:length]}"


def redact_text(text: str) -> str:
    """Strip brand names, account IDs and ARNs from free text (log lines, paths)."""
    for literal in redact_literals():
        text = text.replace(literal, "[REDACTED]")
    text = ACCOUNT_ID_RE.sub(lambda m: pseudonymise(m.group(0), prefix="acct_"), text)
    text = ARN_RE.sub(lambda m: pseudonymise(m.group(0), prefix="arn_"), text)
    return text


def account_aliases(account_ids_by_spend: list[str]) -> dict[str, str]:
    """Map raw account IDs to stable A1..An aliases, ordered by spend descending."""
    return {acct: f"A{i}" for i, acct in enumerate(account_ids_by_spend, start=1)}


def verify_clean(paths: list[Path]) -> list[tuple[Path, str]]:
    """Scan files for leaked identifiers. Returns (path, offending snippet) pairs.

    This is the submission gate: it must return an empty list.
    """
    leaks: list[tuple[Path, str]] = []
    for path in paths:
        if not path.is_file():
            continue
        try:
            text = path.read_text(errors="ignore")
        except (OSError, UnicodeDecodeError):
            continue
        for literal in redact_literals():
            if literal in text:
                leaks.append((path, literal))
        for match in ACCOUNT_ID_RE.findall(text):
            leaks.append((path, match))
    return leaks


if __name__ == "__main__":
    import sys

    targets = [Path(p) for p in sys.argv[1:]] or [
        p for d in ("thesis", "notebooks", "reports") for p in Path(d).rglob("*")
    ]
    found = verify_clean(targets)
    if found:
        print(f"LEAKS FOUND ({len(found)}):")
        for path, snippet in found[:40]:
            print(f"  {path}: {snippet}")
        sys.exit(1)
    print(f"clean — {len(targets)} paths scanned, no identifiers leaked")
