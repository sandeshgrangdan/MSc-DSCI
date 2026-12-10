"""Tests for src/pseudonymise.py.

The salt tests are the reason this file exists.  An empty or missing HMAC key
would reduce the pseudonymisation to an unkeyed digest of the employer's
production identifiers, which is reversible by dictionary attack over the
12-digit account-id space and would be a real disclosure.  Both conditions must
raise rather than degrade quietly.
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.pseudonymise as ps  # noqa: E402

REAL_ACCOUNT_ID = "123456789012"
# Deliberately fictional. The real brand literals live outside the source tree
# (see LITERALS_PATH); planting a fake one here tests the same code path without
# writing the employer's name into a file that could be published.
FAKE_BRAND = "acmewidgetsglobal"


def _reload_with_salt(monkeypatch, salt_path) -> object:
    """Re-import the module so SALT_PATH and the lru_caches are rebuilt."""
    monkeypatch.setenv("MSC_SALT_PATH", str(salt_path))
    return importlib.reload(ps)


@pytest.fixture(autouse=True)
def _restore_module():
    """Undo any reload performed by a test, so ordering cannot leak state."""
    yield
    importlib.reload(ps)


# --------------------------------------------------------------------------
# hashing behaviour
# --------------------------------------------------------------------------

def test_hashing_is_deterministic_across_calls():
    ps.pseudonymise.cache_clear()
    first = ps.pseudonymise(REAL_ACCOUNT_ID)
    ps.pseudonymise.cache_clear()
    second = ps.pseudonymise(REAL_ACCOUNT_ID)
    assert first == second
    assert first is not None


def test_different_inputs_give_different_outputs():
    outputs = {ps.pseudonymise(f"resource-{i}") for i in range(512)}
    assert len(outputs) == 512


def test_none_and_empty_pass_through_unchanged():
    assert ps.pseudonymise(None) is None
    assert ps.pseudonymise("") == ""


def test_output_never_contains_the_input():
    for value in (REAL_ACCOUNT_ID, FAKE_BRAND, "i-0abc123def456", "A" * 8):
        out = ps.pseudonymise(value, prefix="r_")
        assert value not in out
        assert value.lower() not in out.lower()


def test_prefix_is_applied_and_length_respected():
    out = ps.pseudonymise(REAL_ACCOUNT_ID, prefix="r_", length=16)
    assert out.startswith("r_")
    assert len(out) == len("r_") + 16


# --------------------------------------------------------------------------
# verify_clean — the submission gate
# --------------------------------------------------------------------------

def test_verify_clean_detects_planted_account_id(tmp_path):
    planted = tmp_path / "chapter.tex"
    planted.write_text(f"The estate runs in account {REAL_ACCOUNT_ID} throughout.\n")
    leaks = ps.verify_clean([planted])
    assert leaks, "a planted 12-digit account id was not detected"
    assert any(snippet == REAL_ACCOUNT_ID for _, snippet in leaks)


def test_verify_clean_detects_planted_brand_literal(tmp_path, monkeypatch):
    """A literal listed in LITERALS_PATH must be caught in a scanned file.

    The literals file is supplied by the test rather than read from the real
    one, so the suite never needs the employer's actual brand name present.
    """
    literals = tmp_path / "literals.json"
    literals.write_text(json.dumps([FAKE_BRAND]))
    monkeypatch.setenv("MSC_LITERALS_PATH", str(literals))
    mod = importlib.reload(ps)

    planted = tmp_path / "notes.md"
    planted.write_text(f"bucket owned by {FAKE_BRAND}, see the export\n")
    leaks = mod.verify_clean([planted])
    assert leaks, "a planted brand literal was not detected"
    assert any(snippet == FAKE_BRAND for _, snippet in leaks)


def test_missing_literals_file_is_not_fatal(tmp_path, monkeypatch):
    """A missing literals file must degrade to 'nothing extra to redact'.

    Unlike the salt, an absent literals list cannot silently weaken the hashing,
    so it should not raise -- but it must also not crash a scan.
    """
    monkeypatch.setenv("MSC_LITERALS_PATH", str(tmp_path / "does_not_exist.json"))
    mod = importlib.reload(ps)
    assert mod.redact_literals() == ()
    clean = tmp_path / "ok.md"
    clean.write_text("nothing sensitive here\n")
    assert mod.verify_clean([clean]) == []


def test_verify_clean_passes_a_clean_file(tmp_path):
    clean = tmp_path / "clean.md"
    clean.write_text("Account A1 spent $98,538.16 on resource r_6ac8449441d53bec.\n")
    assert ps.verify_clean([clean]) == []


# --------------------------------------------------------------------------
# salt handling — the most important tests in the suite
# --------------------------------------------------------------------------

def test_missing_salt_file_raises(monkeypatch, tmp_path):
    missing = tmp_path / "does_not_exist_salt"
    assert not missing.exists()
    module = _reload_with_salt(monkeypatch, missing)
    with pytest.raises(FileNotFoundError):
        module.pseudonymise(REAL_ACCOUNT_ID)


def test_empty_salt_file_raises(monkeypatch, tmp_path):
    empty = tmp_path / "empty_salt"
    empty.write_text("")
    module = _reload_with_salt(monkeypatch, empty)
    with pytest.raises(ValueError):
        module.pseudonymise(REAL_ACCOUNT_ID)


def test_whitespace_only_salt_file_raises(monkeypatch, tmp_path):
    """The reader strips, so a whitespace-only file is an empty key too."""
    blank = tmp_path / "blank_salt"
    blank.write_text("   \n\t\n")
    module = _reload_with_salt(monkeypatch, blank)
    with pytest.raises(ValueError):
        module.pseudonymise(REAL_ACCOUNT_ID)


def test_a_different_salt_produces_a_different_digest(monkeypatch, tmp_path):
    """Proves the salt is actually keying the HMAC and not being ignored."""
    salt_a = tmp_path / "salt_a"
    salt_a.write_text("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")
    salt_b = tmp_path / "salt_b"
    salt_b.write_text("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb")

    module = _reload_with_salt(monkeypatch, salt_a)
    digest_a = module.pseudonymise(REAL_ACCOUNT_ID)
    module = _reload_with_salt(monkeypatch, salt_b)
    digest_b = module.pseudonymise(REAL_ACCOUNT_ID)

    assert digest_a != digest_b
