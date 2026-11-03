"""The canary (ENGINEERING.md section 11): the owner's real Azure values, read in memory only,
appear in no committed fixture, schema or run log.

Nothing here prints a value. Assertions compare file lists and counts only, so even a failure
names files, never secrets. Skipped where the secrets file does not exist (a fresh clone).
"""

from pathlib import Path

import pytest

from runlog.config import Settings
from runlog.core.redact import Redactor, load_env_values
from runlog.core.scan import SECRET, SKIP_DIRS, scan_paths, text_findings

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[1]


def _env_path() -> Path:
    path = Settings().env_azure_path
    return path if path.is_absolute() else ROOT / path


@pytest.fixture(scope="module")
def canaries() -> list[str]:
    path = _env_path()
    if not path.is_file():
        pytest.skip("no .env.azure on this machine")
    values = load_env_values(path)
    if not values:
        pytest.fail("the secrets file holds no canary values")
    return values


def _runs_dirs() -> list[Path]:
    found: list[Path] = []
    for parent, dirs, _ in ROOT.walk():
        if parent.name == "runs":
            found.append(parent)
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS - {"runs"}]
    return found


def _leaking_files(paths: list[Path], canaries: list[str]) -> list[str]:
    """Files under `paths` holding a canary value, relative to the repo (no values, no lines)."""
    findings = scan_paths([p for p in paths if p.exists()], secrets=canaries)
    return sorted({f.path.relative_to(ROOT).as_posix() for f in findings if f.kind == SECRET})


def test_no_fixture_schema_or_run_holds_a_secret(canaries: list[str]) -> None:
    checked = [ROOT / "tests" / "fixtures", ROOT / "schemas", ROOT / "results", *_runs_dirs()]
    # scan_paths skips runs/ when walking a tree, so each runs/ dir is passed as a root itself.
    assert _leaking_files(checked, canaries) == []


def test_the_redactor_removes_every_canary(canaries: list[str]) -> None:
    redactor = Redactor(canaries)
    leaks = [i for i, value in enumerate(canaries) if value in redactor.text(f"a {value} b")]
    assert leaks == []


def test_the_canary_check_would_catch_a_leak(canaries: list[str]) -> None:
    """Guards against a canary list that cannot match anything. In memory: a real value is never
    written to disk, not even to a temp file."""
    missed = [
        i
        for i, value in enumerate(canaries)
        if (1, SECRET) not in text_findings(f"x {value} y", canaries)
    ]
    assert missed == []
