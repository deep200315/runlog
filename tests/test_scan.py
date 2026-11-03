"""The secret scan reports path, line and kind for every key-like string or canary value, and never
the matched text. Fake keys are assembled at run time, so this file itself scans clean."""

from pathlib import Path

import pytest

from runlog.core.scan import SECRET, Finding, scan_paths

ROOT = Path(__file__).resolve().parents[1]
CANARY = "canary-" + "Rr4" * 6
FAKE_HEX32 = "5d" * 16
FAKE_HF = "hf_" + "Mn8" * 8


@pytest.mark.integration
def test_findings_name_path_line_and_kind_only(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text(f"fine\nkey {FAKE_HEX32}\n\n{CANARY} and {FAKE_HF}\n")
    findings = scan_paths([tmp_path], secrets=[CANARY])
    path = tmp_path / "notes.txt"
    assert findings == [
        Finding(path=path, line=2, kind="azure-key-hex"),
        Finding(path=path, line=4, kind=SECRET),
        Finding(path=path, line=4, kind="hf-token"),
    ]
    assert str(findings[0]) == f"{path}:2:azure-key-hex"
    dumped = " ".join(f.model_dump_json() for f in findings)
    assert CANARY not in dumped and FAKE_HEX32 not in dumped and FAKE_HF not in dumped


@pytest.mark.integration
def test_skips_tool_dirs_runs_binaries_and_symlinks(tmp_path: Path) -> None:
    leak = f"key {FAKE_HEX32}\n"
    for skipped in [".git", ".venv", "node_modules", "__pycache__", "runs", ".pytest_cache"]:
        (tmp_path / skipped).mkdir()
        (tmp_path / skipped / "f.txt").write_text(leak)
    (tmp_path / "blob.bin").write_bytes(b"\0\1" + leak.encode())
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text(leak)
    (tmp_path / "link.txt").symlink_to(tmp_path / "src" / "a.py")
    assert scan_paths([tmp_path]) == [
        Finding(path=tmp_path / "src" / "a.py", line=1, kind="azure-key-hex")
    ]


@pytest.mark.integration
def test_an_explicit_file_is_scanned_even_inside_a_skipped_dir(tmp_path: Path) -> None:
    (tmp_path / "runs").mkdir()
    target = tmp_path / "runs" / "calls.jsonl"
    target.write_text(f'{{"error": "{CANARY}"}}\n')
    assert scan_paths([target], secrets=[CANARY]) == [Finding(path=target, line=1, kind=SECRET)]


@pytest.mark.integration
def test_invalid_utf8_text_is_still_scanned(tmp_path: Path) -> None:
    (tmp_path / "latin1.txt").write_bytes(b"caf\xe9 " + CANARY.encode() + b"\n")
    assert [f.kind for f in scan_paths([tmp_path], secrets=[CANARY])] == [SECRET]


@pytest.mark.integration
def test_fixtures_schemas_and_this_repo_scan_clean() -> None:
    """The committed fixtures, schemas, docs and code hold no key-like string."""
    assert scan_paths([ROOT]) == []
