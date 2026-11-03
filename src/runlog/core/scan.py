"""Secret scan: key-like strings and known secret values, reported by place, never by text."""

from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from runlog.core.redact import key_like_kinds

SECRET = "secret-value"
# Version control, environments, tool caches and raw runs (git-ignored; validated separately).
SKIP_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "node_modules",
        "__pycache__",
        "runs",
        ".mypy_cache",
        ".ruff_cache",
        ".pytest_cache",
    }
)


class Finding(BaseModel):
    model_config = ConfigDict(frozen=True)

    path: Path
    line: int
    kind: str  # SECRET or a key-like kind from runlog.core.redact.KEY_PATTERNS

    def __str__(self) -> str:
        return f"{self.path}:{self.line}:{self.kind}"


def text_findings(text: str, secrets: Sequence[str] = ()) -> Iterator[tuple[int, str]]:
    """(line number, kind) for every secret value and key-like string in `text`."""
    secrets = [s for s in secrets if s]
    for number, line in enumerate(text.splitlines(), start=1):
        if any(s in line for s in secrets):
            yield number, SECRET
        for kind in key_like_kinds(line):
            yield number, kind


def _files(path: Path) -> Iterator[Path]:
    if path.is_file():
        yield path
        return
    for child in sorted(path.iterdir()):
        if child.is_symlink():
            continue
        if child.is_dir():
            if child.name not in SKIP_DIRS:
                yield from _files(child)
        elif child.is_file():
            yield child


def _text(path: Path) -> str | None:
    """The file as text, or None for a binary file (one holding a NUL byte, as git decides)."""
    data = path.read_bytes()
    if b"\0" in data:
        return None
    return data.decode("utf-8", errors="replace")


def scan_paths(paths: Iterable[Path], *, secrets: Sequence[str] = ()) -> list[Finding]:
    """Findings in every text file under `paths`, skipping SKIP_DIRS and binary files."""
    findings: list[Finding] = []
    for root in paths:
        for path in _files(root):
            text = _text(path)
            if text is None:
                continue
            findings.extend(
                Finding(path=path, line=n, kind=kind) for n, kind in text_findings(text, secrets)
            )
    return findings
