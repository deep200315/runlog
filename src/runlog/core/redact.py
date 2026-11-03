"""Redaction of URL hosts, key-like strings and known secret values in free text.

Everything a run stores passes through `Redactor` first. `validate` and `scan` reuse the same
patterns to prove nothing slipped through, so a pattern added here is enforced everywhere.
"""

import re
from collections.abc import Collection, Iterator, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from runlog.config import get_settings

REDACTED = "[redacted]"
REDACTED_HOST = "[host]"

# scheme://[userinfo@]host. The host stops at the port, path, query, fragment, quotes or brackets,
# so a host already replaced by "[host]" never matches again.
URL_HOST = re.compile(
    r"(?P<scheme>\b[A-Za-z][A-Za-z0-9+.-]*://)"
    r"(?P<userinfo>[^\s/?#@\"'<>]*@)?"
    r"(?P<host>[^\s/?#:@\"'<>()\[\]{},;\\|^`]+)"
)

# kind -> pattern. Each value group is redacted; the text around it is kept for readability.
# sha256 digests (64 hex), git SHAs (40 hex) and hyphenated UUIDs never match.
KEY_PATTERNS: dict[str, re.Pattern[str]] = {
    "openai-key": re.compile(r"\b(?P<value>sk-[A-Za-z0-9_-]{16,})"),
    "hf-token": re.compile(r"\b(?P<value>hf_[A-Za-z0-9]{20,})"),
    "bearer-token": re.compile(r"(?i)\bbearer\s+(?P<value>[A-Za-z0-9._~+/=-]{16,})"),
    "api-key-value": re.compile(
        r"(?i)(?<![A-Za-z0-9])(?:x-api-key|api[-_]?key|authorization)[\"']?\s*[:=]\s*[\"']?"
        r"(?:(?:basic|token)\s+)?(?P<value>[A-Za-z0-9._~+/=-]{16,})"
    ),
    # Azure resource keys: 32 hex characters as a whole word ("_" counts as a separator).
    "azure-key-hex": re.compile(r"(?<![0-9A-Za-z])(?P<value>[0-9a-fA-F]{32})(?![0-9A-Za-z])"),
    # Azure's newer keys: 84 base64 characters with upper, lower and digits.
    "azure-key-base64": re.compile(
        r"(?<![A-Za-z0-9+/=])"
        r"(?=[A-Za-z0-9+/]{0,83}[0-9])(?=[A-Za-z0-9+/]{0,83}[a-z])(?=[A-Za-z0-9+/]{0,83}[A-Z])"
        r"(?P<value>[A-Za-z0-9+/]{84}={0,2})(?![A-Za-z0-9+/=])"
    ),
}

# Variables whose values are written into every call record by design (deployment and model
# names), so they cannot serve as canaries.
_PUBLIC_ENV_SUFFIXES = ("_DEPLOYMENT", "_MODEL")
# Shorter values (flags, small numbers) are not keys and would match everywhere.
_MIN_CANARY_LEN = 8


def key_like_kinds(s: str) -> list[str]:
    """The kinds of key-like strings in `s` (never the strings themselves)."""
    return [kind for kind, pattern in KEY_PATTERNS.items() if pattern.search(s)]


def private_hosts(s: str, public_hosts: Collection[str]) -> int:
    """How many URL hosts in `s` are neither redacted nor public."""
    return sum(1 for m in URL_HOST.finditer(s) if _host(m) not in public_hosts)


def _host(m: re.Match[str]) -> str:
    return m["host"].rstrip(".").lower()


def _sub_value(m: re.Match[str]) -> str:
    start, end = m.span("value")
    whole = m.group(0)
    return whole[: start - m.start()] + REDACTED + whole[end - m.start() :]


class Redactor:
    """Redacts free text before it is stored. Secret values given here are removed verbatim."""

    def __init__(
        self, secrets: Sequence[str] = (), public_hosts: Collection[str] | None = None
    ) -> None:
        # Longest first, so a secret that contains another is removed whole.
        self._secrets = sorted({s for s in secrets if s}, key=len, reverse=True)
        self._public = (
            get_settings().public_hosts
            if public_hosts is None
            else frozenset(h.lower() for h in public_hosts)
        )

    def text(self, s: str) -> str:
        for secret in self._secrets:
            s = s.replace(secret, REDACTED)
        s = URL_HOST.sub(self._url, s)
        for pattern in KEY_PATTERNS.values():
            s = pattern.sub(_sub_value, s)
        return s

    def _url(self, m: re.Match[str]) -> str:
        userinfo = f"{REDACTED}@" if m["userinfo"] else ""
        host = _host(m)
        if host in self._public:
            # Keep a sentence's full stop after a public host.
            return f"{m['scheme']}{userinfo}{m['host']}"
        trailing = m["host"][len(m["host"].rstrip(".")) :]
        return f"{m['scheme']}{userinfo}{REDACTED_HOST}{trailing}"

    def json(self, value: Any) -> Any:
        """Redacts every string in a JSON value, dict keys included."""
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, list):
            return [self.json(v) for v in value]
        if isinstance(value, dict):
            return {
                (self.text(k) if isinstance(k, str) else k): self.json(v) for k, v in value.items()
            }
        return value


def _dotenv_pairs(path: Path) -> Iterator[tuple[str, str]]:
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, _, value = line.removeprefix("export ").partition("=")
        value = value.strip()
        if value[:1] in ("'", '"'):
            end = value.find(value[0], 1)
            value = value[1:end] if end > 0 else value[1:]
        else:
            value = value.split(" #", 1)[0].rstrip()
        yield name.strip(), value


def load_env_values(path: Path) -> list[str]:
    """The secret values of a dotenv file, read in memory only, to use as canaries.

    Deployment and model names (`*_DEPLOYMENT`, `*_MODEL`) are left out, since every call record
    names its deployment on purpose, and so are values under 8 characters. For a URL value, its
    host is returned too, so a bare host is caught.
    Never print or log the result.
    """
    values: list[str] = []
    for name, value in _dotenv_pairs(path):
        if len(value) < _MIN_CANARY_LEN or name.upper().endswith(_PUBLIC_ENV_SUFFIXES):
            continue
        values.append(value)
        if "://" in value:
            host = urlsplit(value).hostname
            if host:
                values.append(host)
    return values
