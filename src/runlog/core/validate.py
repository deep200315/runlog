"""`runlog validate`: every guarantee of ENGINEERING.md section 11, checked on a run directory.

Messages name files and line numbers. They never quote a secret: every message is redacted with
the given secrets before it is returned, and validation errors never include the input.
"""

import json
from collections import Counter
from collections.abc import Collection, Sequence
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from runlog.config import get_settings
from runlog.core.redact import Redactor, private_hosts
from runlog.core.scan import SECRET, text_findings
from runlog.schemas import (
    JSON_SCHEMAS,
    SCHEMA_VERSION,
    CallRecord,
    ItemRecord,
    LogLine,
    Manifest,
    Status,
    Summary,
)

MANIFEST = "manifest.json"
CALLS = "calls.jsonl"
ITEMS = "items.jsonl"
SUMMARY = "summary.json"
RUN_LOG = "run.log"
PAYLOADS = "payloads"


class ValidationReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    ok: bool
    errors: list[str] = []
    warnings: list[str] = []

    @model_validator(mode="after")
    def _ok_means_no_errors(self) -> Self:
        if self.ok == bool(self.errors):
            raise ValueError("ok must be true exactly when there are no errors")
        return self


def describe(e: ValidationError) -> str:
    """A validation error as loc: msg pairs, without the input (which may hold a secret)."""
    parts = []
    for err in e.errors(include_url=False, include_input=False, include_context=False):
        loc = ".".join(str(p) for p in err["loc"]) or "(record)"
        parts.append(f"{loc}: {err['msg']}")
    return "; ".join(parts)


def _read_model[M: BaseModel](path: Path, model: type[M], errors: list[str]) -> M | None:
    try:
        return model.model_validate_json(path.read_bytes())
    except ValidationError as e:
        errors.append(f"{path.name}: {describe(e)}")
        return None


def _read_lines[M: BaseModel](
    path: Path, model: type[M], errors: list[str], *, required: bool
) -> list[tuple[int, M]]:
    """(line number, record) for every valid line; an error for every invalid one."""
    if not path.is_file():
        if required:
            errors.append(f"{path.name}: missing")
        return []
    records = []
    for number, line in enumerate(path.read_bytes().splitlines(), start=1):
        if not line.strip():
            errors.append(f"{path.name}:{number}: blank line")
            continue
        try:
            records.append((number, model.model_validate_json(line)))
        except ValidationError as e:
            errors.append(f"{path.name}:{number}: {describe(e)}")
    return records


def _check_unique(
    calls: list[tuple[int, CallRecord]], items: list[tuple[int, ItemRecord]], errors: list[str]
) -> None:
    first_call: dict[str, int] = {}
    for number, call in calls:
        if call.call_id in first_call:
            first = first_call[call.call_id]
            errors.append(f"{CALLS}:{number}: call_id {call.call_id!r} repeats line {first}")
        first_call.setdefault(call.call_id, number)
    first_item: dict[tuple[str, str], int] = {}
    for number, item in items:
        key = (item.item_id, item.arm)
        if key in first_item:
            errors.append(
                f"{ITEMS}:{number}: item {item.item_id!r} of arm {item.arm!r} "
                f"repeats line {first_item[key]}"
            )
        first_item.setdefault(key, number)


def _check_ledger(
    manifest: Manifest, calls: list[tuple[int, CallRecord]], errors: list[str]
) -> None:
    """Real calls with a ledger_seq equal the ledger delta; each seq is unique and in range."""
    before, after = manifest.budget.ledger_before, manifest.budget.ledger_after
    ledgered = [(n, c, c.ledger_seq) for n, c in calls if c.ledger_seq is not None]
    for number, call, _ in ledgered:
        if not call.real:
            errors.append(f"{CALLS}:{number}: a fake call has a ledger_seq")
    if before is None or after is None:
        if ledgered:
            errors.append(
                f"{CALLS}:{ledgered[0][0]}: ledger_seq is set, but {MANIFEST} budget has no "
                "ledger_before and ledger_after"
            )
        return
    n_real = sum(1 for _, call, _ in ledgered if call.real)
    if n_real != after - before:
        errors.append(
            f"{CALLS}: {n_real} real calls carry a ledger_seq, but {MANIFEST} budget moved the "
            f"ledger by {after - before} ({before} -> {after})"
        )
    first: dict[int, int] = {}
    for number, _, seq in ledgered:
        if seq in first:
            errors.append(f"{CALLS}:{number}: ledger_seq {seq} repeats line {first[seq]}")
        first.setdefault(seq, number)
        if not before < seq <= after:
            errors.append(f"{CALLS}:{number}: ledger_seq {seq} is outside ({before}, {after}]")


def _check_payloads(
    run_dir: Path, manifest: Manifest, calls: list[tuple[int, CallRecord]], errors: list[str]
) -> None:
    if not manifest.log_payloads and (run_dir / PAYLOADS).exists():
        errors.append(f"{PAYLOADS}/: exists, but {MANIFEST} has log_payloads off")
    root = run_dir.resolve()
    for number, call in calls:
        if call.payload_path is None:
            continue
        if not manifest.log_payloads:
            errors.append(f"{CALLS}:{number}: payload_path is set, but log_payloads is off")
        target = (run_dir / call.payload_path).resolve()
        if not target.is_relative_to(root) or not target.is_file():
            errors.append(
                f"{CALLS}:{number}: payload_path {call.payload_path!r} is not a file in the run"
            )


def _check_summary(
    run_dir: Path,
    manifest: Manifest,
    calls: list[tuple[int, CallRecord]],
    items: list[tuple[int, ItemRecord]],
    errors: list[str],
    warnings: list[str],
) -> None:
    path = run_dir / SUMMARY
    if not path.is_file():
        if manifest.status is Status.SUCCEEDED:
            errors.append(f"{SUMMARY}: missing for a succeeded run")
        else:
            warnings.append(f"{SUMMARY}: missing (the run is {manifest.status})")
        return
    summary = _read_model(path, Summary, errors)
    if summary is None:
        return
    if (summary.run_id, summary.experiment) != (manifest.run_id, manifest.experiment):
        errors.append(f"{SUMMARY}: run_id or experiment differs from {MANIFEST}")
    # Calls count toward the arm they name; a call without an arm belongs to no arm.
    counted = {
        "n_items": (ITEMS, Counter(item.arm for _, item in items)),
        "n_calls": (CALLS, Counter(c.arm for _, c in calls if c.arm is not None)),
        "n_real_calls": (CALLS, Counter(c.arm for _, c in calls if c.arm is not None and c.real)),
    }
    arms = Counter(arm.arm for arm in summary.arms)
    for name, count in arms.items():
        if count > 1:
            errors.append(f"{SUMMARY}: arm {name!r} is listed {count} times")
    for arm in summary.arms:
        for field, (source, counter) in counted.items():
            claimed = getattr(arm, field)
            if claimed != counter[arm.arm]:
                errors.append(
                    f"{SUMMARY}: arm {arm.arm!r} has {field} {claimed}, "
                    f"but {source} has {counter[arm.arm]}"
                )
    with_records = counted["n_items"][1].keys() | counted["n_calls"][1].keys()
    for name in sorted(with_records - arms.keys()):
        errors.append(f"{SUMMARY}: arm {name!r} has records but no summary")


def _check_leaks(
    run_dir: Path, secrets: Sequence[str], public_hosts: Collection[str], errors: list[str]
) -> None:
    """No file holds a secret value, a key-like string or an unredacted private URL host."""
    for path in sorted(p for p in run_dir.rglob("*") if p.is_file()):
        rel = path.relative_to(run_dir).as_posix()
        text = path.read_text(encoding="utf-8", errors="replace")
        for number, kind in text_findings(text, secrets):
            what = "a secret value" if kind == SECRET else f"a key-like string ({kind})"
            errors.append(f"{rel}:{number}: contains {what}")
        for number, line in enumerate(text.splitlines(), start=1):
            if count := private_hosts(line, public_hosts):
                errors.append(f"{rel}:{number}: {count} unredacted URL host(s)")


def validate_run(
    run_dir: Path,
    *,
    secrets: Sequence[str] = (),
    public_hosts: Collection[str] | None = None,
) -> ValidationReport:
    """Checks one run directory; see the module docstring of runlog.core.validate."""
    hosts = frozenset(
        h.lower() for h in (get_settings().public_hosts if public_hosts is None else public_hosts)
    )
    errors: list[str] = []
    warnings: list[str] = []
    if not (run_dir / MANIFEST).is_file():
        errors.append(f"{MANIFEST}: missing")
        manifest = None
    else:
        manifest = _read_model(run_dir / MANIFEST, Manifest, errors)
    if manifest is not None and manifest.status is Status.RUNNING:
        errors.append(f"{MANIFEST}: status is running: the run did not finish")
    calls = _read_lines(run_dir / CALLS, CallRecord, errors, required=True)
    items = _read_lines(run_dir / ITEMS, ItemRecord, errors, required=True)
    _read_lines(run_dir / RUN_LOG, LogLine, errors, required=False)
    _check_unique(calls, items, errors)
    if manifest is not None:
        _check_ledger(manifest, calls, errors)
        _check_payloads(run_dir, manifest, calls, errors)
        _check_summary(run_dir, manifest, calls, items, errors, warnings)
    _check_leaks(run_dir, secrets, hosts, errors)
    redactor = Redactor(secrets, public_hosts=hosts)
    return ValidationReport(
        ok=not errors,
        errors=[redactor.text(e) for e in errors],
        warnings=[redactor.text(w) for w in warnings],
    )


def validate_tree(
    root: Path,
    *,
    secrets: Sequence[str] = (),
    public_hosts: Collection[str] | None = None,
) -> dict[Path, ValidationReport]:
    """A report for every directory under `root` (itself included) holding a manifest.json."""
    return {
        manifest.parent: validate_run(manifest.parent, secrets=secrets, public_hosts=public_hosts)
        for manifest in sorted(root.rglob(MANIFEST))
    }


def json_schema_files() -> dict[str, str]:
    """File name -> JSON Schema text for every record kind, as committed in schemas/."""
    files = {}
    for name, model in JSON_SCHEMAS.items():
        schema = {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "schema_version": SCHEMA_VERSION,
            **model.model_json_schema(),
        }
        files[f"{name}.schema.json"] = json.dumps(schema, indent=2) + "\n"
    return files
