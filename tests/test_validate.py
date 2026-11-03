"""`validate_run` checks every guarantee of ENGINEERING.md section 11 on run directories built
here from schema objects, so these tests do not depend on the writer.
"""

import json
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from runlog.core.validate import ValidationReport, validate_run, validate_tree
from runlog.schemas import (
    ArmSummary,
    Bootstrap,
    Budget,
    CallRecord,
    Environment,
    ErrorInfo,
    GitInfo,
    ItemRecord,
    LogLine,
    Manifest,
    Status,
    Summary,
    Tokens,
)

T0 = datetime(2026, 11, 3, 12, 0, tzinfo=UTC)
PUBLIC = frozenset({"github.com", "arxiv.org"})
SECRET = "canary-" + "Vv7" * 6  # a fake secret; the real ones are only read by test_canary.py


def manifest(**update: Any) -> Manifest:
    fields: dict[str, Any] = {
        "schema_version": "1.0",
        "run_id": "run-1",
        "project": "demo",
        "experiment": "exp",
        "command": ["python", "-m", "demo", "--seed", "0"],
        "started_at": T0,
        "ended_at": T0 + timedelta(minutes=2),
        "status": Status.SUCCEEDED,
        "git": GitInfo(commit="1c" * 20, dirty=False),
        "config": {"prices": "https://github.com/org/prices", "n": 4},
        "config_sha256": "ab" * 32,
        "seed": 0,
        "budget": Budget(hard_limit=10, ledger_before=5, ledger_after=7),
        "environment": Environment(os="macOS 27", python="3.12.8"),
    }
    fields.update(update)
    return Manifest(**fields)


def call(call_id: str, **update: Any) -> CallRecord:
    fields: dict[str, Any] = {
        "schema_version": "1.0",
        "call_id": call_id,
        "item_id": "q1",
        "arm": "base",
        "role": "answerer",
        "provider": "azure",
        "deployment": "gpt-4o",
        "api": "chat",
        "real": False,
        "request_id": "123e4567-e89b-42d3-a456-426614174000",
        "started_at": T0,
        "latency_ms": 120.0,
        "tokens": Tokens(input=10, output=5),
        "cost_usd": 0.001,
    }
    fields.update(update)
    return CallRecord(**fields)


def item(item_id: str, arm: str = "base", **update: Any) -> ItemRecord:
    fields: dict[str, Any] = {
        "schema_version": "1.0",
        "item_id": item_id,
        "arm": arm,
        "input": "What is 2 + 2?",
        "reference": "4",
        "output": "4",
        "citations": ["https://arxiv.org/abs/1706.03762"],
        "metrics": {"correct": True},
        "n_calls": 1,
    }
    fields.update(update)
    return ItemRecord(**fields)


def log_line(event: str) -> LogLine:
    return LogLine(schema_version="1.0", ts=T0, level="info", event=event, run_id="run-1")


def summary_for(m: Manifest, calls: Sequence[CallRecord], items: Sequence[ItemRecord]) -> Summary:
    """A summary whose counts match the records (metrics left empty: not checked here)."""
    n_items = Counter(i.arm for i in items)
    n_calls = Counter(c.arm for c in calls if c.arm is not None)
    n_real = Counter(c.arm for c in calls if c.arm is not None and c.real)
    return Summary(
        schema_version="1.0",
        run_id=m.run_id,
        experiment=m.experiment,
        bootstrap=Bootstrap(resamples=100, seed=0),
        arms=[
            ArmSummary(
                arm=arm,
                n_items=n_items[arm],
                metrics={},
                n_calls=n_calls[arm],
                n_real_calls=n_real[arm],
                tokens=Tokens(),
                latency_ms=None,
                cost_usd=0.0,
                cost_per_item_usd=None,
                n_unpriced_calls=0,
                n_errors=0,
            )
            for arm in sorted(n_items.keys() | n_calls.keys())
        ],
    )


def default_calls() -> list[CallRecord]:
    return [
        call("c1", real=True, ledger_seq=6),
        call("c2", item_id="q2", real=True, ledger_seq=7),
        call("c3", arm="tuned"),
    ]


def default_items() -> list[ItemRecord]:
    return [item("q1"), item("q2", metrics={"correct": False}), item("q1", arm="tuned")]


def jsonl(records: Sequence[BaseModel]) -> str:
    return "".join(r.model_dump_json() + "\n" for r in records)


def write_run(
    run_dir: Path,
    m: Manifest | None = None,
    calls: Sequence[CallRecord] | None = None,
    items: Sequence[ItemRecord] | None = None,
    *,
    summary: Summary | bool | None = True,
    log: Sequence[LogLine] = (),
) -> Path:
    """A run directory; `summary=True` writes one that matches the records, False writes none."""
    m = manifest() if m is None else m
    calls = default_calls() if calls is None else calls
    items = default_items() if items is None else items
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "manifest.json").write_text(m.model_dump_json(indent=2), encoding="utf-8")
    (run_dir / "calls.jsonl").write_text(jsonl(calls), encoding="utf-8")
    (run_dir / "items.jsonl").write_text(jsonl(items), encoding="utf-8")
    (run_dir / "run.log").write_text(
        jsonl(log or [log_line("run_started"), log_line("run_ended")]), encoding="utf-8"
    )
    if summary is True:
        summary = summary_for(m, calls, items)
    if isinstance(summary, Summary):
        (run_dir / "summary.json").write_text(summary.model_dump_json(indent=2), encoding="utf-8")
    return run_dir


def check(run_dir: Path, secrets: Sequence[str] = ()) -> ValidationReport:
    return validate_run(run_dir, secrets=secrets, public_hosts=PUBLIC)


def errors_matching(report: ValidationReport, text: str) -> list[str]:
    return [e for e in report.errors if text in e]


@pytest.mark.integration
class TestValidRuns:
    def test_a_complete_run_is_ok(self, tmp_path: Path) -> None:
        report = check(write_run(tmp_path / "run"))
        assert report == ValidationReport(ok=True, errors=[], warnings=[])

    def test_a_crashed_run_with_its_records_so_far_is_ok(self, tmp_path: Path) -> None:
        m = manifest(status=Status.FAILED, error=ErrorInfo(type="RuntimeError", message="boom"))
        report = check(write_run(tmp_path / "run", m, summary=False))
        assert report.ok
        assert report.warnings == ["summary.json: missing (the run is failed)"]

    def test_an_exported_copy_without_run_log_is_ok(self, tmp_path: Path) -> None:
        run = write_run(tmp_path / "run")
        (run / "run.log").unlink()
        assert check(run).ok

    def test_a_run_without_ledger_or_calls_is_ok(self, tmp_path: Path) -> None:
        run = write_run(tmp_path / "run", manifest(budget=Budget()), calls=[])
        assert check(run).ok


@pytest.mark.integration
class TestManifest:
    def test_missing_manifest(self, tmp_path: Path) -> None:
        run = write_run(tmp_path / "run")
        (run / "manifest.json").unlink()
        assert check(run).errors == ["manifest.json: missing"]

    def test_invalid_manifest_names_the_field(self, tmp_path: Path) -> None:
        run = write_run(tmp_path / "run")
        data = json.loads((run / "manifest.json").read_text())
        data["config_sha256"] = "not-a-digest"
        (run / "manifest.json").write_text(json.dumps(data))
        [error] = check(run).errors
        assert error.startswith("manifest.json: config_sha256: String should match pattern")

    def test_a_running_run_did_not_finish(self, tmp_path: Path) -> None:
        run = write_run(tmp_path / "run", manifest(status=Status.RUNNING, ended_at=None))
        assert check(run).errors == ["manifest.json: status is running: the run did not finish"]


@pytest.mark.integration
class TestRecords:
    @pytest.mark.parametrize("name", ["calls.jsonl", "items.jsonl", "run.log"])
    def test_an_invalid_line_is_reported_with_its_file_and_line(
        self, tmp_path: Path, name: str
    ) -> None:
        run = write_run(tmp_path / "run")
        with (run / name).open("a", encoding="utf-8") as f:
            f.write('{"schema_version": "1.0"}\n')
        lines = (run / name).read_text().count("\n")
        report = check(run)
        assert errors_matching(report, f"{name}:{lines}: ")
        assert not report.ok

    def test_broken_json_blank_lines_and_bad_bytes(self, tmp_path: Path) -> None:
        run = write_run(tmp_path / "run", calls=[], summary=True)
        (run / "calls.jsonl").write_bytes(b'{"call_id": \n\n\xff\xfe\n')
        errors = check(run).errors
        assert errors[0].startswith("calls.jsonl:1: (record): Invalid JSON")
        assert errors[1] == "calls.jsonl:2: blank line"
        assert errors[2].startswith("calls.jsonl:3: (record): Invalid JSON")

    @pytest.mark.parametrize("name", ["calls.jsonl", "items.jsonl"])
    def test_calls_and_items_files_are_required(self, tmp_path: Path, name: str) -> None:
        run = write_run(tmp_path / "run", summary=False)
        (run / name).unlink()
        assert f"{name}: missing" in check(run).errors

    def test_call_ids_are_unique(self, tmp_path: Path) -> None:
        calls = [*default_calls(), call("c3", arm="tuned")]
        report = check(write_run(tmp_path / "run", calls=calls))
        assert report.errors == ["calls.jsonl:4: call_id 'c3' repeats line 3"]

    def test_item_and_arm_pairs_are_unique(self, tmp_path: Path) -> None:
        items = [*default_items(), item("q2")]
        report = check(write_run(tmp_path / "run", items=items))
        assert report.errors == ["items.jsonl:4: item 'q2' of arm 'base' repeats line 2"]


@pytest.mark.integration
class TestLedger:
    def test_real_ledgered_calls_must_equal_the_ledger_delta(self, tmp_path: Path) -> None:
        m = manifest(budget=Budget(ledger_before=5, ledger_after=8))
        report = check(write_run(tmp_path / "run", m))
        assert report.errors == [
            "calls.jsonl: 2 real calls carry a ledger_seq, but manifest.json budget moved the "
            "ledger by 3 (5 -> 8)"
        ]

    def test_ledger_moved_without_any_recorded_call(self, tmp_path: Path) -> None:
        report = check(write_run(tmp_path / "run", calls=[call("c1")]))
        assert errors_matching(report, "0 real calls carry a ledger_seq")

    def test_ledger_seq_values_are_unique_and_in_range(self, tmp_path: Path) -> None:
        calls = [call("c1", real=True, ledger_seq=7), call("c2", real=True, ledger_seq=7)]
        report = check(write_run(tmp_path / "run", calls=calls))
        assert report.errors == ["calls.jsonl:2: ledger_seq 7 repeats line 1"]
        calls = [call("c1", real=True, ledger_seq=5), call("c2", real=True, ledger_seq=8)]
        report = check(write_run(tmp_path / "run2", calls=calls))
        assert report.errors == [
            "calls.jsonl:1: ledger_seq 5 is outside (5, 7]",
            "calls.jsonl:2: ledger_seq 8 is outside (5, 7]",
        ]

    def test_a_ledger_seq_needs_a_ledger_in_the_budget(self, tmp_path: Path) -> None:
        m = manifest(budget=Budget(hard_limit=10))
        report = check(write_run(tmp_path / "run", m))
        assert report.errors == [
            "calls.jsonl:1: ledger_seq is set, but manifest.json budget has no ledger_before "
            "and ledger_after"
        ]

    def test_a_fake_call_is_never_on_the_paid_ledger(self, tmp_path: Path) -> None:
        calls = [*default_calls(), call("c4", ledger_seq=3)]
        report = check(write_run(tmp_path / "run", calls=calls))
        assert "calls.jsonl:4: a fake call has a ledger_seq" in report.errors


@pytest.mark.integration
class TestSummary:
    def test_counts_must_match_the_records(self, tmp_path: Path) -> None:
        m = manifest()
        good = summary_for(m, default_calls(), default_items())
        arms = [
            a.model_copy(update={"n_items": 5, "n_calls": 9, "n_real_calls": 0}) for a in good.arms
        ]
        bad = good.model_copy(update={"arms": arms})
        report = check(write_run(tmp_path / "run", m, summary=bad))
        assert report.errors == [
            "summary.json: arm 'base' has n_items 5, but items.jsonl has 2",
            "summary.json: arm 'base' has n_calls 9, but calls.jsonl has 2",
            "summary.json: arm 'base' has n_real_calls 0, but calls.jsonl has 2",
            "summary.json: arm 'tuned' has n_items 5, but items.jsonl has 1",
            "summary.json: arm 'tuned' has n_calls 9, but calls.jsonl has 1",
        ]

    def test_an_arm_with_records_needs_a_summary(self, tmp_path: Path) -> None:
        m = manifest()
        good = summary_for(m, default_calls(), default_items())
        only_base = good.model_copy(update={"arms": good.arms[:1]})
        report = check(write_run(tmp_path / "run", m, summary=only_base))
        assert report.errors == ["summary.json: arm 'tuned' has records but no summary"]

    def test_an_arm_listed_twice(self, tmp_path: Path) -> None:
        m = manifest()
        good = summary_for(m, default_calls(), default_items())
        twice = good.model_copy(update={"arms": [*good.arms, good.arms[0]]})
        report = check(write_run(tmp_path / "run", m, summary=twice))
        assert report.errors == ["summary.json: arm 'base' is listed 2 times"]

    def test_summary_belongs_to_the_run(self, tmp_path: Path) -> None:
        m = manifest()
        other = summary_for(m, default_calls(), default_items()).model_copy(
            update={"run_id": "run-2"}
        )
        report = check(write_run(tmp_path / "run", m, summary=other))
        assert report.errors == ["summary.json: run_id or experiment differs from manifest.json"]

    def test_a_succeeded_run_needs_a_summary(self, tmp_path: Path) -> None:
        report = check(write_run(tmp_path / "run", summary=False))
        assert report.errors == ["summary.json: missing for a succeeded run"]

    def test_an_invalid_summary(self, tmp_path: Path) -> None:
        run = write_run(tmp_path / "run")
        (run / "summary.json").write_text('{"schema_version": "1.0"}')
        [error] = check(run).errors
        assert error.startswith("summary.json: run_id: Field required")


@pytest.mark.integration
class TestPayloads:
    def test_payloads_only_when_log_payloads_is_on(self, tmp_path: Path) -> None:
        run = write_run(tmp_path / "run")
        (run / "payloads").mkdir()
        assert check(run).errors == ["payloads/: exists, but manifest.json has log_payloads off"]

    def test_every_payload_path_exists(self, tmp_path: Path) -> None:
        calls = [
            call("c1", real=True, ledger_seq=6, payload_path="payloads/c1.json"),
            call("c2", item_id="q2", real=True, ledger_seq=7, payload_path="payloads/c2.json"),
            call("c3", arm="tuned", payload_path="../outside.json"),
        ]
        run = write_run(tmp_path / "run", manifest(log_payloads=True), calls=calls)
        (run / "payloads").mkdir()
        (run / "payloads" / "c1.json").write_text('{"request": {}, "response": {}}')
        (tmp_path / "outside.json").write_text("{}")
        assert check(run).errors == [
            "calls.jsonl:2: payload_path 'payloads/c2.json' is not a file in the run",
            "calls.jsonl:3: payload_path '../outside.json' is not a file in the run",
        ]

    def test_a_payload_path_without_log_payloads(self, tmp_path: Path) -> None:
        calls = [call("c1", real=True, ledger_seq=6, payload_path="payloads/c1.json")]
        run = write_run(tmp_path / "run", manifest(budget=Budget()), calls=calls)
        errors = check(run).errors
        assert "calls.jsonl:1: payload_path is set, but log_payloads is off" in errors


@pytest.mark.integration
class TestLeaks:
    def test_a_secret_value_is_reported_by_place_and_never_quoted(self, tmp_path: Path) -> None:
        items = [*default_items()[:2], item("q1", arm="tuned", output=f"key was {SECRET}")]
        run = write_run(tmp_path / "run", items=items)
        report = check(run, secrets=[SECRET])
        assert report.errors == ["items.jsonl:3: contains a secret value"]
        assert check(run).ok  # without the canary it is just text

    def test_a_secret_inside_an_invalid_record_is_not_echoed(self, tmp_path: Path) -> None:
        run = write_run(tmp_path / "run")
        with (run / "run.log").open("a") as f:
            f.write(json.dumps({"event": SECRET, "fields": {SECRET: SECRET}}) + "\n")
        report = check(run, secrets=[SECRET])
        assert len(report.errors) == 2
        assert all(SECRET not in e for e in report.errors)

    def test_key_like_strings_are_reported(self, tmp_path: Path) -> None:
        fake_key = "7e" * 16
        run = write_run(tmp_path / "run", manifest(config={"api_key": fake_key}))
        lines = (run / "manifest.json").read_text().splitlines()
        line = 1 + next(i for i, text in enumerate(lines) if fake_key in text)
        report = check(run)
        assert report.errors == [
            f"manifest.json:{line}: contains a key-like string (api-key-value)",
            f"manifest.json:{line}: contains a key-like string (azure-key-hex)",
        ]
        assert all(fake_key not in e for e in report.errors)

    def test_unredacted_private_hosts_are_reported(self, tmp_path: Path) -> None:
        log = [
            log_line("start"),
            log_line("GET https://myres.openai.azure.com/openai/v1 and https://x.example/"),
            log_line("GET https://[host]/openai/v1 then https://github.com/a"),
        ]
        report = check(write_run(tmp_path / "run", log=log))
        assert report.errors == ["run.log:2: 2 unredacted URL host(s)"]

    def test_payload_files_are_checked_too(self, tmp_path: Path) -> None:
        calls = [
            call("c1", real=True, ledger_seq=6, payload_path="payloads/c1.json"),
            call("c2", item_id="q2", real=True, ledger_seq=7),
            call("c3", arm="tuned"),
        ]
        run = write_run(tmp_path / "run", manifest(log_payloads=True), calls=calls)
        (run / "payloads").mkdir()
        (run / "payloads" / "c1.json").write_text(f'{{\n  "auth": "Bearer {SECRET}"\n}}\n')
        assert check(run, secrets=[SECRET]).errors == [
            "payloads/c1.json:2: contains a secret value",
            "payloads/c1.json:2: contains a key-like string (bearer-token)",
        ]


@pytest.mark.unit
def test_report_ok_always_agrees_with_errors() -> None:
    with pytest.raises(ValueError, match="ok must be true exactly when"):
        ValidationReport(ok=True, errors=["x"])
    with pytest.raises(ValueError, match="ok must be true exactly when"):
        ValidationReport(ok=False)


@pytest.mark.integration
def test_validate_tree_reports_every_run_under_the_root(tmp_path: Path) -> None:
    good = write_run(tmp_path / "exp" / "run-1")
    bad = write_run(tmp_path / "exp" / "run-2", summary=False)
    (tmp_path / "exp" / "notes").mkdir()
    reports = validate_tree(tmp_path, public_hosts=PUBLIC)
    assert list(reports) == [good, bad]
    assert reports[good].ok
    assert reports[bad].errors == ["summary.json: missing for a succeeded run"]
    assert validate_tree(tmp_path / "exp" / "notes") == {}
