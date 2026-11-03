import asyncio
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
from contextlib import AbstractContextManager
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from types import FrameType
from typing import Any, Final, cast

import pytest
from pydantic import BaseModel, SecretStr, ValidationError

from runlog import (
    SCHEMA_VERSION,
    Api,
    Budget,
    CallRecord,
    Environment,
    GitInfo,
    ItemRecord,
    JudgeVerdict,
    Price,
    PriceTable,
    Run,
    RunAborted,
    Status,
    Tokens,
    ToolCall,
    start_run,
)
from runlog.core import writer
from runlog.schemas import UNPRICED, LogLine, Manifest, Summary

V: Final = SCHEMA_VERSION
ENV = Environment(os="test-os", python="3.12")
GIT = GitInfo(commit="0123456789abcdef0123456789abcdef01234567", dirty=False)
SECRET = "s3cr3t-canary-value-0042"
PRIVATE_URL = "https://my-resource.openai.azure.com/openai/v1"
PRIVATE_HOST = "my-resource.openai.azure.com"
PRICES = PriceTable(
    source="test",
    date="2026-11-03",
    prices={"priced": Price(input_per_mtok=2.0, output_per_mtok=8.0, cached_input_per_mtok=1.0)},
)
FIXTURES = Path(__file__).parent / "fixtures"


class FakeTime:
    """A wall clock and a perf timer that move only when a test says so."""

    def __init__(self) -> None:
        self.start = datetime(2026, 11, 3, 12, 0, 0, tzinfo=UTC)
        self.elapsed_s = 0.0

    def clock(self) -> datetime:
        return self.start + timedelta(seconds=self.elapsed_s)

    def timer(self) -> float:
        return self.elapsed_s

    def advance(self, ms: float) -> None:
        self.elapsed_s += ms / 1000


@pytest.fixture
def fake_time() -> FakeTime:
    return FakeTime()


def open_run(tmp_path: Path, fake_time: FakeTime, **overrides: Any) -> AbstractContextManager[Run]:
    kwargs: dict[str, Any] = {
        "root": tmp_path,
        "project": "proj",
        "experiment": "exp",
        "config": {"top_k": 3},
        "command": ["python", "eval.py"],
        "environment": ENV,
        "git": GIT,
        "run_id": "r1",
        "prices": PRICES,
        "bootstrap_resamples": 200,
        "bootstrap_seed": 0,
        "clock": fake_time.clock,
        "timer": fake_time.timer,
    }
    return start_run(**(kwargs | overrides))


def item(item_id: str, arm: str = "a", **metrics: float | bool | None) -> ItemRecord:
    return ItemRecord(schema_version=V, item_id=item_id, arm=arm, metrics=metrics)


def lines[M: BaseModel](path: Path, model: type[M]) -> list[M]:
    return [model.model_validate_json(line) for line in path.read_text().splitlines()]


def read_run(run_dir: Path) -> tuple[Manifest, list[CallRecord], list[ItemRecord], list[LogLine]]:
    """Every file of a run, each record validated against its schema."""
    return (
        Manifest.model_validate_json((run_dir / "manifest.json").read_bytes()),
        lines(run_dir / "calls.jsonl", CallRecord),
        lines(run_dir / "items.jsonl", ItemRecord),
        lines(run_dir / "run.log", LogLine),
    )


def read_summary(run_dir: Path) -> Summary:
    return Summary.model_validate_json((run_dir / "summary.json").read_bytes())


def all_bytes(run_dir: Path) -> bytes:
    return b"".join(p.read_bytes() for p in sorted(run_dir.rglob("*")) if p.is_file())


@pytest.mark.integration
def test_the_manifest_says_running_from_the_start(tmp_path: Path, fake_time: FakeTime) -> None:
    with open_run(tmp_path, fake_time) as run:
        assert run.dir == tmp_path / "exp" / "r1"
        on_disk = Manifest.model_validate_json((run.dir / "manifest.json").read_bytes())
        assert on_disk.status is Status.RUNNING and on_disk.ended_at is None
        assert on_disk == run.manifest
        assert (on_disk.run_id, on_disk.project, on_disk.experiment) == ("r1", "proj", "exp")
        assert on_disk.command == ["python", "eval.py"]
        assert on_disk.started_at == fake_time.start
        assert (on_disk.environment, on_disk.git, on_disk.prices) == (ENV, GIT, PRICES)
        assert {p.name for p in run.dir.iterdir()} == {
            "manifest.json",
            "calls.jsonl",
            "items.jsonl",
            "run.log",
        }


@pytest.mark.integration
def test_a_finished_run_leaves_valid_records_and_a_summary(
    tmp_path: Path, fake_time: FakeTime
) -> None:
    with open_run(tmp_path, fake_time, deltas=[("b", "a")], ledger_after=lambda: 7) as run:
        for n, arm in enumerate(["a", "b"]):
            with run.call(
                role="answerer",
                provider="fake",
                deployment="priced",
                api="chat",
                item_id="q1",
                arm=arm,
            ) as call:
                fake_time.advance(100)
                call.set_usage(Tokens(input=1000, output=100))
            run.add_item(item("q1", arm, correct=bool(n), f1=0.5 * n))
            run.log("info", "item_done", item_id="q1", call_id=call.call_id, arm=arm)
        fake_time.advance(1000)
    manifest, calls, items, log = read_run(run.dir)
    assert manifest.status is Status.SUCCEEDED and manifest.error is None
    assert manifest.ended_at == fake_time.start + timedelta(seconds=1.2)
    assert manifest.budget.ledger_after == 7
    assert [c.call_id for c in calls] == ["c000001", "c000002"]
    assert [(i.item_id, i.arm) for i in items] == [("q1", "a"), ("q1", "b")]
    assert [line.event for line in log] == ["run_started", "item_done", "item_done", "run_ended"]
    assert log[-1].fields == {"status": "succeeded", "error_type": None}
    summary = read_summary(run.dir)
    assert [a.arm for a in summary.arms] == ["a", "b"]
    assert (summary.bootstrap.resamples, summary.bootstrap.seed) == (200, 0)
    assert [(d.metric, d.delta, d.paired) for d in summary.deltas] == [
        ("correct", 1.0, True),
        ("f1", 0.5, True),
    ]
    assert run.manifest == manifest


@pytest.mark.integration
def test_a_call_records_timing_usage_and_response_details(
    tmp_path: Path, fake_time: FakeTime
) -> None:
    with open_run(tmp_path, fake_time) as run:
        fake_time.advance(500)
        with run.call(
            role="judge",
            provider="azure",
            deployment="priced",
            api=Api.RESPONSES,
            item_id="q7",
            arm="a",
            real=True,
            request_id="req-0",
            ledger_seq=3,
        ) as call:
            fake_time.advance(30)
            call.first_token()
            fake_time.advance(70)
            call.first_token()  # only the first mark counts
            call.set_usage(Tokens(input=1000, cached_input=400, output=50, reasoning=20))
            call.set_http_status(200)
            call.set_request_id("req-1")
            call.set_retries(2)
    (record,) = read_run(run.dir)[1]
    assert record.model_dump(exclude={"cost_usd"}) == {
        "schema_version": "1.0",
        "call_id": "c000001",
        "item_id": "q7",
        "arm": "a",
        "role": "judge",
        "provider": "azure",
        "deployment": "priced",
        "api": Api.RESPONSES,
        "real": True,
        "request_id": "req-1",
        "started_at": fake_time.start + timedelta(milliseconds=500),
        "latency_ms": 100.0,
        "ttft_ms": 30.0,
        "http_status": 200,
        "error_type": None,
        "error_message": None,
        "retries": 2,
        "tokens": {"input": 1000, "cached_input": 400, "output": 50, "reasoning": 20},
        "cost_null_reason": None,
        "ledger_seq": 3,
        "payload_path": None,
    }
    assert record.cost_usd == pytest.approx((600 * 2.0 + 400 * 1.0 + 50 * 8.0) / 1e6)


@pytest.mark.integration
def test_a_deployment_without_a_price_is_unpriced(tmp_path: Path, fake_time: FakeTime) -> None:
    with (
        open_run(tmp_path, fake_time) as run,
        run.call(role="r", provider="p", deployment="no-price", api="chat") as call,
    ):
        call.set_usage(Tokens(input=10))
    with (
        open_run(tmp_path, fake_time, run_id="r2", prices=None) as run2,
        run2.call(role="r", provider="p", deployment="priced", api="chat"),
    ):
        pass
    for run_dir in (run.dir, run2.dir):
        (record,) = read_run(run_dir)[1]
        assert (record.cost_usd, record.cost_null_reason) == (None, UNPRICED)
        assert read_summary(run_dir).arms == []  # calls without an arm belong to no arm


@pytest.mark.integration
def test_an_exception_fails_the_run_and_keeps_every_earlier_record(
    tmp_path: Path, fake_time: FakeTime
) -> None:
    with (
        pytest.raises(ValueError, match="bad answer") as raised,
        open_run(tmp_path, fake_time, secrets=[SECRET]) as run,
    ):
        with run.call(role="r", provider="p", deployment="priced", api="chat", arm="a"):
            pass
        run.add_item(item("q1", correct=True))
        run.log("info", "item_done", item_id="q1")
        raise ValueError(f"bad answer from {PRIVATE_URL} with {SECRET}")
    assert SECRET in str(raised.value)  # the caller still sees the original exception
    manifest, calls, items, log = read_run(run.dir)
    assert manifest.status is Status.FAILED
    assert manifest.ended_at is not None
    assert manifest.error is not None and manifest.error.type == "ValueError"
    assert manifest.error.message == "bad answer from https://[host]/openai/v1 with [redacted]"
    assert (len(calls), len(items)) == (1, 1)
    assert [line.event for line in log] == ["run_started", "item_done", "run_ended"]
    assert log[-1].level == "error" and log[-1].fields["error_type"] == "ValueError"
    assert read_summary(run.dir).arms[0].n_items == 1  # a summary for every status


@pytest.mark.integration
def test_an_exception_inside_a_call_is_recorded_and_reraised(
    tmp_path: Path, fake_time: FakeTime
) -> None:
    with (
        open_run(tmp_path, fake_time, secrets=[SECRET]) as run,
        pytest.raises(TimeoutError),
        run.call(role="r", provider="p", deployment="priced", api="chat", arm="a") as call,
    ):
        call.set_http_status(504)
        fake_time.advance(250)
        raise TimeoutError(f"no answer from {PRIVATE_URL} (key {SECRET})")
    manifest, (record,), _, _ = read_run(run.dir)
    assert manifest.status is Status.SUCCEEDED  # the run caught it
    assert (record.error_type, record.http_status, record.latency_ms) == ("TimeoutError", 504, 250)
    assert record.error_message == "no answer from https://[host]/openai/v1 (key [redacted])"
    assert read_summary(run.dir).arms[0].n_errors == 1


@pytest.mark.integration
def test_ctrl_c_aborts_the_run(tmp_path: Path, fake_time: FakeTime) -> None:
    with pytest.raises(KeyboardInterrupt), open_run(tmp_path, fake_time) as run:
        run.add_item(item("q1", x=1.0))
        raise KeyboardInterrupt
    manifest, _, items, _ = read_run(run.dir)
    assert manifest.status is Status.ABORTED
    assert manifest.error is not None and manifest.error.type == "KeyboardInterrupt"
    assert len(items) == 1 and (run.dir / "summary.json").is_file()


@pytest.mark.integration
def test_a_real_sigterm_aborts_the_run_and_restores_the_old_handler(
    tmp_path: Path, fake_time: FakeTime
) -> None:
    received: list[int] = []

    def fallback(signum: int, frame: FrameType | None) -> None:
        received.append(signum)  # only reached if the run did not take over SIGTERM

    previous = signal.signal(signal.SIGTERM, fallback)
    try:
        with (
            pytest.raises(RunAborted),
            open_run(tmp_path, fake_time) as run,
            run.call(role="r", provider="p", deployment="priced", api="chat", arm="a"),
        ):
            os.kill(os.getpid(), signal.SIGTERM)
        assert signal.getsignal(signal.SIGTERM) is fallback
    finally:
        signal.signal(signal.SIGTERM, previous)
    assert received == []
    manifest, (record,), _, _ = read_run(run.dir)
    assert manifest.status is Status.ABORTED
    assert manifest.error is not None and manifest.error.type == "RunAborted"
    assert record.error_type == "RunAborted"  # the call in flight is recorded too


@pytest.mark.integration
def test_a_run_outside_the_main_thread_leaves_signals_alone(
    tmp_path: Path, fake_time: FakeTime
) -> None:
    before = signal.getsignal(signal.SIGTERM)
    seen: list[Any] = []

    def work() -> None:
        with open_run(tmp_path, fake_time) as run:
            seen.append(signal.getsignal(signal.SIGTERM))
            run.add_item(item("q1"))

    thread = threading.Thread(target=work)
    thread.start()
    thread.join()
    assert seen == [before]
    assert read_run(tmp_path / "exp" / "r1")[0].status is Status.SUCCEEDED


@pytest.mark.integration
async def test_async_calls_are_timed_and_recorded(tmp_path: Path, fake_time: FakeTime) -> None:
    async def answer(run: Run, item_id: str, fail: bool) -> None:
        async with run.acall(
            role="answerer",
            provider="fake",
            deployment="priced",
            api="chat",
            item_id=item_id,
            arm="a",
        ) as call:
            await asyncio.sleep(0)  # let the other task run, as a real network wait would
            fake_time.advance(10)
            if fail:
                raise ConnectionError("reset")
            call.set_usage(Tokens(output=1_000_000))

    with open_run(tmp_path, fake_time) as run:
        results = await asyncio.gather(
            answer(run, "q1", False), answer(run, "q2", True), return_exceptions=True
        )
    assert [type(r) for r in results] == [type(None), ConnectionError]
    calls = read_run(run.dir)[1]
    assert sorted((c.call_id, c.item_id, c.error_type) for c in calls) == [
        ("c000001", "q1", None),
        ("c000002", "q2", "ConnectionError"),
    ]
    assert next(c for c in calls if c.item_id == "q1").cost_usd == 8.0


@pytest.mark.integration
def test_payloads_are_stored_redacted_only_when_asked(tmp_path: Path, fake_time: FakeTime) -> None:
    request = {"url": PRIVATE_URL, "headers": {"api-key": SECRET}, "messages": ["hi"]}
    response = {"choices": [{"text": f"see {PRIVATE_URL}"}], "obj": object()}
    for run_id, on in (("off", False), ("on", True)):
        with (
            open_run(tmp_path, fake_time, run_id=run_id, log_payloads=on, secrets=[SECRET]) as run,
            run.call(role="r", provider="p", deployment="priced", api="chat") as call,
        ):
            call.payload(request, response)
        (record,) = read_run(run.dir)[1]
        if not on:
            assert record.payload_path is None
            assert not (run.dir / "payloads").exists()
            continue
        assert record.payload_path == "payloads/c000001.json"
        stored = json.loads((run.dir / record.payload_path).read_text())
        assert stored["call_id"] == "c000001"
        assert stored["request"] == {
            "url": "https://[host]/openai/v1",
            "headers": {"api-key": "[redacted]"},
            "messages": ["hi"],
        }
        assert stored["response"]["choices"] == [{"text": "see https://[host]/openai/v1"}]
        assert read_run(run.dir)[0].log_payloads is True


@pytest.mark.integration
def test_secrets_and_private_hosts_never_reach_any_file(
    tmp_path: Path, fake_time: FakeTime
) -> None:
    class Config(BaseModel):
        endpoint: str = PRIVATE_URL
        api_key: SecretStr = SecretStr(SECRET)
        note: str = f"token {SECRET}"

    leak = f"{SECRET} at {PRIVATE_URL}"
    with (
        pytest.raises(RuntimeError),
        open_run(
            tmp_path,
            fake_time,
            config=Config(),
            command=["eval", "--key", SECRET, PRIVATE_URL],
            secrets=[SECRET],
            log_payloads=True,
        ) as run,
    ):
        with run.call(role="r", provider="p", deployment="priced", api="chat") as call:
            call.payload({"leak": leak, leak: 1}, leak)
        with pytest.raises(OSError), run.call(role="r", provider="p", deployment="d", api="chat"):
            raise OSError(leak)
        run.add_call(
            CallRecord(
                schema_version=V,
                call_id="bench-1",
                role="r",
                provider="p",
                deployment="d",
                api=Api.OTHER,
                real=False,
                started_at=fake_time.start,
                latency_ms=1.0,
                cost_null_reason=UNPRICED,
                error_type="E",
                error_message=leak,
            )
        )
        run.add_item(
            ItemRecord(
                schema_version=V,
                item_id="q1",
                arm="a",
                input=leak,
                reference=leak,
                output=leak,
                citations=[PRIVATE_URL, "https://arxiv.org/abs/1"],
                error=leak,
                tool_calls=[ToolCall(name="search", arguments=json.dumps({"q": leak}))],
                judge=JudgeVerdict(verdict="wrong", rationale=leak),
            )
        )
        run.log("warning", "leaky", detail=leak)
        run.note_null("dataset", leak)
        raise RuntimeError(leak)
    stored = all_bytes(run.dir)
    assert SECRET.encode() not in stored
    assert PRIVATE_HOST.encode() not in stored
    assert b"https://arxiv.org/abs/1" in stored  # public hosts stay readable
    manifest = read_run(run.dir)[0]
    assert manifest.config["endpoint"] == "https://[host]/openai/v1"
    assert manifest.config["api_key"] == "**********"
    assert manifest.config_sha256 == writer.config_sha256(manifest.config)  # of what is stored
    assert manifest.command == ["eval", "--key", "[redacted]", "https://[host]/openai/v1"]


@pytest.mark.integration
def test_the_config_snapshot_and_its_sha256(tmp_path: Path, fake_time: FakeTime) -> None:
    class Inner(BaseModel):
        lr: float = 1e-4
        path: Path = Path("/data/set")

    class Config(BaseModel):
        name: str = "ünï"
        inner: Inner = Inner()
        arms: tuple[str, ...] = ("a", "b")

    with open_run(tmp_path, fake_time, config=Config()) as run:
        pass
    with open_run(tmp_path, fake_time, run_id="r2", config={"b": 1, "a": [1.5, None]}) as run2:
        pass
    manifest, manifest2 = read_run(run.dir)[0], read_run(run2.dir)[0]
    assert manifest.config == {
        "name": "ünï",
        "inner": {"lr": 1e-4, "path": "/data/set"},
        "arms": ["a", "b"],
    }
    canonical = '{"arms":["a","b"],"inner":{"lr":0.0001,"path":"/data/set"},"name":"ünï"}'
    assert manifest.config_sha256 == hashlib.sha256(canonical.encode()).hexdigest()
    assert manifest2.config == {"b": 1, "a": [1.5, None]}
    assert manifest2.config_sha256 == hashlib.sha256(b'{"a":[1.5,null],"b":1}').hexdigest()


@pytest.mark.integration
def test_defaults_name_the_run_and_collect_command_environment_and_git(
    tmp_path: Path, fake_time: FakeTime, monkeypatch: pytest.MonkeyPatch
) -> None:
    probed: list[str] = []

    def fake_environment() -> Environment:
        probed.append("environment")
        return ENV

    def fake_git(path: Path) -> GitInfo:
        probed.append(f"git {path}")
        return GIT

    monkeypatch.setattr(writer, "collect_environment", fake_environment)
    monkeypatch.setattr(writer, "git_info", fake_git)
    monkeypatch.setattr(sys, "argv", ["eval.py", "--fast"])
    with start_run(root=tmp_path, project="p", experiment="exp", config={}) as run:
        pass
    assert re.fullmatch(r"\d{8}T\d{6}Z-exp-[0-9a-f]{4}", run.run_id)
    assert run.dir == tmp_path / "exp" / run.run_id
    assert sorted(probed) == ["environment", f"git {Path.cwd()}"]
    manifest = read_run(run.dir)[0]
    assert (manifest.command, manifest.environment, manifest.git) == (
        ["eval.py", "--fast"],
        ENV,
        GIT,
    )
    assert manifest.status is Status.SUCCEEDED


@pytest.mark.integration
def test_the_default_run_id_uses_the_utc_start_time(tmp_path: Path) -> None:
    india = timezone(timedelta(hours=5, minutes=30))
    with start_run(
        root=tmp_path,
        project="p",
        experiment="e",
        config={},
        command=[],
        environment=ENV,
        git=GIT,
        clock=lambda: datetime(2026, 11, 3, 23, 0, 5, tzinfo=india),
    ) as run:
        pass
    assert re.fullmatch(r"20261103T173005Z-e-[0-9a-f]{4}", run.run_id)


@pytest.mark.integration
def test_ledger_after_is_recorded_and_a_broken_ledger_is_noted(
    tmp_path: Path, fake_time: FakeTime
) -> None:
    budget = Budget(hard_limit=5, ledger_path="ledger.json", ledger_before=2)
    with open_run(tmp_path, fake_time, budget=budget, ledger_after=lambda: 4) as run:
        pass
    assert read_run(run.dir)[0].budget == budget.model_copy(update={"ledger_after": 4})

    def broken() -> int:
        raise OSError("ledger is locked")

    with open_run(tmp_path, fake_time, run_id="r2", budget=budget, ledger_after=broken) as run2:
        pass
    manifest = read_run(run2.dir)[0]
    assert manifest.status is Status.SUCCEEDED and manifest.budget == budget
    assert [n.field for n in manifest.nulls] == ["budget.ledger_after"]
    assert "ledger is locked" in manifest.nulls[0].reason

    with open_run(tmp_path, fake_time, run_id="r3", budget=budget, ledger_after=lambda: 1) as r3:
        pass
    assert "ledger_after cannot be smaller" in read_run(r3.dir)[0].nulls[0].reason


@pytest.mark.integration
def test_records_are_on_disk_before_the_run_closes(tmp_path: Path, fake_time: FakeTime) -> None:
    with open_run(tmp_path, fake_time) as run:
        run.add_item(item("q1", x=1.0))
        with run.call(role="r", provider="p", deployment="priced", api="chat"):
            pass
        run.log("debug", "probe")
        # Read through a separate handle, as a crash would leave it.
        assert len(lines(run.dir / "items.jsonl", ItemRecord)) == 1
        assert len(lines(run.dir / "calls.jsonl", CallRecord)) == 1
        assert lines(run.dir / "run.log", LogLine)[-1].event == "probe"


@pytest.mark.integration
def test_every_file_is_fsynced_when_the_run_closes(
    tmp_path: Path, fake_time: FakeTime, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced: list[tuple[int, int]] = []  # (inode, size) at each fsync
    real_fsync = os.fsync

    def observe(fd: int) -> None:
        stat = os.fstat(fd)
        synced.append((stat.st_ino, stat.st_size))
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", observe)
    with open_run(tmp_path, fake_time) as run:
        run.add_item(item("q1", x=1.0))
        with run.call(role="r", provider="p", deployment="priced", api="chat"):
            pass
        assert all(
            (run.dir / name).stat().st_ino not in {ino for ino, _ in synced}
            for name in ("calls.jsonl", "items.jsonl", "run.log")
        )
    for name in ("calls.jsonl", "items.jsonl", "run.log", "manifest.json", "summary.json"):
        stat = (run.dir / name).stat()
        assert (stat.st_ino, stat.st_size) in synced, name  # synced whole, after its last write


@pytest.mark.integration
def test_note_null_lands_in_the_manifest(tmp_path: Path, fake_time: FakeTime) -> None:
    with open_run(tmp_path, fake_time) as run:
        run.note_null("environment.gpus", "nvidia-smi hung")
        assert run.manifest.nulls[0].field == "environment.gpus"
    assert [(n.field, n.reason) for n in read_run(run.dir)[0].nulls] == [
        ("environment.gpus", "nvidia-smi hung")
    ]


@pytest.mark.integration
def test_add_call_records_calls_timed_elsewhere(tmp_path: Path, fake_time: FakeTime) -> None:
    record = CallRecord(
        schema_version=V,
        call_id="bench-000001",
        arm="engine",
        role="engine",
        provider="vllm",
        deployment="llama",
        api=Api.COMPLETIONS,
        real=True,
        started_at=fake_time.start,
        latency_ms=12.5,
        cost_null_reason=UNPRICED,
    )
    with open_run(tmp_path, fake_time) as run:
        run.add_call(record)
        with pytest.raises(ValueError, match="already recorded"):
            run.add_call(record)
    assert read_run(run.dir)[1] == [record]
    assert read_summary(run.dir).arms[0].n_real_calls == 1


@pytest.mark.integration
def test_invalid_records_are_refused_before_anything_is_written(
    tmp_path: Path, fake_time: FakeTime
) -> None:
    with open_run(tmp_path, fake_time) as run:
        run.add_item(item("q1"))
        with pytest.raises(ValueError, match="already recorded"):
            run.add_item(item("q1"))
        run.add_item(item("q1", arm="b"))  # the same item in another arm is fine
        with pytest.raises(ValidationError):
            run.log(cast(Any, "loud"), "bad_level")
        with pytest.raises(ValidationError):
            run.log("info", "bad_field", nested=cast(Any, {"a": 1}))
        with (
            pytest.raises(ValueError, match="'nope' is not a valid Api"),
            run.call(role="r", provider="p", deployment="d", api="nope"),
        ):
            pass
        with run.call(role="r", provider="p", deployment="d", api="chat") as call:
            pass
    assert len(read_run(run.dir)[2]) == 2
    assert call.call_id == "c000001"  # a refused call uses no id


@pytest.mark.unit
@pytest.mark.parametrize(("experiment", "run_id"), [("../up", "r"), ("e", "a/b"), ("", "r")])
def test_names_that_are_not_one_directory_are_refused(
    tmp_path: Path, fake_time: FakeTime, experiment: str, run_id: str
) -> None:
    with (
        pytest.raises(ValueError, match="cannot name a directory"),
        open_run(tmp_path, fake_time, experiment=experiment, run_id=run_id),
    ):
        pass
    assert list(tmp_path.iterdir()) == []


@pytest.mark.integration
def test_a_run_directory_is_never_reused(tmp_path: Path, fake_time: FakeTime) -> None:
    with open_run(tmp_path, fake_time) as run:
        run.add_item(item("q1"))
    before = all_bytes(run.dir)
    with pytest.raises(FileExistsError), open_run(tmp_path, fake_time):
        pass
    assert all_bytes(run.dir) == before


def _tree(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.mark.integration
def test_the_fixture_script_reproduces_the_committed_runs(tmp_path: Path) -> None:
    subprocess.run(
        [sys.executable, str(FIXTURES / "make_runs.py"), str(tmp_path)],
        check=True,
        capture_output=True,
    )
    committed = _tree(FIXTURES / "runs")
    assert sorted(committed) == sorted(_tree(tmp_path))
    assert committed == _tree(tmp_path)
    succeeded, failed = sorted((FIXTURES / "runs" / "demo").iterdir())
    assert read_run(succeeded)[0].status is Status.SUCCEEDED
    assert len(read_summary(succeeded).deltas) == 2
    assert read_run(failed)[0].status is Status.FAILED
    assert not any((d / "payloads").exists() for d in (succeeded, failed))
