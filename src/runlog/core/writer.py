"""The run API. `start_run` opens a run directory and yields a `Run` that records calls, items and
log lines as they happen; leaving the block writes summary.json and the final manifest, whatever
ended the run.

Layout of root/<experiment>/<run_id>/: manifest.json (rewritten atomically), calls.jsonl,
items.jsonl and run.log (line-buffered, so a record written before a crash is on disk; fsynced on
close), summary.json, and payloads/<call_id>.json only when log_payloads is on. Every free-text
value passes through the Redactor before it is stored.
"""

import hashlib
import json
import os
import signal
import sys
import threading
import time
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from contextlib import asynccontextmanager, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from types import FrameType
from typing import IO, Any, Final

from pydantic import BaseModel
from pydantic_core import to_jsonable_python

from runlog.config import get_settings
from runlog.core.environment import collect_environment, git_info
from runlog.core.pricing import cost_usd
from runlog.core.redact import Redactor
from runlog.core.summary import summarize
from runlog.schemas import (
    SCHEMA_VERSION,
    Api,
    Budget,
    CallRecord,
    DatasetInfo,
    Environment,
    ErrorInfo,
    GitInfo,
    ItemRecord,
    LogLine,
    Manifest,
    ModelRef,
    NullReason,
    PriceTable,
    Status,
    Tokens,
)
from runlog.schemas.records import FieldValue, Level

VERSION: Final = SCHEMA_VERSION
MANIFEST, SUMMARY = "manifest.json", "summary.json"
CALLS, ITEMS, RUN_LOG = "calls.jsonl", "items.jsonl", "run.log"
PAYLOADS = "payloads"


class RunAborted(BaseException):
    """Raised in the main thread when SIGTERM arrives while a run is open. A BaseException, like
    KeyboardInterrupt, so `except Exception` in user code does not swallow it."""


def config_sha256(config: Mapping[str, Any]) -> str:
    """sha256 of the canonical JSON (sorted keys, no spaces, UTF-8) of a config snapshot."""
    text = json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Call:
    """One model call being timed. Tell it what the response reports; the run records the rest
    when the `with` block ends."""

    def __init__(self, run: "Run", call_id: str, fields: dict[str, Any]) -> None:
        self.call_id = call_id  # for a judge verdict's call_id, or a log line
        self._run = run
        self._fields = fields
        self._started_at = run._clock()
        self._t0 = run._timer()
        self._tokens = Tokens()
        self._http_status: int | None = None
        self._ttft_ms: float | None = None
        self._retries = 0
        self._payload_path: str | None = None

    def set_usage(self, tokens: Tokens) -> None:
        self._tokens = tokens

    def set_http_status(self, code: int) -> None:
        self._http_status = code

    def first_token(self) -> None:
        """Mark the first streamed token; later marks are ignored."""
        if self._ttft_ms is None:
            self._ttft_ms = self._run._elapsed_ms(self._t0)

    def set_request_id(self, request_id: str) -> None:
        self._fields["request_id"] = request_id

    def set_retries(self, n: int) -> None:
        self._retries = n

    def payload(self, request: Any, response: Any) -> None:
        """Store the redacted request and response bodies, only when log_payloads is on."""
        self._payload_path = self._run._write_payload(self.call_id, request, response)

    def _record(self, error: BaseException | None) -> CallRecord:
        prices = self._run.manifest.prices
        price = prices.prices.get(self._fields["deployment"]) if prices else None
        cost, cost_null_reason = cost_usd(self._tokens, price)
        return CallRecord(
            schema_version=VERSION,
            call_id=self.call_id,
            started_at=self._started_at,
            latency_ms=self._run._elapsed_ms(self._t0),
            ttft_ms=self._ttft_ms,
            http_status=self._http_status,
            error_type=None if error is None else type(error).__name__,
            error_message=None if error is None else str(error) or None,
            retries=self._retries,
            tokens=self._tokens,
            cost_usd=cost,
            cost_null_reason=cost_null_reason,
            payload_path=self._payload_path,
            **self._fields,
        )


class Run:
    """An open run. Made by `start_run`; every method may be called from several threads."""

    def __init__(
        self,
        *,
        run_dir: Path,
        manifest: Manifest,
        redactor: Redactor,
        clock: Callable[[], datetime],
        timer: Callable[[], float],
    ) -> None:
        self._dir = run_dir
        self._manifest = manifest
        self._redactor = redactor
        self._clock = clock
        self._timer = timer
        self._lock = threading.Lock()
        self._calls: list[CallRecord] = []
        self._items: list[ItemRecord] = []
        self._call_ids: set[str] = set()
        self._item_keys: set[tuple[str, str]] = set()
        self._next_call = 0
        self._files: dict[str, IO[str]] = {
            name: (run_dir / name).open("x", buffering=1, encoding="utf-8")
            for name in (CALLS, ITEMS, RUN_LOG)
        }

    @property
    def dir(self) -> Path:
        return self._dir

    @property
    def run_id(self) -> str:
        return self._manifest.run_id

    @property
    def manifest(self) -> Manifest:
        return self._manifest

    @contextmanager
    def call(
        self,
        *,
        role: str,
        provider: str,
        deployment: str,
        api: Api | str,
        item_id: str | None = None,
        arm: str | None = None,
        real: bool = False,
        request_id: str | None = None,
        ledger_seq: int | None = None,
    ) -> Iterator[Call]:
        """Time one model call. An exception that escapes is recorded (type and redacted
        message) and re-raised. Cost comes from the price of `deployment` in the run's table."""
        fields = {
            "role": role,
            "provider": provider,
            "deployment": deployment,
            "api": Api(api),
            "item_id": item_id,
            "arm": arm,
            "real": real,
            "request_id": request_id,
            "ledger_seq": ledger_seq,
        }
        with self._lock:
            self._next_call += 1
            call_id = f"c{self._next_call:06d}"
        handle = Call(self, call_id, fields)
        error: BaseException | None = None
        try:
            yield handle
        except BaseException as exc:  # cancellation and Ctrl-C end a call too
            error = exc
            raise
        finally:
            self.add_call(handle._record(error))

    @asynccontextmanager
    async def acall(
        self,
        *,
        role: str,
        provider: str,
        deployment: str,
        api: Api | str,
        item_id: str | None = None,
        arm: str | None = None,
        real: bool = False,
        request_id: str | None = None,
        ledger_seq: int | None = None,
    ) -> AsyncIterator[Call]:
        """`call` for async code: `async with run.acall(...) as call:`."""
        with self.call(
            role=role,
            provider=provider,
            deployment=deployment,
            api=api,
            item_id=item_id,
            arm=arm,
            real=real,
            request_id=request_id,
            ledger_seq=ledger_seq,
        ) as handle:
            yield handle

    def add_call(self, record: CallRecord) -> None:
        """Record a call timed elsewhere (a benchmark harness, a replay). call_ids are unique."""
        data = record.model_dump(mode="json")
        data["error_message"] = self._redactor.json(data["error_message"])
        clean = CallRecord.model_validate(data)
        with self._lock:
            if clean.call_id in self._call_ids:
                raise ValueError(f"call_id {clean.call_id!r} is already recorded")
            self._write(CALLS, clean)
            self._call_ids.add(clean.call_id)
            self._calls.append(clean)

    def add_item(self, record: ItemRecord) -> None:
        """Record one evaluated item of one arm. Each (item_id, arm) is recorded once."""
        data = record.model_dump(mode="json")
        for key in ("input", "reference", "output", "citations", "tool_calls", "judge", "error"):
            data[key] = self._redactor.json(data[key])
        clean = ItemRecord.model_validate(data)
        with self._lock:
            if (clean.item_id, clean.arm) in self._item_keys:
                raise ValueError(f"item {clean.item_id!r} of arm {clean.arm!r} is already recorded")
            self._write(ITEMS, clean)
            self._item_keys.add((clean.item_id, clean.arm))
            self._items.append(clean)

    def log(
        self,
        level: Level,
        event: str,
        *,
        item_id: str | None = None,
        call_id: str | None = None,
        **fields: FieldValue,
    ) -> None:
        line = LogLine(
            schema_version=VERSION,
            ts=self._clock(),
            level=level,
            event=event,
            run_id=self.run_id,
            item_id=item_id,
            call_id=call_id,
            fields=self._redactor.json(fields),
        )
        with self._lock:
            self._write(RUN_LOG, line)

    def note_null(self, field: str, reason: str) -> None:
        """Say why a manifest or record field is null on purpose; lands in manifest.nulls."""
        null = NullReason(field=field, reason=reason)
        with self._lock:
            self._update_manifest(nulls=[*self._manifest.nulls, null])

    # Internals.

    def _elapsed_ms(self, t0: float) -> float:
        return round((self._timer() - t0) * 1000, 3)  # to the microsecond, without float noise

    def _write(self, name: str, record: BaseModel) -> None:
        self._files[name].write(record.model_dump_json() + "\n")

    def _write_payload(self, call_id: str, request: Any, response: Any) -> str | None:
        if not self._manifest.log_payloads:
            return None
        body = {"call_id": call_id, "request": request, "response": response}
        clean = self._redactor.json(to_jsonable_python(body, fallback=str))
        path = self._dir / PAYLOADS / f"{call_id}.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(clean, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return path.relative_to(self._dir).as_posix()

    def _update_manifest(self, **update: Any) -> None:
        """Replace manifest fields, redacted and validated (the caller holds the lock)."""
        data = {**self._manifest.model_dump(mode="json"), **to_jsonable_python(update)}
        self._manifest = Manifest.model_validate(self._redactor.json(data))

    def _finish(
        self,
        error: BaseException | None,
        *,
        ledger_after: Callable[[], int | None] | None,
        deltas: Sequence[tuple[str, str]],
        resamples: int,
        seed: int,
    ) -> None:
        if error is None:
            status = Status.SUCCEEDED
        elif isinstance(error, Exception):
            status = Status.FAILED
        else:  # KeyboardInterrupt, RunAborted (SIGTERM), SystemExit
            status = Status.ABORTED
        update: dict[str, Any] = {"status": status, "ended_at": self._clock()}
        if error is not None:
            update["error"] = ErrorInfo(type=type(error).__name__, message=str(error))
        try:
            if ledger_after is not None:
                update["budget"] = self._budget_after(ledger_after)
            self.log(
                "info" if error is None else "error",
                "run_ended",
                status=status.value,
                error_type=None if error is None else type(error).__name__,
            )
            self._close_files()
            summary = summarize(
                run_id=self.run_id,
                experiment=self._manifest.experiment,
                items=self._items,
                calls=self._calls,
                deltas=deltas,
                resamples=resamples,
                seed=seed,
            )
            _write_atomic(self._dir / SUMMARY, summary.model_dump_json(indent=2))
        finally:  # the manifest is written last and always: it says how the run ended
            with self._lock:
                self._update_manifest(**update)
                _write_atomic(self._dir / MANIFEST, self._manifest.model_dump_json(indent=2))

    def _budget_after(self, ledger_after: Callable[[], int | None]) -> Budget:
        try:
            return Budget.model_validate(
                {**self._manifest.budget.model_dump(), "ledger_after": ledger_after()}
            )
        except Exception as exc:  # a broken ledger must not hide how the run ended
            reason = f"reading the ledger failed: {type(exc).__name__}: {exc}"
            self.note_null("budget.ledger_after", reason)
            return self._manifest.budget

    def _close_files(self) -> None:
        for handle in self._files.values():
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()


@contextmanager
def start_run(
    *,
    root: Path,
    project: str,
    experiment: str,
    config: BaseModel | Mapping[str, Any],
    command: Sequence[str] | None = None,
    seed: int | None = None,
    dataset: DatasetInfo | None = None,
    models: Mapping[str, ModelRef] | None = None,
    prices: PriceTable | None = None,
    budget: Budget | None = None,
    ledger_after: Callable[[], int | None] | None = None,
    environment: Environment | None = None,
    git: GitInfo | None = None,
    run_id: str | None = None,
    log_payloads: bool = False,
    secrets: Sequence[str] = (),
    deltas: Sequence[tuple[str, str]] = (),
    bootstrap_resamples: int | None = None,
    bootstrap_seed: int | None = None,
    clock: Callable[[], datetime] | None = None,
    timer: Callable[[], float] | None = None,
) -> Iterator[Run]:
    """Open root/<experiment>/<run_id>/ and yield its `Run`.

    manifest.json says "running" from the start. Leaving the block records how the run ended:
    succeeded, failed (any Exception) or aborted (Ctrl-C, or SIGTERM while the run is open in
    the main thread), writes summary.json, and re-raises whatever ended it.
    """
    clock = clock or _utc_now
    timer = timer or time.perf_counter
    settings = get_settings()
    if bootstrap_resamples is None:
        bootstrap_resamples = settings.bootstrap_resamples
    if bootstrap_seed is None:
        bootstrap_seed = settings.bootstrap_seed
    redactor = Redactor(secrets)
    started_at = clock()
    if run_id is None:
        run_id = f"{started_at.astimezone(UTC):%Y%m%dT%H%M%SZ}-{experiment}-{os.urandom(2).hex()}"
    _check_name("experiment", experiment)
    _check_name("run_id", run_id)
    if not isinstance(config, BaseModel):
        config = dict(config)
    snapshot = redactor.json(to_jsonable_python(config))
    manifest = Manifest.model_validate(
        redactor.json(
            to_jsonable_python(
                {
                    "schema_version": SCHEMA_VERSION,
                    "run_id": run_id,
                    "project": project,
                    "experiment": experiment,
                    "command": list(sys.argv if command is None else command),
                    "started_at": started_at,
                    "status": Status.RUNNING,
                    "git": git or git_info(Path.cwd()),
                    "config": snapshot,
                    "config_sha256": config_sha256(snapshot),
                    "seed": seed,
                    "dataset": dataset,
                    "models": dict(models or {}),
                    "prices": prices,
                    "budget": budget or Budget(),
                    "environment": environment or collect_environment(),
                    "log_payloads": log_payloads,
                }
            )
        )
    )
    run_dir = Path(root) / experiment / run_id
    run_dir.mkdir(parents=True)  # never reuse a run directory
    _write_atomic(run_dir / MANIFEST, manifest.model_dump_json(indent=2))
    run = Run(run_dir=run_dir, manifest=manifest, redactor=redactor, clock=clock, timer=timer)
    restore_sigterm = _abort_on_sigterm()
    error: BaseException | None = None
    try:
        run.log("info", "run_started")
        yield run
    except BaseException as exc:
        error = exc
        raise
    finally:
        restore_sigterm()
        run._finish(
            error,
            ledger_after=ledger_after,
            deltas=deltas,
            resamples=bootstrap_resamples,
            seed=bootstrap_seed,
        )


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _check_name(kind: str, name: str) -> None:
    if name in ("", ".", "..") or "/" in name or "\\" in name:
        raise ValueError(f"{kind} {name!r} cannot name a directory")


def _write_atomic(path: Path, text: str) -> None:
    """Write via a temp file, fsync, then os.replace: readers see the old file or the new one."""
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        handle.write(text + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _abort_on_sigterm() -> Callable[[], None]:
    """In the main thread, turn SIGTERM into RunAborted; returns what restores the old handler."""
    if threading.current_thread() is not threading.main_thread():
        return lambda: None
    previous = signal.getsignal(signal.SIGTERM)

    def abort(signum: int, frame: FrameType | None) -> None:
        raise RunAborted("received SIGTERM")

    signal.signal(signal.SIGTERM, abort)

    def restore() -> None:
        # None: the old handler was not set from Python and cannot be put back; use the default.
        signal.signal(signal.SIGTERM, signal.SIG_DFL if previous is None else previous)

    return restore
