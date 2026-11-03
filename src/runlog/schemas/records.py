"""calls.jsonl, items.jsonl and run.log: one JSON object per line."""

from datetime import datetime
from typing import Literal, Self

from pydantic import model_validator

from runlog.schemas.common import Api, Frozen, NonNegFloat, NonNegInt, SchemaVersion, Tokens

UNPRICED = "unpriced"  # the cost_null_reason when no price is known for the deployment


class CallRecord(Frozen):
    """One model call, real or fake."""

    schema_version: SchemaVersion
    call_id: str
    item_id: str | None = None
    arm: str | None = None  # the arm (system, config) this call served; item ids repeat across arms
    role: str  # e.g. "answerer", "judge", "engine"
    provider: str
    deployment: str
    api: Api
    real: bool  # True: a real model answered; False: a fake, stub or replay
    request_id: str | None = None
    started_at: datetime
    latency_ms: NonNegFloat | None  # total; None only when unknown (backfills)
    ttft_ms: NonNegFloat | None = None  # time to first token, when streaming
    http_status: int | None = None
    error_type: str | None = None
    error_message: str | None = None  # redacted
    retries: NonNegInt = 0
    tokens: Tokens = Tokens()
    cost_usd: NonNegFloat | None = None
    cost_null_reason: str | None = None  # why cost_usd is null, e.g. "unpriced"
    ledger_seq: NonNegInt | None = None  # position on the paid-call ledger; None: not ledgered
    payload_path: str | None = None  # relative to the run dir, when log_payloads is on

    @model_validator(mode="after")
    def _cost_or_reason(self) -> Self:
        if (self.cost_usd is None) == (self.cost_null_reason is None):
            raise ValueError("give cost_usd, or leave it null with cost_null_reason")
        if self.error_message is not None and self.error_type is None:
            raise ValueError("an error_message needs its error_type")
        return self


class ToolCall(Frozen):
    name: str
    arguments: str  # JSON text, redacted


class JudgeVerdict(Frozen):
    verdict: str
    score: float | None = None
    rationale: str | None = None
    call_id: str | None = None  # the judge's own call record


MetricValue = float | int | bool | None


class ItemRecord(Frozen):
    """One evaluated item for one arm (system, config or variant)."""

    schema_version: SchemaVersion
    item_id: str
    arm: str
    input: str | None = None  # question or task
    reference: str | None = None  # gold answer
    output: str | None = None  # the system's answer
    citations: list[str] = []
    tool_calls: list[ToolCall] = []
    metrics: dict[str, MetricValue] = {}
    judge: JudgeVerdict | None = None
    n_calls: NonNegInt = 0
    tokens: Tokens = Tokens()
    latency_ms: NonNegFloat | None = None
    cost_usd: NonNegFloat | None = None
    error: str | None = None  # redacted


Level = Literal["debug", "info", "warning", "error"]
FieldValue = str | int | float | bool | None


class LogLine(Frozen):
    """One run.log line."""

    schema_version: SchemaVersion
    ts: datetime
    level: Level
    event: str
    run_id: str
    item_id: str | None = None
    call_id: str | None = None
    fields: dict[str, FieldValue] = {}  # redacted
