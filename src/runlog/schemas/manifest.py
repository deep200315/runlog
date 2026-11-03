"""manifest.json: what ran, on what, with which data, models, prices and budget."""

from datetime import datetime
from typing import Any, Self

from pydantic import model_validator

from runlog.schemas.common import (
    Frozen,
    NonNegFloat,
    NonNegInt,
    NullReason,
    SchemaVersion,
    Sha256,
    Status,
)


class GitInfo(Frozen):
    commit: str | None  # None when the code shipped without .git (e.g. git archive on vast.ai)
    dirty: bool | None


class DatasetInfo(Frozen):
    name: str
    version: str | None = None
    sha256: Sha256 | None = None
    item_count: NonNegInt | None = None


class ModelRef(Frozen):
    """The model behind one role (answerer, judge, engine, ...)."""

    provider: str  # e.g. "azure", "vllm", "fake"
    deployment: str  # the name requests are sent to
    model: str | None = None  # the underlying model, when it differs from the deployment


class Price(Frozen):
    """USD per million tokens. Reasoning tokens are billed as output."""

    input_per_mtok: NonNegFloat
    output_per_mtok: NonNegFloat
    cached_input_per_mtok: NonNegFloat | None = None  # None: billed as input


class PriceTable(Frozen):
    source: str  # where the prices come from (a URL or a contract)
    date: str  # ISO date the prices were read
    prices: dict[str, Price]  # deployment -> price


class Budget(Frozen):
    """The paid-call ledger. Real calls recorded with a ledger_seq must equal the ledger delta."""

    hard_limit: NonNegInt | None = None
    ledger_path: str | None = None
    ledger_before: NonNegInt | None = None
    ledger_after: NonNegInt | None = None
    note: str | None = None  # e.g. "no paid calls: self-hosted engine billed by GPU time"

    @model_validator(mode="after")
    def _ledger_moves_forward(self) -> Self:
        if (
            self.ledger_before is not None
            and self.ledger_after is not None
            and self.ledger_after < self.ledger_before
        ):
            raise ValueError("ledger_after cannot be smaller than ledger_before")
        return self


class GpuInfo(Frozen):
    name: str
    count: NonNegInt = 1
    driver: str | None = None
    memory_gb: NonNegFloat | None = None


class Environment(Frozen):
    os: str
    python: str
    cpu: str | None = None
    gpus: list[GpuInfo] = []
    image: str | None = None  # container image the run executed in
    image_digest: str | None = None
    dph: NonNegFloat | None = None  # vast.ai $/hour of the instance, read back from vast.ai
    instance_id: str | None = None


class ErrorInfo(Frozen):
    type: str
    message: str  # redacted


class Manifest(Frozen):
    schema_version: SchemaVersion
    run_id: str
    project: str
    experiment: str
    command: list[str]
    started_at: datetime
    ended_at: datetime | None = None
    status: Status
    git: GitInfo
    config: dict[str, Any]  # the full config snapshot, as JSON
    config_sha256: Sha256  # sha256 of the canonical JSON of `config`
    seed: int | None = None
    dataset: DatasetInfo | None = None
    models: dict[str, ModelRef] = {}  # role -> model
    prices: PriceTable | None = None
    budget: Budget = Budget()
    environment: Environment
    log_payloads: bool = False
    error: ErrorInfo | None = None
    backfilled: bool = False  # rebuilt after the fact from older records, with no new calls
    nulls: list[NullReason] = []  # fields left null on purpose, and why

    @model_validator(mode="after")
    def _status_fits(self) -> Self:
        finished = self.status is not Status.RUNNING
        if finished and self.ended_at is None and not self.backfilled:
            raise ValueError(f"a {self.status} run needs ended_at")
        if self.status is Status.SUCCEEDED and self.error is not None:
            raise ValueError("a succeeded run has no error")
        if self.status in (Status.FAILED, Status.ABORTED) and self.error is None:
            raise ValueError(f"a {self.status} run records its error")
        return self
