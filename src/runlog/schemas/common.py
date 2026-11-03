"""Pieces every runlog record shares."""

from enum import StrEnum
from typing import Annotated, Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION: Final = "1.0"
SchemaVersion = Literal["1.0"]

NonNegInt = Annotated[int, Field(ge=0)]
NonNegFloat = Annotated[float, Field(ge=0)]
Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Status(StrEnum):
    RUNNING = "running"  # written at start; a run that still says this did not finish
    SUCCEEDED = "succeeded"
    FAILED = "failed"  # an exception ended it
    ABORTED = "aborted"  # a signal or Ctrl-C ended it


class Api(StrEnum):
    CHAT = "chat"  # /chat/completions
    RESPONSES = "responses"  # /responses
    COMPLETIONS = "completions"
    OTHER = "other"


class Tokens(Frozen):
    """Token counts as the provider reports them. cached_input is part of input; reasoning is
    part of output (OpenAI-compatible usage counts them that way)."""

    input: NonNegInt = 0
    cached_input: NonNegInt = 0
    output: NonNegInt = 0
    reasoning: NonNegInt = 0

    @model_validator(mode="after")
    def _parts_fit(self) -> Self:
        if self.cached_input > self.input:
            raise ValueError("cached_input is part of input and cannot exceed it")
        if self.reasoning > self.output:
            raise ValueError("reasoning is part of output and cannot exceed it")
        return self

    def __add__(self, other: "Tokens") -> "Tokens":
        return Tokens(
            input=self.input + other.input,
            cached_input=self.cached_input + other.cached_input,
            output=self.output + other.output,
            reasoning=self.reasoning + other.reasoning,
        )


class NullReason(Frozen):
    """A field left null on purpose, and why (backfills, unpriced models, unknown hosts)."""

    field: str  # dotted path, e.g. "environment.cpu" or "calls[*].latency_ms"
    reason: str
