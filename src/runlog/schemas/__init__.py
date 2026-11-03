"""The runlog contract. Every file a run writes validates against one of these."""

from pydantic import BaseModel

from runlog.schemas.common import (
    SCHEMA_VERSION,
    Api,
    NullReason,
    Status,
    Tokens,
)
from runlog.schemas.manifest import (
    Budget,
    DatasetInfo,
    Environment,
    ErrorInfo,
    GitInfo,
    GpuInfo,
    Manifest,
    ModelRef,
    Price,
    PriceTable,
)
from runlog.schemas.records import (
    UNPRICED,
    CallRecord,
    ItemRecord,
    JudgeVerdict,
    LogLine,
    ToolCall,
)
from runlog.schemas.summary import ArmDelta, ArmSummary, Bootstrap, MeanCI, Percentiles, Summary

# One JSON Schema file per record kind, written by `runlog schemas`.
JSON_SCHEMAS: dict[str, type[BaseModel]] = {
    "manifest": Manifest,
    "call": CallRecord,
    "item": ItemRecord,
    "summary": Summary,
    "log_line": LogLine,
}

__all__ = [
    "JSON_SCHEMAS",
    "SCHEMA_VERSION",
    "UNPRICED",
    "Api",
    "ArmDelta",
    "ArmSummary",
    "Bootstrap",
    "Budget",
    "CallRecord",
    "DatasetInfo",
    "Environment",
    "ErrorInfo",
    "GitInfo",
    "GpuInfo",
    "ItemRecord",
    "JudgeVerdict",
    "LogLine",
    "Manifest",
    "MeanCI",
    "ModelRef",
    "NullReason",
    "Percentiles",
    "Price",
    "PriceTable",
    "Status",
    "Summary",
    "Tokens",
    "ToolCall",
]
