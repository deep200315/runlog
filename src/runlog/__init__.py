"""Structured, schema-validated experiment logs (ENGINEERING.md section 11)."""

from runlog.core.environment import collect_environment, git_info
from runlog.core.pricing import cost_usd
from runlog.core.summary import summarize
from runlog.core.writer import Run, RunAborted, start_run
from runlog.schemas import (
    SCHEMA_VERSION,
    Api,
    Budget,
    CallRecord,
    DatasetInfo,
    Environment,
    GitInfo,
    ItemRecord,
    JudgeVerdict,
    ModelRef,
    Price,
    PriceTable,
    Status,
    Tokens,
    ToolCall,
)

__version__ = "0.1.0"

__all__ = [
    "SCHEMA_VERSION",
    "Api",
    "Budget",
    "CallRecord",
    "DatasetInfo",
    "Environment",
    "GitInfo",
    "ItemRecord",
    "JudgeVerdict",
    "ModelRef",
    "Price",
    "PriceTable",
    "Run",
    "RunAborted",
    "Status",
    "Tokens",
    "ToolCall",
    "__version__",
    "collect_environment",
    "cost_usd",
    "git_info",
    "start_run",
    "summarize",
]
