"""summary.json: per-arm means with bootstrap CIs, latency, tokens, cost, and arm deltas."""

from typing import Annotated

from pydantic import Field

from runlog.schemas.common import Frozen, NonNegFloat, NonNegInt, SchemaVersion, Tokens


class MeanCI(Frozen):
    """Mean of one metric over the arm's items, with a percentile-bootstrap CI."""

    mean: float
    ci_low: float
    ci_high: float
    n: Annotated[int, Field(gt=0)]  # items with a value for this metric


class Percentiles(Frozen):
    p50: NonNegFloat
    p95: NonNegFloat
    p99: NonNegFloat


class ArmSummary(Frozen):
    arm: str
    n_items: NonNegInt
    metrics: dict[str, MeanCI]
    n_calls: NonNegInt
    n_real_calls: NonNegInt
    tokens: Tokens
    latency_ms: Percentiles | None  # over the arm's call latencies; None without calls
    cost_usd: NonNegFloat  # sum of priced calls (or of item costs when items carry them)
    cost_per_item_usd: NonNegFloat | None
    n_unpriced_calls: NonNegInt
    n_errors: NonNegInt  # failed calls plus items with an error


class ArmDelta(Frozen):
    """arm minus baseline for one metric; paired over shared item ids when both arms have them."""

    metric: str
    arm: str
    baseline: str
    delta: float
    ci_low: float
    ci_high: float
    paired: bool
    n: Annotated[int, Field(gt=0)]


class Bootstrap(Frozen):
    resamples: Annotated[int, Field(gt=0)]
    seed: int
    confidence: Annotated[float, Field(gt=0, lt=1)] = 0.95


class Summary(Frozen):
    schema_version: SchemaVersion
    run_id: str
    experiment: str
    bootstrap: Bootstrap
    arms: list[ArmSummary]
    deltas: list[ArmDelta] = []
