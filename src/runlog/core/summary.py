"""summary.json from a run's records: per-arm metric means with percentile-bootstrap CIs, call
counts, tokens, latency percentiles, cost and errors, plus arm-minus-baseline deltas.

Every CI draws from a fresh `numpy.random.default_rng(seed)`, so a number depends only on its own
data and the seed, never on how many other metrics or arms the run has.

numpy is imported inside the two functions that use it, not at module level, so `import runlog`
does not load it: coverage's `--cov=<dotted.package>` imports the parent package and then drops
the modules it loaded, and numpy 2 refuses to be loaded a second time in one process.
"""

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

from runlog.schemas import (
    SCHEMA_VERSION,
    ArmDelta,
    ArmSummary,
    Bootstrap,
    CallRecord,
    ItemRecord,
    MeanCI,
    Percentiles,
    Summary,
    Tokens,
)

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

# metric -> (item_id, value) in item order; bools count as 0/1 and None values are left out.
MetricValues = dict[str, list[tuple[str, float]]]


def summarize(
    *,
    run_id: str,
    experiment: str,
    items: Sequence[ItemRecord],
    calls: Sequence[CallRecord],
    deltas: Sequence[tuple[str, str]] = (),
    resamples: int = 2000,
    seed: int = 0,
    confidence: float = 0.95,
) -> Summary:
    """Summarize the records. `deltas` holds (arm, baseline) pairs; a pair whose arms have no
    items yet (a run that stopped early) is left out rather than failing the summary."""
    bootstrap = Bootstrap(resamples=resamples, seed=seed, confidence=confidence)
    items_by_arm: dict[str, list[ItemRecord]] = {}
    for item in items:
        items_by_arm.setdefault(item.arm, []).append(item)
    calls_by_arm: dict[str, list[CallRecord]] = {}
    for call in calls:
        if call.arm is not None:
            calls_by_arm.setdefault(call.arm, []).append(call)
    values = {arm: _metric_values(arm_items) for arm, arm_items in items_by_arm.items()}
    arms = list(dict.fromkeys([*items_by_arm, *calls_by_arm]))  # order of first appearance
    return Summary(
        schema_version=SCHEMA_VERSION,
        run_id=run_id,
        experiment=experiment,
        bootstrap=bootstrap,
        arms=[
            _arm_summary(
                arm,
                items_by_arm.get(arm, []),
                calls_by_arm.get(arm, []),
                values.get(arm, {}),
                bootstrap,
            )
            for arm in arms
        ],
        deltas=[
            _delta(metric, arm, baseline, values[arm][metric], values[baseline][metric], bootstrap)
            for arm, baseline in deltas
            if arm in values and baseline in values
            for metric in values[arm]
            if metric in values[baseline]
        ],
    )


def _metric_values(items: Sequence[ItemRecord]) -> MetricValues:
    values: MetricValues = {}
    for item in items:
        for name, value in item.metrics.items():
            if value is not None:
                values.setdefault(name, []).append((item.item_id, float(value)))
    return values


def _arm_summary(
    arm: str,
    items: Sequence[ItemRecord],
    calls: Sequence[CallRecord],
    values: MetricValues,
    bootstrap: Bootstrap,
) -> ArmSummary:
    if calls:
        tokens = sum((call.tokens for call in calls), Tokens())
        cost = math.fsum(call.cost_usd for call in calls if call.cost_usd is not None)
    else:  # items timed and priced elsewhere carry their own totals
        tokens = sum((item.tokens for item in items), Tokens())
        cost = math.fsum(item.cost_usd for item in items if item.cost_usd is not None)
    latencies = [call.latency_ms for call in calls if call.latency_ms is not None]
    return ArmSummary(
        arm=arm,
        n_items=len(items),
        metrics={
            name: _mean_ci([v for _, v in pairs], bootstrap) for name, pairs in values.items()
        },
        n_calls=len(calls),
        n_real_calls=sum(call.real for call in calls),
        tokens=tokens,
        latency_ms=_percentiles(latencies) if latencies else None,
        cost_usd=cost,
        cost_per_item_usd=cost / len(items) if items else None,
        n_unpriced_calls=sum(call.cost_usd is None for call in calls),
        n_errors=sum(call.error_type is not None for call in calls)
        + sum(item.error is not None for item in items),
    )


def _mean_ci(values: list[float], bootstrap: Bootstrap) -> MeanCI:
    low, high = _bootstrap_ci(bootstrap, values)
    return MeanCI(mean=_mean(values), ci_low=low, ci_high=high, n=len(values))


def _delta(
    metric: str,
    arm: str,
    baseline: str,
    arm_values: list[tuple[str, float]],
    baseline_values: list[tuple[str, float]],
    bootstrap: Bootstrap,
) -> ArmDelta:
    """Paired over the item ids both arms scored, when there are any; otherwise the difference of
    two independently resampled means, with n counting the values of both arms."""
    # An item id appears once per arm (the writer and `runlog validate` refuse repeats).
    by_id, baseline_by_id = dict(arm_values), dict(baseline_values)
    shared = [item_id for item_id in by_id if item_id in baseline_by_id]
    if shared:
        diffs = [by_id[i] - baseline_by_id[i] for i in shared]
        delta, n = _mean(diffs), len(shared)
        low, high = _bootstrap_ci(bootstrap, diffs)
    else:
        a = [v for _, v in arm_values]
        b = [v for _, v in baseline_values]
        delta, n = _mean(a) - _mean(b), len(a) + len(b)
        low, high = _bootstrap_ci(bootstrap, a, minus=b)
    return ArmDelta(
        metric=metric,
        arm=arm,
        baseline=baseline,
        delta=delta,
        ci_low=low,
        ci_high=high,
        paired=bool(shared),
        n=n,
    )


def _mean(values: list[float]) -> float:
    return math.fsum(values) / len(values)


def _bootstrap_ci(
    bootstrap: Bootstrap, values: list[float], minus: list[float] | None = None
) -> tuple[float, float]:
    """Percentile-bootstrap CI of mean(values), or of mean(values) - mean(minus) with each side
    resampled on its own."""
    import numpy as np

    rng = np.random.default_rng(bootstrap.seed)

    def resampled_means(sample: list[float]) -> "NDArray[np.float64]":
        data = np.array(sample, dtype=np.float64)
        picks = rng.integers(0, len(data), size=(bootstrap.resamples, len(data)))
        means: NDArray[np.float64] = data[picks].mean(axis=1)
        return means

    stats = resampled_means(values)
    if minus is not None:
        stats = stats - resampled_means(minus)
    tail = (1 - bootstrap.confidence) / 2
    low, high = np.quantile(stats, [tail, 1 - tail])
    return float(low), float(high)


def _percentiles(latencies: list[float]) -> Percentiles:
    import numpy as np

    p50, p95, p99 = np.percentile(np.array(latencies, dtype=np.float64), [50, 95, 99])
    return Percentiles(p50=float(p50), p95=float(p95), p99=float(p99))
