from datetime import UTC, datetime
from typing import Final

import pytest

from runlog.core.summary import summarize
from runlog.schemas import (
    SCHEMA_VERSION,
    UNPRICED,
    Api,
    ArmSummary,
    CallRecord,
    ItemRecord,
    MeanCI,
    Summary,
    Tokens,
)
from runlog.schemas.records import MetricValue

pytestmark = pytest.mark.unit

V: Final = SCHEMA_VERSION
T0 = datetime(2026, 11, 3, tzinfo=UTC)
NO_TOKENS = Tokens()


def item(item_id: str, arm: str, error: str | None = None, **metrics: MetricValue) -> ItemRecord:
    return ItemRecord(schema_version=V, item_id=item_id, arm=arm, metrics=metrics, error=error)


def call(
    n: int,
    arm: str | None,
    *,
    latency_ms: float | None = 100.0,
    tokens: Tokens = NO_TOKENS,
    cost: float | None = 0.0,
    real: bool = False,
    error_type: str | None = None,
) -> CallRecord:
    return CallRecord(
        schema_version=V,
        call_id=f"c{n:06d}",
        arm=arm,
        role="answerer",
        provider="fake",
        deployment="fake-model",
        api=Api.CHAT,
        real=real,
        started_at=T0,
        latency_ms=latency_ms,
        tokens=tokens,
        cost_usd=cost,
        cost_null_reason=UNPRICED if cost is None else None,
        error_type=error_type,
    )


TWO_ARMS = [
    item("q1", "base", correct=True, f1=0.5),
    item("q2", "base", correct=False, f1=0.25),
    item("q3", "base", correct=True, f1=0.75),
    item("q4", "base", correct=False, f1=0.0),
    item("q1", "rag", correct=True, f1=1.0),
    item("q2", "rag", correct=True, f1=0.5),
    item("q3", "rag", correct=True, f1=0.75),
    item("q4", "rag", correct=False, f1=0.25),
]


def arm(summary: Summary, name: str) -> ArmSummary:
    return next(a for a in summary.arms if a.arm == name)


def test_seeded_bootstrap_numbers_are_pinned() -> None:
    summary = summarize(
        run_id="r",
        experiment="e",
        items=TWO_ARMS,
        calls=[],
        deltas=[("rag", "base")],
        resamples=1000,
        seed=7,
    )
    assert arm(summary, "base").metrics == {
        "correct": MeanCI(mean=0.5, ci_low=0.0, ci_high=1.0, n=4),
        "f1": MeanCI(mean=0.375, ci_low=0.12343750000000142, ci_high=0.625, n=4),
    }
    assert arm(summary, "rag").metrics == {
        "correct": MeanCI(mean=0.75, ci_low=0.25, ci_high=1.0, n=4),
        "f1": MeanCI(mean=0.625, ci_low=0.3734375000000014, ci_high=0.875, n=4),
    }
    pinned = [(d.metric, d.delta, d.ci_low, d.ci_high, d.paired, d.n) for d in summary.deltas]
    assert pinned == [
        ("correct", 0.25, 0.0, 0.75, True, 4),
        ("f1", 0.25, 0.0625, 0.4375, True, 4),
    ]
    assert summary.bootstrap.resamples == 1000 and summary.bootstrap.seed == 7


def test_same_seed_reproduces_and_another_seed_moves_the_interval() -> None:
    items = [item(f"q{i}", "a", x=i / 16) for i in range(16)]

    def f1_ci(seed: int) -> MeanCI:
        summary = summarize(run_id="r", experiment="e", items=items, calls=[], seed=seed)
        return summary.arms[0].metrics["x"]

    assert f1_ci(3) == f1_ci(3)
    assert f1_ci(3) != f1_ci(4)


def test_a_ci_brackets_the_mean_and_narrows_with_more_items() -> None:
    few = [item(f"q{i}", "a", x=float(i % 2)) for i in range(10)]
    many = [item(f"q{i}", "a", x=float(i % 2)) for i in range(1000)]
    narrow = summarize(run_id="r", experiment="e", items=many, calls=[]).arms[0].metrics["x"]
    wide = summarize(run_id="r", experiment="e", items=few, calls=[]).arms[0].metrics["x"]
    for ci in (narrow, wide):
        assert ci.ci_low <= ci.mean == 0.5 <= ci.ci_high
    assert narrow.ci_high - narrow.ci_low < wide.ci_high - wide.ci_low


def test_paired_deltas_use_shared_items_only() -> None:
    items = [
        item("q1", "base", x=0.0),
        item("q2", "base", x=1.0),
        item("q1", "new", x=0.5),
        item("q3", "new", x=1.0),
    ]
    (delta,) = summarize(
        run_id="r", experiment="e", items=items, calls=[], deltas=[("new", "base")]
    ).deltas
    assert (delta.delta, delta.ci_low, delta.ci_high, delta.paired, delta.n) == (
        0.5,
        0.5,
        0.5,
        True,
        1,
    )


def test_without_shared_items_the_delta_is_unpaired() -> None:
    # The rag arm scored different item ids, so nothing can be paired.
    items = [
        i.model_copy(update={"item_id": f"x{i.item_id}"}) if i.arm == "rag" else i for i in TWO_ARMS
    ]
    summary = summarize(
        run_id="r",
        experiment="e",
        items=items,
        calls=[],
        deltas=[("rag", "base")],
        resamples=1000,
        seed=7,
    )
    pinned = [(d.metric, d.delta, d.ci_low, d.ci_high, d.paired, d.n) for d in summary.deltas]
    assert pinned == [
        ("correct", 0.25, -0.5, 0.75, False, 8),
        ("f1", 0.25, -0.125, 0.625, False, 8),
    ]


def test_deltas_skip_missing_arms_and_metrics_one_arm_lacks() -> None:
    items = [item("q1", "base", x=1.0, only_base=1.0), item("q1", "new", x=0.0)]
    summary = summarize(
        run_id="r",
        experiment="e",
        items=items,
        calls=[],
        deltas=[("new", "base"), ("never_started", "base"), ("new", "gone")],
    )
    assert [(d.metric, d.arm, d.baseline, d.delta) for d in summary.deltas] == [
        ("x", "new", "base", -1.0)
    ]


def test_bools_count_as_zero_or_one_and_none_is_skipped() -> None:
    items = [
        item("q1", "a", ok=True, unknown=None),
        item("q2", "a", ok=None, unknown=None),
        item("q3", "a", ok=False, unknown=None),
    ]
    metrics = summarize(run_id="r", experiment="e", items=items, calls=[]).arms[0].metrics
    assert metrics["ok"].mean == 0.5 and metrics["ok"].n == 2
    assert "unknown" not in metrics


def test_one_value_gives_a_zero_width_interval() -> None:
    metrics = summarize(run_id="r", experiment="e", items=[item("q", "a", x=0.3)], calls=[])
    assert metrics.arms[0].metrics["x"] == MeanCI(mean=0.3, ci_low=0.3, ci_high=0.3, n=1)


def test_arms_follow_first_appearance_in_items_then_calls() -> None:
    items = [item("q1", "b"), item("q1", "a"), item("q2", "b")]
    calls = [call(1, "c"), call(2, "a"), call(3, None)]
    summary = summarize(run_id="r", experiment="e", items=items, calls=calls)
    assert [a.arm for a in summary.arms] == ["b", "a", "c"]
    c = arm(summary, "c")
    assert (c.n_items, c.metrics, c.n_calls, c.cost_per_item_usd) == (0, {}, 1, None)


def test_calls_give_counts_tokens_latency_cost_and_errors_per_arm() -> None:
    calls = [
        call(1, "a", latency_ms=float(ms), tokens=Tokens(input=10, output=2), cost=0.25)
        for ms in range(1, 101)
    ]
    calls += [
        call(101, "a", latency_ms=None, cost=None, real=True, error_type="TimeoutError"),
        call(102, "b", tokens=Tokens(input=99), cost=1.0),
    ]
    items = [item("q1", "a"), item("q2", "a", error="boom"), item("q1", "b")]
    a = arm(summarize(run_id="r", experiment="e", items=items, calls=calls), "a")
    assert (a.n_items, a.n_calls, a.n_real_calls) == (2, 101, 1)
    assert a.tokens == Tokens(input=1000, output=200)
    assert a.latency_ms is not None
    assert (a.latency_ms.p50, a.latency_ms.p95, a.latency_ms.p99) == pytest.approx(
        (50.5, 95.05, 99.01)
    )
    assert (a.cost_usd, a.cost_per_item_usd, a.n_unpriced_calls, a.n_errors) == (25.0, 12.5, 1, 2)


def test_latency_is_none_when_no_call_has_one() -> None:
    summary = summarize(run_id="r", experiment="e", items=[], calls=[call(1, "a", latency_ms=None)])
    assert summary.arms[0].latency_ms is None


def test_items_carry_tokens_and_cost_when_their_arm_has_no_calls() -> None:
    items = [
        ItemRecord(
            schema_version=V, item_id="q1", arm="bench", tokens=Tokens(output=5), cost_usd=0.5
        ),
        ItemRecord(schema_version=V, item_id="q2", arm="bench", tokens=Tokens(output=7)),
    ]
    bench = summarize(run_id="r", experiment="e", items=items, calls=[]).arms[0]
    assert (bench.tokens, bench.cost_usd, bench.cost_per_item_usd) == (Tokens(output=12), 0.5, 0.25)
    assert bench.latency_ms is None and bench.n_calls == 0


def test_bad_bootstrap_settings_are_refused() -> None:
    with pytest.raises(ValueError, match="confidence"):
        summarize(run_id="r", experiment="e", items=[], calls=[], confidence=1.5)
    with pytest.raises(ValueError, match="resamples"):
        summarize(run_id="r", experiment="e", items=[], calls=[], resamples=0)


def test_an_empty_run_summarizes_to_no_arms() -> None:
    summary = summarize(run_id="r", experiment="e", items=[], calls=[], deltas=[("a", "b")])
    assert (summary.arms, summary.deltas) == ([], [])
