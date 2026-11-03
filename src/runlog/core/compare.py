"""`runlog compare`: two runs' metric means per arm, and a seeded bootstrap CI of B - A."""

from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from runlog.config import get_settings
from runlog.core.validate import ITEMS, MANIFEST
from runlog.schemas import Bootstrap, ItemRecord, Manifest

Floats = NDArray[np.float64]


class MetricComparison(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    arm: str
    metric: str
    n_a: int
    n_b: int
    mean_a: float
    mean_b: float
    difference: float  # mean_b - mean_a
    ci_low: float
    ci_high: float
    paired: bool  # True when both runs scored exactly the same item ids


class Comparison(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    run_a: str
    run_b: str
    bootstrap: Bootstrap
    metrics: list[MetricComparison]  # sorted by arm, then metric


# arm -> metric -> item_id -> values (an item scored twice keeps both values)
Values = dict[str, dict[str, dict[str, list[float]]]]


def _values(run_dir: Path) -> Values:
    values: Values = {}
    for line in (run_dir / ITEMS).read_bytes().splitlines():
        if not line.strip():
            continue
        item = ItemRecord.model_validate_json(line)
        for metric, value in item.metrics.items():
            if value is not None:
                by_item = values.setdefault(item.arm, {}).setdefault(metric, {})
                by_item.setdefault(item.item_id, []).append(float(value))
    return values


def _flat(by_item: dict[str, list[float]]) -> Floats:
    return np.array([v for vs in by_item.values() for v in vs], dtype=np.float64)


def _compare(
    arm: str, metric: str, a: dict[str, list[float]], b: dict[str, list[float]], boot: Bootstrap
) -> MetricComparison:
    va, vb = _flat(a), _flat(b)
    rng = np.random.default_rng(boot.seed)  # fresh per metric: a CI never depends on the others
    one_each = all(len(vs) == 1 for vs in [*a.values(), *b.values()])
    paired = one_each and a.keys() == b.keys()
    if paired:
        diffs = np.array([b[i][0] - a[i][0] for i in a], dtype=np.float64)
        picks = rng.integers(0, len(diffs), size=(boot.resamples, len(diffs)))
        stats = diffs[picks].mean(axis=1)
    else:
        picks_a = rng.integers(0, len(va), size=(boot.resamples, len(va)))
        picks_b = rng.integers(0, len(vb), size=(boot.resamples, len(vb)))
        stats = vb[picks_b].mean(axis=1) - va[picks_a].mean(axis=1)
    tail = (1 - boot.confidence) / 2
    low, high = np.quantile(stats, [tail, 1 - tail])
    return MetricComparison(
        arm=arm,
        metric=metric,
        n_a=len(va),
        n_b=len(vb),
        mean_a=float(va.mean()),
        mean_b=float(vb.mean()),
        difference=float(vb.mean() - va.mean()),
        ci_low=float(low),
        ci_high=float(high),
        paired=paired,
    )


def compare_runs(
    a: Path, b: Path, *, resamples: int | None = None, seed: int | None = None
) -> Comparison:
    """For every arm and metric both runs scored: mean_a, mean_b, mean_b - mean_a and its
    bootstrap CI (paired over item ids when both runs scored the same items once each)."""
    settings = get_settings()
    boot = Bootstrap(
        resamples=settings.bootstrap_resamples if resamples is None else resamples,
        seed=settings.bootstrap_seed if seed is None else seed,
    )
    run_a = Manifest.model_validate_json((a / MANIFEST).read_bytes()).run_id
    run_b = Manifest.model_validate_json((b / MANIFEST).read_bytes()).run_id
    values_a, values_b = _values(a), _values(b)
    metrics = [
        _compare(arm, metric, values_a[arm][metric], values_b[arm][metric], boot)
        for arm in sorted(values_a.keys() & values_b.keys())
        for metric in sorted(values_a[arm].keys() & values_b[arm].keys())
    ]
    return Comparison(run_a=run_a, run_b=run_b, bootstrap=boot, metrics=metrics)
