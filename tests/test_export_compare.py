"""`export_run` writes a committed copy that validates and holds no payloads or run.log;
`compare_runs` gives seeded bootstrap CIs of the difference between two runs."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from runlog.core.compare import compare_runs
from runlog.core.export import DROPPED_TEXT_REASON, export_run
from runlog.core.validate import validate_run
from runlog.schemas import Budget, ErrorInfo, ItemRecord, Manifest, NullReason, Status
from test_validate import PUBLIC, call, default_calls, item, manifest, write_run

pytestmark = pytest.mark.integration


def unledgered(**update: Any) -> Manifest:
    """A manifest without a paid-call ledger, for runs with no calls."""
    return manifest(budget=Budget(), **update)


def payload_run(run_dir: Path) -> Path:
    calls = [
        call("c1", real=True, ledger_seq=6, payload_path="payloads/c1.json"),
        *default_calls()[1:],
    ]
    run = write_run(run_dir, manifest(log_payloads=True), calls=calls)
    (run / "payloads").mkdir()
    (run / "payloads" / "c1.json").write_text('{"request": {}, "response": {}}\n')
    return run


def lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


class TestExport:
    def test_copies_records_without_payloads_or_run_log(self, tmp_path: Path) -> None:
        run = payload_run(tmp_path / "runs" / "exp" / "run-1")
        dest = export_run(run, tmp_path / "results")
        assert dest == tmp_path / "results" / "exp" / "run-1"
        assert sorted(p.name for p in dest.iterdir()) == [
            "calls.jsonl",
            "items.jsonl",
            "manifest.json",
            "summary.json",
        ]
        assert (dest / "manifest.json").read_bytes() == (run / "manifest.json").read_bytes()
        assert (dest / "summary.json").read_bytes() == (run / "summary.json").read_bytes()
        assert [c["payload_path"] for c in lines(dest / "calls.jsonl")] == [None, None, None]
        assert [c["call_id"] for c in lines(dest / "calls.jsonl")] == ["c1", "c2", "c3"]
        assert [ItemRecord.model_validate(i) for i in lines(dest / "items.jsonl")] == [
            ItemRecord.model_validate(i) for i in lines(run / "items.jsonl")
        ]
        # The committed copy validates, though its manifest still says log_payloads.
        assert validate_run(dest, public_hosts=PUBLIC).ok

    def test_drop_text_nulls_item_text_and_says_why(self, tmp_path: Path) -> None:
        dest = export_run(write_run(tmp_path / "run"), tmp_path / "results", drop_text=True)
        items = [ItemRecord.model_validate(i) for i in lines(dest / "items.jsonl")]
        assert {(i.input, i.reference, i.output) for i in items} == {(None, None, None)}
        assert [i.metrics for i in items] == [
            {"correct": True},
            {"correct": False},
            {"correct": True},
        ]
        nulls = Manifest.model_validate_json((dest / "manifest.json").read_text()).nulls
        assert nulls == [
            NullReason(field=f"items[*].{f}", reason=DROPPED_TEXT_REASON)
            for f in ("input", "reference", "output")
        ]

    def test_a_failed_run_without_summary_exports(self, tmp_path: Path) -> None:
        m = manifest(status=Status.FAILED, error=ErrorInfo(type="KeyError", message="'x'"))
        dest = export_run(write_run(tmp_path / "run", m, summary=False), tmp_path / "results")
        assert sorted(p.name for p in dest.iterdir()) == [
            "calls.jsonl",
            "items.jsonl",
            "manifest.json",
        ]

    def test_an_invalid_copy_is_refused_and_no_copy_is_left(self, tmp_path: Path) -> None:
        run = write_run(tmp_path / "run", manifest(status=Status.RUNNING, ended_at=None))
        with pytest.raises(ValueError, match="status is running: the run did not finish"):
            export_run(run, tmp_path / "results")
        assert list((tmp_path / "results" / "exp").iterdir()) == []

    def test_a_canary_in_the_copy_is_refused_without_quoting_it(self, tmp_path: Path) -> None:
        secret = "canary-" + "Pp2" * 6
        run = write_run(tmp_path / "run", unledgered(), calls=[], items=[item("q", output=secret)])
        with pytest.raises(ValueError, match=r"items\.jsonl:1: contains a secret value") as caught:
            export_run(run, tmp_path / "results", secrets=[secret])
        assert secret not in str(caught.value)
        assert list((tmp_path / "results" / "exp").iterdir()) == []

    def test_re_export_replaces_the_previous_copy(self, tmp_path: Path) -> None:
        run = write_run(tmp_path / "run")
        dest = export_run(run, tmp_path / "results", drop_text=True)
        (dest / "stale.txt").write_text("old")
        assert export_run(run, tmp_path / "results") == dest
        assert not (dest / "stale.txt").exists()
        assert lines(dest / "items.jsonl")[0]["input"] == "What is 2 + 2?"

    @pytest.mark.parametrize("run_id", ["..", "a/b"])
    def test_run_id_must_be_one_directory_name(self, tmp_path: Path, run_id: str) -> None:
        run = write_run(tmp_path / "run", manifest(run_id=run_id), summary=False)
        with pytest.raises(ValueError, match="cannot be used as a directory name"):
            export_run(run, tmp_path / "results")


def scored_run(run_dir: Path, run_id: str, scores: dict[str, dict[str, list[float]]]) -> Path:
    """scores: arm -> metric -> one value per item q0, q1, ..."""
    metrics: dict[tuple[str, str], dict[str, float]] = {}
    for arm, by_metric in scores.items():
        for metric, values in by_metric.items():
            for i, value in enumerate(values):
                metrics.setdefault((arm, f"q{i}"), {})[metric] = value
    items = [item(item_id, arm, metrics=m) for (arm, item_id), m in metrics.items()]
    return write_run(run_dir, unledgered(run_id=run_id), calls=[], items=items)


class TestCompare:
    def test_means_difference_and_ci_over_common_arms_and_metrics(self, tmp_path: Path) -> None:
        a = scored_run(
            tmp_path / "a",
            "run-a",
            {"base": {"acc": [0, 1, 0, 1], "f1": [0.5] * 4}, "only_a": {"acc": [1.0]}},
        )
        b = scored_run(tmp_path / "b", "run-b", {"base": {"acc": [1, 1, 1, 0], "len": [3.0] * 4}})
        c = compare_runs(a, b, resamples=500, seed=1)
        assert (c.run_a, c.run_b) == ("run-a", "run-b")
        [row] = c.metrics
        assert (row.arm, row.metric, row.n_a, row.n_b) == ("base", "acc", 4, 4)
        assert (row.mean_a, row.mean_b, row.difference) == (0.5, 0.75, 0.25)
        assert row.paired
        assert row.ci_low <= row.difference <= row.ci_high
        assert -1.0 <= row.ci_low < row.ci_high <= 1.0

    def test_seeded_results_repeat_and_depend_on_the_seed(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(7)
        a = scored_run(tmp_path / "a", "a", {"x": {"m": list(rng.normal(0, 1, 30))}})
        b = scored_run(tmp_path / "b", "b", {"x": {"m": list(rng.normal(0.5, 1, 30))}})
        first = compare_runs(a, b, resamples=300, seed=3)
        assert compare_runs(a, b, resamples=300, seed=3) == first
        other_seed = compare_runs(a, b, resamples=300, seed=4)
        assert other_seed.metrics[0].ci_low != first.metrics[0].ci_low

    def test_paired_ci_matches_a_hand_computation(self, tmp_path: Path) -> None:
        a = scored_run(tmp_path / "a", "a", {"x": {"m": [0.0, 1.0, 2.0]}})
        b = scored_run(tmp_path / "b", "b", {"x": {"m": [1.0, 1.0, 4.0]}})
        row = compare_runs(a, b, resamples=200, seed=0).metrics[0]
        diffs = np.array([1.0, 0.0, 2.0])
        picks = np.random.default_rng(0).integers(0, 3, size=(200, 3))
        low, high = np.quantile(diffs[picks].mean(axis=1), [0.025, 0.975])
        assert (row.difference, row.ci_low, row.ci_high) == (1.0, float(low), float(high))

    def test_different_items_use_independent_resampling(self, tmp_path: Path) -> None:
        a = scored_run(tmp_path / "a", "a", {"x": {"m": [1.0, 1.0]}})
        b = scored_run(tmp_path / "b", "b", {"x": {"m": [0.0, 0.0, 0.0]}})
        row = compare_runs(a, b, resamples=100, seed=0).metrics[0]
        assert not row.paired
        assert (row.n_a, row.n_b, row.difference, row.ci_low, row.ci_high) == (
            2,
            3,
            -1.0,
            -1.0,
            -1.0,
        )

    def test_bools_count_as_0_or_1_and_nulls_are_skipped(self, tmp_path: Path) -> None:
        items = [
            item("q1", metrics={"ok": True, "s": None}),
            item("q2", metrics={"ok": False, "s": None}),
        ]
        a = write_run(tmp_path / "a", unledgered(), calls=[], items=items)
        c = compare_runs(a, a, resamples=50, seed=0)
        assert [(r.metric, r.mean_a, r.difference, r.ci_low, r.ci_high) for r in c.metrics] == [
            ("ok", 0.5, 0.0, 0.0, 0.0)
        ]

    def test_bootstrap_defaults_come_from_settings(self, tmp_path: Path) -> None:
        a = scored_run(tmp_path / "a", "a", {"x": {"m": [1.0]}})
        boot = compare_runs(a, a).bootstrap
        assert (boot.resamples, boot.seed, boot.confidence) == (2000, 0, 0.95)
