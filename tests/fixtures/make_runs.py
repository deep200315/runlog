"""Writes the example runs under tests/fixtures/runs/demo/ that `make validate-results` checks:
one that succeeded with two arms and a delta, and one that failed part way through.

Deterministic (fixed clock, timer, run ids, environment and bootstrap seed; fake calls only), so
tests/test_writer.py can check that a rerun reproduces the committed files byte for byte.
Regenerate after a schema change:

    rm -r tests/fixtures/runs/demo && uv run python tests/fixtures/make_runs.py
"""

import hashlib
import json
import sys
from contextlib import AbstractContextManager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final

from runlog import (
    SCHEMA_VERSION,
    Api,
    Budget,
    DatasetInfo,
    Environment,
    GitInfo,
    ItemRecord,
    JudgeVerdict,
    ModelRef,
    Price,
    PriceTable,
    Run,
    Tokens,
    start_run,
)

ROOT = Path(__file__).parent / "runs"
EXPERIMENT = "demo"
V: Final = SCHEMA_VERSION

# (item id, question, gold answer)
QUESTIONS = [
    ("q1", "What is 2 + 3?", "5"),
    ("q2", "What is 7 * 6?", "42"),
    ("q3", "What is 10 - 4?", "6"),
    ("q4", "What is 9 / 3?", "3"),
    ("q5", "What is 2 ** 5?", "32"),
    ("q6", "What is 17 % 5?", "2"),
]
# Which questions each fake arm answers right.
RIGHT = {"closed_book": {"q1", "q2", "q4"}, "rag": {"q1", "q2", "q3", "q4", "q5"}}

MODELS = {
    "answerer": ModelRef(provider="fake", deployment="fake-small"),
    "judge": ModelRef(provider="fake", deployment="fake-judge"),
}
PRICES = PriceTable(
    source="fixture: made-up prices for the example runs",
    date="2026-11-03",
    prices={  # the judge has no price, so its calls show up as unpriced
        "fake-small": Price(input_per_mtok=0.15, output_per_mtok=0.6, cached_input_per_mtok=0.075)
    },
)
DATASET = DatasetInfo(
    name="demo-arithmetic",
    version="1",
    sha256=hashlib.sha256(json.dumps(QUESTIONS).encode()).hexdigest(),
    item_count=len(QUESTIONS),
)
# Fixed, so the files do not depend on the machine that writes them.
ENVIRONMENT = Environment(os="fixture", python="3.12")
GIT = GitInfo(commit=None, dirty=None)
CONFIG = {
    "arms": ["closed_book", "rag"],
    "top_k": 3,
    "temperature": 0.0,
    "endpoint": "https://fake-resource.example.net/openai/v1",  # stored with its host redacted
}
COMMAND = ["uv", "run", "python", "tests/fixtures/make_runs.py"]


class FakeTime:
    """A wall clock and a perf timer that move only when the fake model says so."""

    def __init__(self, start: datetime) -> None:
        self._start = start
        self._elapsed_s = 0.0

    def clock(self) -> datetime:
        return self._start + timedelta(seconds=self._elapsed_s)

    def timer(self) -> float:
        return self._elapsed_s

    def advance(self, ms: float) -> None:
        self._elapsed_s += ms / 1000


def answer_item(
    run: Run, fake_time: FakeTime, arm: str, n: int, *, fail_answer: bool = False
) -> None:
    """One item: a fake answerer call, a fake judge call, then the item record."""
    item_id, question, gold = QUESTIONS[n]
    right = item_id in RIGHT[arm]
    output: str | None = gold if right else str(int(gold) + 1)
    error: str | None = None
    tokens = Tokens(input=120 + 10 * n, cached_input=64, output=8 + n)
    citations = [f"doc-{n + 1}", "https://arxiv.org/abs/2005.11401"] if arm == "rag" else []
    try:
        with run.call(
            role="answerer",
            provider="fake",
            deployment="fake-small",
            api=Api.CHAT,
            item_id=item_id,
            arm=arm,
        ) as call:
            fake_time.advance(40 + 5 * n)
            call.first_token()
            fake_time.advance(200 + 30 * n)
            if fail_answer:
                call.set_http_status(504)
                raise TimeoutError("fake model timed out after 240 ms")
            call.set_http_status(200)
            call.set_request_id(f"fake-req-{arm}-{item_id}")
            call.set_usage(tokens)
    except TimeoutError as exc:
        error, output = f"answerer failed: {exc}", None
        run.log("warning", "answer_failed", item_id=item_id, call_id=call.call_id)
    judge_tokens = Tokens(input=200, output=12, reasoning=4)
    with run.call(
        role="judge",
        provider="fake",
        deployment="fake-judge",
        api=Api.RESPONSES,
        item_id=item_id,
        arm=arm,
    ) as judge:
        fake_time.advance(150)
        judge.set_http_status(200)
        judge.set_usage(judge_tokens)
    score = 1.0 if right and error is None else 0.0
    run.add_item(
        ItemRecord(
            schema_version=V,
            item_id=item_id,
            arm=arm,
            input=question,
            reference=gold,
            output=output,
            citations=citations,
            metrics={"exact_match": score == 1.0, "judge_score": score},
            judge=JudgeVerdict(
                verdict="correct" if score else "incorrect",
                score=score,
                rationale=f"Expected {gold}, got {output or 'no answer'}.",
                call_id=judge.call_id,
            ),
            n_calls=2,
            tokens=(Tokens() if error else tokens) + judge_tokens,
            latency_ms=(40 + 5 * n) + (200 + 30 * n) + 150,
            error=error,
        )
    )
    run.log("info", "item_done", item_id=item_id, score=score)


def succeeded_run(root: Path) -> Path:
    fake_time = FakeTime(datetime(2026, 11, 3, 12, 0, 0, tzinfo=UTC))
    with open_run(root, fake_time, "20261103T120000Z-demo-0001") as run:
        note_fixed_fields(run)
        for arm in ("closed_book", "rag"):
            for n in range(len(QUESTIONS)):
                answer_item(run, fake_time, arm, n)
    return run.dir


def failed_run(root: Path) -> Path:
    """Answers two items, records a failed call on the third, then crashes."""
    fake_time = FakeTime(datetime(2026, 11, 3, 13, 0, 0, tzinfo=UTC))
    try:
        with open_run(root, fake_time, "20261103T130000Z-demo-0002") as run:
            note_fixed_fields(run)
            answer_item(run, fake_time, "rag", 0)
            answer_item(run, fake_time, "rag", 1)
            answer_item(run, fake_time, "rag", 2, fail_answer=True)
            raise RuntimeError(
                "fake endpoint https://fake-resource.example.net/openai/v1 returned 503"
            )
    except RuntimeError:
        pass  # the crash is the point: the manifest says failed and keeps every record
    return run.dir


def open_run(root: Path, fake_time: FakeTime, run_id: str) -> AbstractContextManager[Run]:
    return start_run(
        root=root,
        project="runlog",
        experiment=EXPERIMENT,
        config=CONFIG,
        command=COMMAND,
        seed=0,
        dataset=DATASET,
        models=MODELS,
        prices=PRICES,
        budget=Budget(hard_limit=0, ledger_before=0, note="fake calls only: none is ledgered"),
        ledger_after=lambda: 0,
        environment=ENVIRONMENT,
        git=GIT,
        run_id=run_id,
        deltas=[("rag", "closed_book")],
        bootstrap_resamples=1000,
        bootstrap_seed=0,
        clock=fake_time.clock,
        timer=fake_time.timer,
    )


def note_fixed_fields(run: Run) -> None:
    run.note_null("git", "fixture: written by a script, not tied to a commit")
    run.note_null("environment.cpu", "fixture: environment fixed so the files reproduce")


def make_runs(root: Path) -> list[Path]:
    return [succeeded_run(root), failed_run(root)]


if __name__ == "__main__":
    for run_dir in make_runs(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT):
        print(run_dir)
