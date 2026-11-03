"""The `runlog` command as a user runs it. The canary file is a fake one in tmp_path, set through
RUNLOG_ENV_AZURE_PATH, so these tests never read the owner's secrets."""

import contextlib
import itertools
import json
import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from typer.testing import CliRunner

from runlog import start_run
from runlog.cli import app
from runlog.config import get_settings
from runlog.core.summary import summarize
from runlog.core.usage import request_id, tokens_from_responses
from runlog.core.validate import json_schema_files
from runlog.schemas import Budget, Environment, GitInfo, ItemRecord
from test_validate import T0, call, default_calls, default_items, item, manifest, write_run

pytestmark = pytest.mark.e2e

FAKE_KEY = "Kk9" * 11 + "x"  # a fake secret, listed in the fake canary file below
runner = CliRunner()


@pytest.fixture(autouse=True)
def fake_canary_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    env = tmp_path / "fake.env.azure"
    env.write_text(f"AZURE_FAKE_API_KEY={FAKE_KEY}\nAZURE_FAKE_DEPLOYMENT=gpt-4o\n")
    monkeypatch.setenv("RUNLOG_ENV_AZURE_PATH", str(env))
    get_settings.cache_clear()
    yield env
    get_settings.cache_clear()


def run_cli(*args: str | Path) -> tuple[int, str, str]:
    result = runner.invoke(app, [str(a) for a in args])
    return result.exit_code, result.stdout, result.stderr


class TestValidate:
    def test_ok_run_exits_0(self, tmp_path: Path) -> None:
        run = write_run(tmp_path / "run")
        code, out, _ = run_cli("validate", run)
        assert (code, out) == (0, f"{run}: ok\n")

    def test_errors_exit_1_and_name_the_place(self, tmp_path: Path) -> None:
        run = write_run(tmp_path / "run", manifest(budget=Budget(ledger_before=0, ledger_after=9)))
        code, out, _ = run_cli("validate", run)
        assert code == 1
        assert f"{run}: error: calls.jsonl: 2 real calls carry a ledger_seq" in out
        assert out.endswith(f"{run}: FAILED (1 error)\n")

    def test_canary_values_come_from_the_env_file_and_are_never_printed(
        self, tmp_path: Path
    ) -> None:
        items = [item("q1"), item("q2", output=f"leaked {FAKE_KEY}"), item("q1", arm="tuned")]
        run = write_run(tmp_path / "run", items=items)
        code, out, err = run_cli("validate", run)
        assert code == 1
        assert f"{run}: error: items.jsonl:2: contains a secret value" in out
        assert FAKE_KEY not in out + err

    def test_deployment_names_in_the_env_file_are_not_canaries(self, tmp_path: Path) -> None:
        run = write_run(tmp_path / "run")  # every call record names deployment gpt-4o
        assert run_cli("validate", run)[0] == 0

    def test_a_missing_directory_is_a_usage_error(self, tmp_path: Path) -> None:
        assert run_cli("validate", tmp_path / "nope")[0] == 2


def test_validate_all_reports_each_run_and_fails_if_one_fails(tmp_path: Path) -> None:
    good = write_run(tmp_path / "runs" / "exp" / "run-1")
    bad = write_run(tmp_path / "runs" / "exp" / "run-2", summary=False)
    code, out, _ = run_cli("validate-all", tmp_path / "runs")
    assert code == 1
    assert f"{good}: ok\n" in out
    assert f"{bad}: error: summary.json: missing for a succeeded run\n" in out
    assert out.endswith(f"2 runs under {tmp_path / 'runs'}: 1 ok, 1 failed\n")
    bad.joinpath("manifest.json").unlink()
    assert run_cli("validate-all", tmp_path / "runs")[0] == 0


def test_show_prints_the_header_and_the_arm_table(tmp_path: Path) -> None:
    m = manifest()
    run = write_run(tmp_path / "run", m, summary=False)
    summary = summarize(
        run_id=m.run_id,
        experiment=m.experiment,
        items=default_items(),
        calls=default_calls(),
        deltas=[("tuned", "base")],
        resamples=100,
    )
    (run / "summary.json").write_text(summary.model_dump_json())
    code, out, _ = run_cli("show", run)
    assert code == 0
    assert "run         run-1\n" in out
    assert "experiment  demo/exp\n" in out
    assert "ledger      5 -> 7 (hard limit 10)\n" in out
    assert "git         1c1c1c1c1c1c\n" in out
    assert "\nbase                      2      2     2      0     0.0020" in out
    assert "  correct            0.500 [" in out
    assert "delta tuned - base correct: +0.000" in out


def test_show_without_summary_and_with_a_bad_manifest(tmp_path: Path) -> None:
    run = write_run(tmp_path / "run", summary=False)
    code, out, _ = run_cli("show", run)
    assert (code, out.endswith("no summary.json\n")) == (0, True)
    (run / "manifest.json").write_text("{}")
    code, _, err = run_cli("show", run)
    assert code == 1
    assert err.startswith(f"error: {run / 'manifest.json'}: schema_version: Field required")


def test_compare_prints_one_row_per_common_arm_and_metric(tmp_path: Path) -> None:
    a = write_run(tmp_path / "a")
    b = write_run(tmp_path / "b", items=[item("q1"), item("q2"), item("q1", arm="tuned")])
    code, out, _ = run_cli("compare", a, b)
    assert code == 0
    assert out.startswith("A = run-1, B = run-1; 2000 resamples, seed 0, 95% CI\n")
    assert "\nbase                 correct                2     2    0.500    1.000   +0.500" in out
    assert "\ntuned                correct                1     1    1.000    1.000   +0.000" in out


def test_export_prints_the_destination_and_drops_text_on_request(tmp_path: Path) -> None:
    run = write_run(tmp_path / "run")
    code, out, _ = run_cli("export", run, tmp_path / "results", "--drop-text")
    dest = tmp_path / "results" / "exp" / "run-1"
    assert (code, out) == (0, f"{dest}\n")
    first = json.loads((dest / "items.jsonl").read_text().splitlines()[0])
    assert first["input"] is None


def test_export_refuses_a_run_that_would_not_validate(tmp_path: Path) -> None:
    run = write_run(tmp_path / "run", items=[item("q1", output=FAKE_KEY), item("q2")])
    code, out, err = run_cli("export", run, tmp_path / "results")
    assert (code, out) == (1, "")
    assert "items.jsonl:1: contains a secret value" in err
    assert FAKE_KEY not in err


class TestScan:
    def test_findings_exit_1_and_print_path_line_kind_only(self, tmp_path: Path) -> None:
        (tmp_path / "a.txt").write_text(f"ok\nthe key is {FAKE_KEY}\n")
        (tmp_path / "b.txt").write_text("hex " + "3a" * 16 + "\n")
        code, out, err = run_cli("scan", tmp_path / "a.txt", tmp_path / "b.txt")
        assert code == 1
        assert out == (
            f"{tmp_path / 'a.txt'}:2:secret-value\n{tmp_path / 'b.txt'}:1:azure-key-hex\n"
        )
        assert err == "scan: 2 findings\n"
        assert FAKE_KEY not in out + err

    def test_clean_tree_exits_0_with_nothing_on_stdout(self, tmp_path: Path) -> None:
        (tmp_path / "tree").mkdir()
        (tmp_path / "tree" / "a.txt").write_text("nothing to see\n")
        assert run_cli("scan", tmp_path / "tree") == (0, "", "scan: 0 findings\n")


class TestSchemas:
    def test_write_then_check(self, tmp_path: Path) -> None:
        out_dir = tmp_path / "schemas"
        code, _, _ = run_cli("schemas", out_dir)
        assert code == 0
        assert sorted(p.name for p in out_dir.iterdir()) == sorted(json_schema_files())
        assert run_cli("schemas", "--check", out_dir) == (
            0,
            f"{out_dir}: 5 schemas match the models\n",
            "",
        )

    def test_check_fails_on_a_changed_missing_or_unknown_file(self, tmp_path: Path) -> None:
        out_dir = tmp_path / "schemas"
        run_cli("schemas", out_dir)
        (out_dir / "call.schema.json").write_text("{}\n")
        (out_dir / "item.schema.json").unlink()
        (out_dir / "old.schema.json").write_text("{}\n")
        code, out, _ = run_cli("schemas", "--check", out_dir)
        assert code == 1
        assert out.splitlines() == [
            f"{out_dir / 'call.schema.json'}: differs from the models (run `runlog schemas`)",
            f"{out_dir / 'item.schema.json'}: differs from the models (run `runlog schemas`)",
            f"{out_dir / 'old.schema.json'}: no model has this name",
        ]


def test_the_installed_entry_point_runs_in_a_fresh_process(
    tmp_path: Path, fake_canary_file: Path
) -> None:
    run = write_run(tmp_path / "run")
    with (run / "calls.jsonl").open("a") as f:
        f.write(call("c9", arm="tuned").model_dump_json() + "\n")
    env = {**os.environ, "RUNLOG_ENV_AZURE_PATH": str(fake_canary_file)}
    done = subprocess.run(
        [sys.executable, "-c", "from runlog.cli import app; app()", "validate", str(run)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert done.returncode == 1
    assert "summary.json: arm 'tuned' has n_calls 1, but calls.jsonl has 2" in done.stdout


CONTRACTS = Path(__file__).parent / "fixtures" / "contracts"
AZURE_URL = "https://myres.openai.azure.com/openai/v1"


def writer_run(root: Path, *, crash: bool) -> Path:
    """A run made by the real writer, with the recorded Responses usage, payloads on, a URL and
    the fake canary in every free-text field the writer redacts."""
    reply = json.loads((CONTRACTS / "azure-responses-gpt-6.1-sol.json").read_text())
    ledger = [3]
    ticks = itertools.count()
    with (
        contextlib.suppress(RuntimeError),
        start_run(
            root=root,
            project="demo",
            experiment="smoke",
            config={"base_url": AZURE_URL, "n_items": 2},
            command=["demo", "--base-url", AZURE_URL],
            git=GitInfo(commit=None, dirty=None),
            environment=Environment(os="test", python="3.12"),
            budget=Budget(hard_limit=5, ledger_path="ledger.json", ledger_before=3),
            ledger_after=lambda: ledger[0],
            log_payloads=True,
            secrets=[FAKE_KEY],
            run_id="r1",
            clock=lambda: T0,
            timer=lambda: float(next(ticks)),
            bootstrap_resamples=100,
        ) as run,
    ):
        for n in (1, 2):
            ledger[0] += 1
            with run.call(
                role="answerer",
                provider="azure",
                deployment="gpt-6.1-sol",
                api="responses",
                item_id=f"q{n}",
                arm="base",
                real=True,
                ledger_seq=ledger[0],
            ) as c:
                c.set_usage(tokens_from_responses(reply))
                c.set_request_id(request_id({"APIM-Request-Id": f"req-{n}"}) or "")
                c.payload({"url": AZURE_URL, "api-key": FAKE_KEY}, reply)
            run.add_item(
                ItemRecord(
                    schema_version="1.0",
                    item_id=f"q{n}",
                    arm="base",
                    output=f"answer from {AZURE_URL}",
                    metrics={"correct": n == 1},
                    n_calls=1,
                )
            )
            run.log("info", "item_done", item_id=f"q{n}", detail=f"key {FAKE_KEY}")
        if crash:
            with run.call(role="judge", provider="fake", deployment="judge", api="chat"):
                raise RuntimeError(f"401 from {AZURE_URL} with key {FAKE_KEY}")
    return root / "smoke" / "r1"


class TestThroughTheWriter:
    def test_a_writer_run_validates_shows_and_exports(self, tmp_path: Path) -> None:
        run = writer_run(tmp_path / "runs", crash=False)
        assert run_cli("validate", run) == (0, f"{run}: ok\n", "")
        code, out, _ = run_cli("show", run)
        assert code == 0
        assert "ledger      3 -> 5 (hard limit 5)\n" in out
        code, out, _ = run_cli("export", run, tmp_path / "results")
        assert (code, out) == (0, f"{tmp_path / 'results' / 'smoke' / 'r1'}\n")
        calls = (tmp_path / "results" / "smoke" / "r1" / "calls.jsonl").read_text()
        assert [json.loads(line)["tokens"] for line in calls.splitlines()] == [
            {"input": 1319, "cached_input": 0, "output": 36, "reasoning": 0}
        ] * 2

    def test_a_crashed_writer_run_still_validates_and_leaks_nothing(self, tmp_path: Path) -> None:
        run = writer_run(tmp_path / "runs", crash=True)
        assert run_cli("validate", run) == (0, f"{run}: ok\n", "")
        m = json.loads((run / "manifest.json").read_text())
        assert (m["status"], m["error"]["type"]) == ("failed", "RuntimeError")
        texts = [p.read_text() for p in run.rglob("*") if p.is_file()]
        assert sum(FAKE_KEY in t or "myres" in t for t in texts) == 0
        assert "https://[host]/openai/v1" in m["error"]["message"]
