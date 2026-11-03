# runlog

Structured, schema-validated experiment logs shared by every project in `nvidia-portfolio`
(ENGINEERING.md section 11). Every experiment run (real-model runs, fake-model runs that produce
published numbers, GPU runs and benchmarks) writes the same files through this library, and
`runlog validate` proves each guarantee on them. No project invents its own log format.

## Depend on it

Each project adds runlog as an editable path dependency, like `vastgpu`:

```toml
[project]
dependencies = ["runlog"]

[tool.uv.sources]
runlog = { path = "../00-runlog", editable = true }
```

Then `uv sync`. The `runlog` command comes with it (`uv run runlog --help`).

## Record a run

```python
from pathlib import Path

from runlog import Budget, ItemRecord, ModelRef, start_run
from runlog.core.usage import request_id, tokens_from_responses

with start_run(
    root=Path("runs"),
    project="08-agentic-rl-small-model",
    experiment="frontier-smoke",
    config=settings,  # a Pydantic model or a dict: snapshotted and hashed
    seed=0,
    models={"answerer": ModelRef(provider="azure", deployment="gpt-6.1-sol")},
    budget=Budget(hard_limit=5, ledger_path=".arl/ledger.json", ledger_before=ledger.count()),
    ledger_after=ledger.count,  # read again when the run ends, however it ends
    secrets=azure_secret_values,  # removed verbatim from everything stored
) as run:
    for task in tasks:
        seq = ledger.reserve()  # the project's own paid-call ledger
        with run.call(
            role="answerer",
            provider="azure",
            deployment="gpt-6.1-sol",
            api="responses",
            item_id=task.id,
            arm="sol",
            real=True,
            ledger_seq=seq,
        ) as c:
            reply = client.post("/responses", json=body)
            c.set_http_status(reply.status_code)
            c.set_request_id(request_id(reply.headers) or "")
            c.set_usage(tokens_from_responses(reply.json()))
        answer = output_text(reply.json())
        run.add_item(
            ItemRecord(
                schema_version="1.0",
                item_id=task.id,
                arm="sol",
                input=task.prompt,
                reference=task.gold,
                output=answer,
                metrics={"correct": answer == task.gold},
                n_calls=1,
            )
        )
```

`tokens_from_chat`, `tokens_from_responses` and `tokens_from_usage` refuse a usage shape they
do not know (ValueError naming the keys they saw) instead of counting it as zero tokens. Azure's
`input_tokens_details.cache_write_tokens` is billed as plain input, so it is not cached input.

## What a run writes

In `runs/<experiment>/<run_id>/` (git-ignored, the full raw record):

| File | Contents | Schema |
| --- | --- | --- |
| `manifest.json` | run id, project, command, start/end, status, git commit and dirty flag, config snapshot and sha256, seed, dataset, models per role, price table, budget (ledger before/after), environment | `Manifest` |
| `calls.jsonl` | one line per model call, real or fake: ids, arm, role, deployment, API, request id, latency, HTTP status, redacted error, retries, tokens, cost (or why it is null), ledger sequence | `CallRecord` |
| `items.jsonl` | one line per evaluated item and arm: input, reference, output, citations, tool calls, metrics, judge verdict, totals, error | `ItemRecord` |
| `summary.json` | per arm: counts, metric means with 95% bootstrap CIs, tokens, latency p50/p95/p99, cost, errors; arm-vs-baseline deltas | `Summary` |
| `run.log` | JSON-lines operational log | `LogLine` |
| `payloads/<call_id>.json` | redacted request and response bodies, only when `log_payloads` is on | |

The JSON Schema of each record kind is committed in `schemas/` (`runlog schemas schemas/`), each
file naming its `schema_version`.

Committed results go to `results/<experiment>/<run_id>/` through `runlog export`: the manifest,
summary, items and calls with `payload_path` cleared, never `payloads/` or `run.log`. With
`--drop-text`, item input, reference and output are nulled (for licence-restricted text such as
RBI pages) and the manifest's `nulls` says so. The copy is validated before it replaces anything.

## The `runlog` command

| Command | What it does | Exit |
| --- | --- | --- |
| `runlog validate <run_dir>` | checks every guarantee below on one run | 1 on any error |
| `runlog validate-all <root>` | the same for every directory under root holding a `manifest.json` | 1 if any run fails |
| `runlog show <run_dir>` | manifest header and a per-arm table (counts, cost, p50 latency, metric means with CIs, deltas) | |
| `runlog compare <run_a> <run_b>` | per arm and metric both runs scored: mean A, mean B, B − A and its bootstrap CI | |
| `runlog export <run_dir> <results_root> [--drop-text]` | writes the committed copy, prints its path | 1 if the copy would not validate |
| `runlog scan <paths…>` | key-like strings and canary values in text files; prints `path:line:kind` only | 1 on any finding |
| `runlog schemas <dir> [--check]` | writes one `<name>.schema.json` per record kind; `--check` compares instead | 1 if a file differs |

`validate`, `validate-all`, `export` and `scan` load the canary values from
`RUNLOG_ENV_AZURE_PATH` (default `../.env.azure`) when that file exists, in memory only.
Deployment and model names (`*_DEPLOYMENT`, `*_MODEL`) are not canaries, since every call record
names its deployment; for a URL value its host is a canary too. `compare` uses the bootstrap
settings `RUNLOG_BOOTSTRAP_RESAMPLES` (2000) and `RUNLOG_BOOTSTRAP_SEED` (0) and pairs items by id
when both runs scored the same items once each.

## Guarantees and the tests that hold them

| Guarantee | Checked by `runlog validate` | Tests |
| --- | --- | --- |
| Every record validates against the schema | each line of `calls.jsonl`, `items.jsonl`, `run.log`; `manifest.json`, `summary.json` | `tests/test_validate.py::TestRecords`, `TestManifest`; `tests/test_schemas_json.py` (committed schemas match the models) |
| Real-call records equal the ledger delta | real calls with a `ledger_seq` = `ledger_after − ledger_before`; each seq unique and in `(before, after]`; no seq without a ledger; no fake call on the ledger | `tests/test_validate.py::TestLedger` |
| No secret ever appears | no file holds a canary value or a key-like string | `tests/test_canary.py` (the real `.env.azure` values, in memory, against `tests/fixtures/`, `schemas/`, `results/` and every `runs/`); `tests/test_validate.py::TestLeaks`; `runlog scan .` in `make check` |
| URL hosts are redacted | no `scheme://host` outside `public_hosts` (exact match; an Azure resource host is always redacted) | `tests/test_redact.py::TestHosts`, `tests/test_validate.py::TestLeaks` |
| A crashed run leaves a valid record | `status: running` is an error ("did not finish"); a failed or aborted run with its records so far validates | `tests/test_validate.py::TestValidRuns`, `tests/test_cli.py::TestThroughTheWriter` (a run that raises, through the real writer) |
| The summary matches the records | per-arm `n_items`, `n_calls`, `n_real_calls`; every arm with records is summarized | `tests/test_validate.py::TestSummary` |
| Payloads only when asked | `payloads/` exists only with `log_payloads`; every `payload_path` is a file in the run | `tests/test_validate.py::TestPayloads` |
| Records are unique | call ids; `(item_id, arm)` pairs | `tests/test_validate.py::TestRecords` |

Validation messages name files and line numbers. They never quote a secret: Pydantic errors are
reported without their input, and every message passes through the redactor with the canaries.

What redaction removes (`runlog.core.redact`): the given secret values, verbatim; URL hosts not in
`Settings.public_hosts`, which become `[host]` (userinfo becomes `[redacted]`); OpenAI-style
`sk-` keys, Hugging Face `hf_` tokens, Bearer tokens, `api-key` / `authorization` values, 32-hex
Azure keys as whole words and Azure's 84-character base64 keys, which become `[redacted]`. It
leaves sha256 digests, git SHAs and hyphenated UUIDs alone. A bare 32-hex id (`uuid4().hex`) is
indistinguishable from an Azure key and is redacted, so use hyphenated UUIDs for ids.

The contract tests read the real reply shapes in `tests/fixtures/contracts/` (its README says
which fields were recorded from real calls and which follow the documented shape).

## Development

```sh
make install    # uv sync
make test       # unit, integration and e2e tests; network blocked, no real model calls
make coverage   # floor of 80% on core/
make check      # format, lint, mypy --strict, coverage, validate tests/fixtures/runs,
                # secret scan, committed schemas match the models
make schemas    # regenerate schemas/ after a schema change
```
