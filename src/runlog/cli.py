"""The `runlog` command: validate, show, compare, export and scan runs, and write JSON Schemas."""

from pathlib import Path
from typing import Annotated

import typer
from pydantic import ValidationError

from runlog.config import get_settings
from runlog.core.compare import compare_runs
from runlog.core.export import export_run
from runlog.core.redact import Redactor, load_env_values
from runlog.core.scan import scan_paths
from runlog.core.validate import (
    MANIFEST,
    SUMMARY,
    ValidationReport,
    describe,
    json_schema_files,
    validate_run,
    validate_tree,
)
from runlog.schemas import Manifest, Summary

app = typer.Typer(
    no_args_is_help=True,
    add_completion=False,
    help="Structured, schema-validated experiment logs: validate, read back and export runs.",
)

RunDir = Annotated[Path, typer.Argument(exists=True, file_okay=False, help="A run directory.")]


def _secrets() -> list[str]:
    """The canary values: the owner's Azure secrets, in memory only, when the file exists."""
    path = get_settings().env_azure_path
    return load_env_values(path) if path.is_file() else []


def _fail(message: str) -> typer.Exit:
    typer.echo(f"error: {message}", err=True)
    return typer.Exit(1)


def _load[T: (Manifest, Summary)](path: Path, model: type[T]) -> T:
    try:
        return model.model_validate_json(path.read_bytes())
    except FileNotFoundError:
        raise _fail(f"{path}: missing") from None
    except ValidationError as e:
        raise _fail(f"{path}: {describe(e)}") from None


def _print_report(run_dir: Path, report: ValidationReport) -> None:
    for error in report.errors:
        typer.echo(f"{run_dir}: error: {error}")
    for warning in report.warnings:
        typer.echo(f"{run_dir}: warning: {warning}")
    n = len(report.errors)
    typer.echo(f"{run_dir}: " + ("ok" if report.ok else f"FAILED ({n} error{'s' * (n != 1)})"))


@app.command()
def validate(run_dir: RunDir) -> None:
    """Check every guarantee on one run; exit 1 on any error."""
    report = validate_run(run_dir, secrets=_secrets())
    _print_report(run_dir, report)
    raise typer.Exit(0 if report.ok else 1)


@app.command("validate-all")
def validate_all(
    root: Annotated[Path, typer.Argument(exists=True, file_okay=False, help="A tree of runs.")],
) -> None:
    """Validate every run (directory with a manifest.json) under ROOT; exit 1 if any fails."""
    reports = validate_tree(root, secrets=_secrets())
    for run_dir, report in reports.items():
        _print_report(run_dir, report)
    failed = sum(not r.ok for r in reports.values())
    typer.echo(f"{len(reports)} runs under {root}: {len(reports) - failed} ok, {failed} failed")
    raise typer.Exit(1 if failed else 0)


def _fmt(x: float | None, digits: int = 3) -> str:
    return "-" if x is None else f"{x:.{digits}f}"


@app.command()
def show(run_dir: RunDir) -> None:
    """Print the manifest header and a per-arm table from summary.json."""
    m = _load(run_dir / MANIFEST, Manifest)
    ended = m.ended_at.isoformat() if m.ended_at else "-"
    git = "-" if m.git.commit is None else m.git.commit[:12] + (" (dirty)" if m.git.dirty else "")
    lines = [
        f"run         {m.run_id}",
        f"experiment  {m.project}/{m.experiment}",
        f"status      {m.status}" + (f" ({m.error.type})" if m.error else ""),
        f"time        {m.started_at.isoformat()} -> {ended}",
        f"command     {' '.join(m.command)}",
        f"git         {git}",
        f"seed        {'-' if m.seed is None else m.seed}",
    ]
    if m.dataset:
        d = m.dataset
        lines.append(f"dataset     {d.name} {d.version or ''} ({d.item_count or '?'} items)")
    for role, ref in m.models.items():
        lines.append(f"model       {role}: {ref.provider}/{ref.deployment}")
    b = m.budget
    if b.ledger_before is not None or b.hard_limit is not None:
        lines.append(
            f"ledger      {b.ledger_before} -> {b.ledger_after} (hard limit {b.hard_limit})"
        )
    if (run_dir / SUMMARY).is_file():
        s = _load(run_dir / SUMMARY, Summary)
        lines += [
            "",
            f"{'arm':<20} {'items':>6} {'calls':>6} {'real':>5} {'errors':>6} "
            f"{'cost_usd':>10} {'p50_ms':>9}",
        ]
        for arm in s.arms:
            p50 = arm.latency_ms.p50 if arm.latency_ms else None
            lines.append(
                f"{arm.arm:<20} {arm.n_items:>6} {arm.n_calls:>6} {arm.n_real_calls:>5} "
                f"{arm.n_errors:>6} {arm.cost_usd:>10.4f} {_fmt(p50, 1):>9}"
            )
            for name, mc in sorted(arm.metrics.items()):
                lines.append(
                    f"  {name:<18} {mc.mean:.3f} [{mc.ci_low:.3f}, {mc.ci_high:.3f}] n={mc.n}"
                )
        for delta in s.deltas:
            lines.append(
                f"delta {delta.arm} - {delta.baseline} {delta.metric}: {delta.delta:+.3f} "
                f"[{delta.ci_low:+.3f}, {delta.ci_high:+.3f}] n={delta.n}"
                + (" paired" if delta.paired else "")
            )
    else:
        lines += ["", "no summary.json"]
    typer.echo(Redactor(_secrets()).text("\n".join(lines)))


@app.command()
def compare(run_a: RunDir, run_b: RunDir) -> None:
    """Per arm and metric both runs scored: mean A, mean B, B - A and its bootstrap CI."""
    _load(run_a / MANIFEST, Manifest)
    _load(run_b / MANIFEST, Manifest)
    c = compare_runs(run_a, run_b)
    lines = [
        f"A = {c.run_a}, B = {c.run_b}; {c.bootstrap.resamples} resamples, seed "
        f"{c.bootstrap.seed}, {c.bootstrap.confidence:.0%} CI",
        f"{'arm':<20} {'metric':<18} {'n_a':>5} {'n_b':>5} {'mean_a':>8} {'mean_b':>8} "
        f"{'B-A':>8}  CI",
    ]
    for r in c.metrics:
        lines.append(
            f"{r.arm:<20} {r.metric:<18} {r.n_a:>5} {r.n_b:>5} {r.mean_a:>8.3f} "
            f"{r.mean_b:>8.3f} {r.difference:>+8.3f}  [{r.ci_low:+.3f}, {r.ci_high:+.3f}]"
            + (" paired" if r.paired else "")
        )
    if not c.metrics:
        lines.append("no arm and metric in common")
    typer.echo(Redactor(_secrets()).text("\n".join(lines)))


@app.command()
def export(
    run_dir: RunDir,
    results_root: Annotated[Path, typer.Argument(help="e.g. results/")],
    drop_text: Annotated[
        bool, typer.Option("--drop-text", help="Null item input/reference/output (licences).")
    ] = False,
) -> None:
    """Copy a run to RESULTS_ROOT/<experiment>/<run_id>/ without payloads or run.log."""
    _load(run_dir / MANIFEST, Manifest)
    try:
        dest = export_run(run_dir, results_root, drop_text=drop_text, secrets=_secrets())
    except ValidationError as e:
        raise _fail(describe(e)) from None
    except ValueError as e:
        raise _fail(str(e)) from None
    typer.echo(dest)


@app.command()
def scan(
    paths: Annotated[list[Path], typer.Argument(exists=True, help="Files or directories.")],
) -> None:
    """Find key-like strings and the canary values; print path:line:kind and exit 1 on any."""
    findings = scan_paths(paths, secrets=_secrets())
    for finding in findings:
        typer.echo(str(finding))
    typer.echo(f"scan: {len(findings)} findings", err=True)
    raise typer.Exit(1 if findings else 0)


@app.command()
def schemas(
    directory: Annotated[Path, typer.Argument(file_okay=False, help="e.g. schemas/")],
    check: Annotated[
        bool, typer.Option("--check", help="Exit 1 when a committed file differs.")
    ] = False,
) -> None:
    """Write one <name>.schema.json per record kind, or check the committed ones."""
    files = json_schema_files()
    if not check:
        directory.mkdir(parents=True, exist_ok=True)
        for name, text in files.items():
            (directory / name).write_text(text, encoding="utf-8")
            typer.echo(directory / name)
        return
    stale = [
        name
        for name in sorted(files)
        if not (directory / name).is_file()
        or (directory / name).read_text(encoding="utf-8") != files[name]
    ]
    extra = sorted(p.name for p in directory.glob("*.schema.json") if p.name not in files)
    for name in stale:
        typer.echo(f"{directory / name}: differs from the models (run `runlog schemas`)")
    for name in extra:
        typer.echo(f"{directory / name}: no model has this name")
    if stale or extra:
        raise typer.Exit(1)
    typer.echo(f"{directory}: {len(files)} schemas match the models")
