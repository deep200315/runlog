"""`runlog export`: the committed copy of a run, in results/<experiment>/<run_id>/.

It holds the manifest, summary, items and calls (with payload_path cleared), never payloads/ or
run.log. The copy is written next to its destination, validated, and only then moved into place.
"""

import shutil
from collections.abc import Sequence
from pathlib import Path

from runlog.core.validate import CALLS, ITEMS, MANIFEST, SUMMARY, validate_run
from runlog.schemas import CallRecord, ItemRecord, Manifest, NullReason

TEXT_FIELDS = ("input", "reference", "output")
DROPPED_TEXT_REASON = "dropped on export: licence-restricted text stays in the local run"


def _segment(value: str, what: str) -> str:
    if value in ("", ".", "..") or Path(value).name != value or "\\" in value:
        raise ValueError(f"{what} {value!r} cannot be used as a directory name")
    return value


def _jsonl(path: Path) -> list[bytes]:
    return [line for line in path.read_bytes().splitlines() if line.strip()]


def _write_copy(run_dir: Path, dest: Path, manifest: Manifest, drop_text: bool) -> None:
    dest.mkdir(parents=True)
    if drop_text:
        nulls = [
            *manifest.nulls,
            *(NullReason(field=f"items[*].{f}", reason=DROPPED_TEXT_REASON) for f in TEXT_FIELDS),
        ]
        manifest = manifest.model_copy(update={"nulls": nulls})
        (dest / MANIFEST).write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    else:
        shutil.copyfile(run_dir / MANIFEST, dest / MANIFEST)
    if (run_dir / SUMMARY).is_file():
        shutil.copyfile(run_dir / SUMMARY, dest / SUMMARY)
    calls = (
        CallRecord.model_validate_json(line).model_copy(update={"payload_path": None})
        for line in _jsonl(run_dir / CALLS)
    )
    (dest / CALLS).write_text("".join(c.model_dump_json() + "\n" for c in calls), "utf-8")
    items = (ItemRecord.model_validate_json(line) for line in _jsonl(run_dir / ITEMS))
    if drop_text:
        items = (i.model_copy(update=dict.fromkeys(TEXT_FIELDS)) for i in items)
    (dest / ITEMS).write_text("".join(i.model_dump_json() + "\n" for i in items), "utf-8")


def export_run(
    run_dir: Path, results_root: Path, *, drop_text: bool = False, secrets: Sequence[str] = ()
) -> Path:
    """Copies the run to results_root/<experiment>/<run_id>/ and returns that directory.

    `drop_text` nulls every item's input, reference and output (for licence-restricted text) and
    records that in the copied manifest's `nulls`. An existing copy of the same run is replaced.
    Raises ValueError, leaving no copy behind, when the copy would not validate (with `secrets`
    as canaries).
    """
    manifest = Manifest.model_validate_json((run_dir / MANIFEST).read_bytes())
    parent = results_root / _segment(manifest.experiment, "experiment")
    dest = parent / _segment(manifest.run_id, "run_id")
    staging = parent / f".{manifest.run_id}.exporting"
    shutil.rmtree(staging, ignore_errors=True)
    try:
        _write_copy(run_dir, staging, manifest, drop_text)
        report = validate_run(staging, secrets=secrets)
        if not report.ok:
            raise ValueError("the exported copy does not validate: " + "; ".join(report.errors))
        shutil.rmtree(dest, ignore_errors=True)
        staging.rename(dest)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return dest
