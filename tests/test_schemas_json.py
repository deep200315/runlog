"""The committed JSON Schema files in schemas/ match the Pydantic models they come from."""

import json
from pathlib import Path

import pytest

from runlog.core.validate import json_schema_files
from runlog.schemas import JSON_SCHEMAS, SCHEMA_VERSION

pytestmark = pytest.mark.unit

SCHEMAS = Path(__file__).resolve().parents[1] / "schemas"


def test_every_record_kind_has_a_committed_schema_and_nothing_else() -> None:
    expected = sorted(f"{name}.schema.json" for name in JSON_SCHEMAS)
    assert sorted(p.name for p in SCHEMAS.glob("*.schema.json")) == expected


@pytest.mark.parametrize("name", sorted(JSON_SCHEMAS))
def test_committed_schema_matches_the_model(name: str) -> None:
    file_name = f"{name}.schema.json"
    committed = (SCHEMAS / file_name).read_text(encoding="utf-8")
    assert committed == json_schema_files()[file_name], "run `make schemas` and commit the result"


@pytest.mark.parametrize("name", sorted(JSON_SCHEMAS))
def test_schema_names_its_version_and_forbids_unknown_fields(name: str) -> None:
    schema = json.loads((SCHEMAS / f"{name}.schema.json").read_text(encoding="utf-8"))
    assert schema["schema_version"] == SCHEMA_VERSION
    assert schema["title"] == JSON_SCHEMAS[name].__name__
    assert schema["additionalProperties"] is False
    assert "schema_version" in schema["required"]
