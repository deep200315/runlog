.PHONY: install format lint typecheck test coverage schemas validate-results secret-scan check

install:
	uv sync --python 3.12

format:
	uv run ruff format .
	uv run ruff check --fix .

lint:
	uv run ruff check .
	uv run ruff format --check .

typecheck:
	uv run mypy

test:
	uv run pytest -q

# Floor of 80% on core/, met with meaningful tests only (ENGINEERING.md section 12).
coverage:
	uv run pytest -q --cov --cov-report=term-missing:skip-covered
	uv run coverage report --include='src/runlog/core/*' --fail-under=80

# The committed JSON Schema files must match the Pydantic models.
schemas:
	uv run runlog schemas schemas/

validate-results:
	uv run runlog validate-all tests/fixtures/runs

secret-scan:
	uv run runlog scan .

check: lint typecheck coverage validate-results secret-scan
	uv run runlog schemas --check schemas/
