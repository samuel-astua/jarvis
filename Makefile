.DEFAULT_GOAL := check
.PHONY: check fix

# Run every check. Changes no source files.
check:
	cd harness && uv sync --locked --quiet
	cd harness && uv run --locked ruff format --check .
	cd harness && uv run --locked ruff check .
	cd harness && uv run --locked pyright
	cd harness && uv run --locked pytest

# Format the code and fix simple problems.
fix:
	cd harness && uv run ruff format .
	cd harness && uv run ruff check --fix .
