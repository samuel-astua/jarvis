.DEFAULT_GOAL := check
.PHONY: check check-harness check-tool-gateway fix build

# Run every check. Changes no source files.
check: check-harness check-tool-gateway

# The tests use the real tool gateway.
check-harness: build
	cd harness && uv sync --locked --quiet
	cd harness && uv run --locked ruff format --check .
	cd harness && uv run --locked ruff check .
	cd harness && uv run --locked pyright
	cd harness && uv run --locked pytest

check-tool-gateway:
	cd tool-gateway && test -z "$$(gofmt -l . | tee /dev/stderr)"
	cd tool-gateway && go mod tidy -diff
	cd tool-gateway && go vet ./...
	cd tool-gateway && go tool staticcheck ./...
	cd tool-gateway && go test -race ./...

# Format the code and fix simple problems.
fix:
	cd harness && uv run ruff format .
	cd harness && uv run ruff check --fix .
	cd tool-gateway && gofmt -w .

# Build the Go programs into tool-gateway/bin/.
build:
	cd tool-gateway && go build -o bin/ ./cmd/...
