.DEFAULT_GOAL := check
.PHONY: check check-harness check-tool-gateway fix build

# Run every check. Changes no source files.
check: check-harness check-tool-gateway

# The tests use the real tool gateway.
check-harness: build
	cd agents/harness && uv sync --locked --quiet
	cd agents/harness && uv run --locked ruff format --check .
	cd agents/harness && uv run --locked ruff check .
	cd agents/harness && uv run --locked pyright
	cd agents/harness && uv run --locked pytest

check-tool-gateway:
	cd services/tool-gateway && test -z "$$(gofmt -l . | tee /dev/stderr)"
	cd services/tool-gateway && go mod tidy -diff
	cd services/tool-gateway && go vet ./...
	cd services/tool-gateway && go tool staticcheck ./...
	cd services/tool-gateway && go test -race ./...

# Format the code and fix simple problems.
fix:
	cd agents/harness && uv run ruff format .
	cd agents/harness && uv run ruff check --fix .
	cd services/tool-gateway && gofmt -w .

# Build the Go programs into services/tool-gateway/bin/.
build:
	cd services/tool-gateway && go build -o bin/ ./cmd/...
