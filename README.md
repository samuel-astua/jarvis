# Jarvis

A personal voice agent that runs on hardware at home, using local models.

**Status:** early development. The agent answers typed questions and has two read-only tools.

## Goals

- **Local:** speech, reasoning and memory run at home, with no cloud models.
- **Built from scratch:** a custom agent harness, without an agent framework.
- **Safe by default:** every action passes a permission gate, and risky ones need approval.
- **Voice first:** start on a Linux PC, then add the phone and the home.

## Development

You need [uv](https://docs.astral.sh/uv/) and `make`. uv downloads the right Python version.

```bash
make check   # formatting, lint, types and tests
make fix     # format the code and fix simple problems
```

The agent harness, `jarvis-agentic-harness`, is in [`harness/`](harness/).

## Run the agent

You need [Ollama](https://ollama.com) with a model that can call tools. Start it in one terminal:

```bash
ollama pull lfm3:1.7b
OLLAMA_CONTEXT_LENGTH=16384 ollama serve
```

Then, in another:

```bash
cd harness
uv run agent "What time is it in Tokyo?"          # one question
uv run agent                                      # a chat
uv run agent --steps "What is in groceries.md?"   # also show each message and tool call
```

Each tool has a time limit of 30 seconds, which `--tool-timeout` changes. A run has no limit unless
you set one with `--max-seconds` or `--max-tokens`.

The agent can tell the time and read files in `harness/notes/`. Each run is saved in
`harness/logs/`, one JSON object per line. Logs contain full conversations. Git ignores both folders.

## Measure the agent

Evals are tasks with a known correct result, written in YAML or JSON. This prints a score:

```bash
cd harness
uv run evals run evals/basic.yaml
```

See [how to write and compare evals](harness/evals/README.md).

## Design

The main decisions and the reasons behind them are in [`docs/adr/`](docs/adr/).

## License

[Apache 2.0](LICENSE)
