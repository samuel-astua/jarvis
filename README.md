# Jarvis

A personal voice agent that runs on hardware at home, using local models.

**Status:** early development. The project is set up, but the agent does not answer yet.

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

The agent harness, `jarvis-agentic-harness`, is in [`harness/`](harness/). To run it:

```bash
cd harness
uv run agent --help
```

## Design

The main decisions and the reasons behind them are in [`docs/adr/`](docs/adr/).

## License

[Apache 2.0](LICENSE)
