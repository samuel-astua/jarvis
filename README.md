# Jarvis

A personal voice agent that runs on hardware at home, using local models.

**Status:** early design. There is nothing to run yet.

## Goals

- **Local:** speech, reasoning and memory run at home, with no cloud models.
- **Built from scratch:** a custom agent harness, without an agent framework.
- **Safe by default:** every action passes a permission gate, and risky ones need approval.
- **Voice first:** start on a Linux PC, then add the phone and the home.

## Design

The main decisions and the reasons behind them are in [`docs/adr/`](docs/adr/).

## License

[Apache 2.0](LICENSE)
