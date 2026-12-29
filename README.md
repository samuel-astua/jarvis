# Jarvis

A personal voice agent that runs on hardware at home, using local models.

**Status:** early development. The agent answers typed questions and has two read-only tools.

## Goals

- **Local:** speech, reasoning and memory run at home, with no cloud models.
- **Built from scratch:** a custom agent harness, without an agent framework.
- **Safe by default:** every action passes a permission gate, and risky ones need approval.
- **Voice first:** start on a Linux PC, then add the phone and the home.

## Development

You need [uv](https://docs.astral.sh/uv/), [Go](https://go.dev/dl/) and `make`. uv downloads the right
Python version. The
Postgres tests start their own temporary server, and are skipped if Postgres is not installed.

```bash
make check   # formatting, lint, types and tests
make fix     # format the code and fix simple problems
make build   # build the Go programs
```

The agent harness, `jarvis-agentic-harness`, is in [`harness/`](harness/). The gateway for tools is
in [`tool-gateway/`](tool-gateway/).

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

The agent can tell the time and read files in `harness/notes/`.

Each chat is saved in `harness/logs/`, one JSON object per line. The files contain full
conversations. Git ignores both folders. A saved chat can be continued, even after a crash:

```bash
uv run agent --list                        # the saved chats
uv run agent --resume last                 # finish the last run if needed, then keep chatting
uv run agent --resume CHAT_ID "And now?"   # one more question in a saved chat
```

Finished tools never run again. If a tool was running when the program stopped, the agent repeats it
only if it is marked as safe to repeat, such as reading a note. Otherwise it asks you.

### Save chats in Postgres

Files are the default and need no setup. Use Postgres when several programs or machines need the same
chats. Create a database and give the agent its address; it creates the table itself:

```bash
createdb jarvis
export JARVIS_DATABASE_URL=postgresql:///jarvis
uv run agent "What time is it in Tokyo?"
```

Chats saved in files do not move to Postgres. Use `unset JARVIS_DATABASE_URL` to go back to files.

## Try the tool gateway

The [tool gateway](docs/adr/0010-tool-gateway.md) will be the only way for agents to reach tools. The
agent does not use it yet. You can already try it with a small server that tells the time:

```bash
make build
cd tool-gateway
cp example.yaml tool-gateway.yaml   # the tool servers, and the rules of each agent
./bin/tool-gateway serve
```

Then, in another terminal in the same folder:

```bash
./bin/tool-gateway tools                   # the tools it found; new ones are blocked
./bin/tool-gateway accept time_get_time    # look at a tool and accept it
export TOOL_GATEWAY_KEY=$(./bin/tool-gateway key jarvis)   # a new key for an agent
./bin/tool-gateway call                    # the tools that this agent may use
./bin/tool-gateway call time_get_time '{"timezone": "Asia/Tokyo"}'
```

If a tool changes, it is blocked until you accept it again. Rules marked `ask` block a tool too, until
approvals exist. Every call is saved with its arguments in `tool-gateway/state/calls.jsonl`. Git
ignores that folder.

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
